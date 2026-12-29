#include "geometry.hpp"
#include "recycle_monitor.hpp"
#pragma once
// Single-owner small recycle dispatch. The three operations are C++ callables.
// The embedding, all features, stream and generator belong to the caller.
#include "b66_single.hpp"
#include <c10/core/impl/LocalDispatchKeySet.h>
#include <ATen/TensorIndexing.h>
#include <array>
namespace a88 {
using b66::T;
using b66::Weights;
using b66::need;
using b66::D;
using I=int64_t;
using Key=std::string;

inline void check(const T& x,at::Device dev,at::ScalarType dt,const D& shape){
    need(x.defined() && x.device()==dev && x.scalar_type()==dt && x.sizes().equals(shape) &&
         x.layout()==at::kStrided && x.is_contiguous() && !x.requires_grad() &&
         !x.is_inference() && !x.is_neg() && !x.is_conj(),"recycle input");
}

inline T norm(const Weights& w,const T& x,const Key& name){
    auto key=x.is_cuda()?c10::DispatchKey::AutocastCUDA:c10::DispatchKey::AutocastCPU;
    c10::impl::ExcludeDispatchKeyGuard disabled(key);
    auto dt=x.scalar_type();
    return at::layer_norm(x,{512},w.at(name+".weight").to(dt),w.at(name+".bias").to(dt),1e-5);
}

struct Pool {
    std::array<T,2> rows;
    I count;
    Pool(const T& msa,const T& mask){
        T valid=mask.any(-1);
        if(valid.all().item<bool>())valid=msa.ne(31).any(-1);
        rows={valid.nonzero().squeeze(-1),valid.logical_not().nonzero().squeeze(-1)};
        count=std::min<I>(1280,msa.size(0));
    }
    T draw()const{
        I left=count;
        std::vector<T> parts;
        for(const T& group:rows) {
            auto take=std::min(left,group.numel());
            if(!take)continue;
            // Keep the complete device permutation and the valid-then-invalid order.
            auto perm=at::randperm(group.numel(),group.options());
            parts.push_back(group.index({perm}).narrow(0,0,take));
            left-=take;
        }
        need(!left,"incomplete draw");
        return at::cat(parts,0);
    }
};

inline T dense(const Weights& f,const T& indices){
    auto gather=[&](const Key& k){return f.at(k).index_select(-2,indices);};
    auto tokens=gather("msa");
    auto x=at::zeros({tokens.size(0),tokens.size(1),34},tokens.options().dtype(at::kFloat));
    x.narrow(-1,0,32).scatter_(-1,tokens.unsqueeze(-1),1.);
    x.select(-1,32).copy_(gather("has_deletion"));
    x.select(-1,33).copy_(gather("deletion_value"));
    return x;
}

// All three callbacks must be deterministic, run on the same stream, leave
// the parameters and features intact, and never consume an extra random draw.
template<class Template,class MSA,class Stack,class Visit,class CycleNorm=std::nullptr_t>
std::pair<T,T> run(const Weights& w,const Weights& f,const T& inputs,
                   Template&& tm,MSA&& msa,Stack&& stack,Visit&& visit,CycleNorm normalize=nullptr){
    const auto dev=inputs.device();
    const bool amp=at::autocast::is_autocast_enabled(dev.type());
    need(!at::GradMode::is_enabled() && !c10::InferenceMode::is_enabled() &&
         (dev.is_cpu() || (dev==at::Device(at::kCUDA,0) && amp)) &&
         (!amp || at::autocast::get_autocast_dtype(dev.type())==at::kBFloat16),"recycle policy");
    const auto dt=amp?at::kBFloat16:at::kFloat;
    const I n=inputs.size(0),depth=f.at("msa").size(0);
    static constexpr bool medium=!std::is_same_v<CycleNorm,std::nullptr_t>;
    need(depth>=1 && depth<=16384,"MSA pool depth");
    if constexpr(medium)
        need(dev.is_cuda() && n>0 && ode_request::residue_capacity(n) && n*n*4096>(2ll<<30),"medium geometry");
    else need(dev.is_cpu() && n>=2 && n<=128,"CPU-only unbound recycle");
    check(inputs,dev,at::kFloat,{n,449});
    check(f.at("msa"),dev,at::kLong,{depth,n});
    check(f.at("msa_mask"),dev,at::kBool,{depth,n});
    for(auto name:{"has_deletion","deletion_value"}) check(f.at(name),dev,at::kFloat,{depth,n});
    check(f.at("relp"),dev,at::kFloat,{n,n,139});
    check(f.at("token_bonds"),dev,at::kFloat,{n,n});
    // Admission is once per invocation, before the first permutation.
    for(auto [name,cols]:std::array<std::pair<const char*,I>,9>{
        {{"linear_no_bias_sinit",449},{"linear_no_bias_zinit1",512},{"linear_no_bias_zinit2",512},
         {"relative_position_encoding.linear_no_bias",139},{"linear_no_bias_token_bond",1},
         {"linear_no_bias_z_cycle",512},{"linear_no_bias_s",512},{"msa_module.linear_no_bias_m",34},
         {"msa_module.linear_no_bias_s",449}}}){
        I out=std::string_view(name).starts_with("msa_module.")?128:512;
        check(w.at(Key(name)+".weight"),dev,at::kFloat,{out,cols});
    }
    for(auto prefix:{"layernorm_z_cycle.","layernorm_s."})
        for(auto field:{"weight","bias"}) check(w.at(Key(prefix)+field),dev,at::kFloat,{512});
    auto mm=[&](const T& x,const Key& name){return at::linear(x,w.at(name+".weight"));};
    auto si=mm(inputs,"linear_no_bias_sinit");
    auto zi=mm(si,"linear_no_bias_zinit1").unsqueeze(1)+mm(si,"linear_no_bias_zinit2").unsqueeze(0);
    zi=zi+mm(f.at("relp"),"relative_position_encoding.linear_no_bias");
    zi=zi+mm(f.at("token_bonds").unsqueeze(-1),"linear_no_bias_token_bond");
    check(si,dev,dt,{n,512});
    check(zi,dev,dt,{n,n,512});
    T s=at::zeros_like(si),z=at::zeros_like(zi);
    visit(si);visit(zi);
    Pool pool(f.at("msa"),f.at("msa_mask"));
    recycle36::Monitor monitor;
    for(I cycle=0;cycle<recycle36::rounds();++cycle){
        if constexpr(medium)z=zi+mm(normalize(z),"linear_no_bias_z_cycle");
        else z=zi+mm(norm(w,z,"layernorm_z_cycle"),"linear_no_bias_z_cycle");
        visit(z);
        {
            auto temp=tm(z);
            check(temp,dev,dt,{n,n,512});
            visit(temp);
            z=z+temp;
        }
        T ids=pool.draw();
        visit(ids);
        auto m=mm(dense(f,ids),"msa_module.linear_no_bias_m")+mm(inputs,"msa_module.linear_no_bias_s");
        check(m,dev,dt,{pool.count,n,128});
        visit(m);
        z=msa(std::move(m),std::move(z));
        s=si+mm(norm(w,s,"layernorm_s"),"linear_no_bias_s");
        check(s,dev,dt,{n,512});check(z,dev,dt,{n,n,512});
        visit(s);visit(z);
        std::tie(s,z)=stack(s,z);
        check(s,dev,dt,{n,512});check(z,dev,dt,{n,n,512});
        visit(s);visit(z);
        monitor.observe(unsigned(cycle)+1,s,z);
    }
    monitor.finish(pool);
    return {s,z};
}
}
