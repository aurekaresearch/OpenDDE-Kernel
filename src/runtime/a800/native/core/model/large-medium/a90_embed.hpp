#pragma once
// The caller owns the device, autocast policy, SDPA provider and stream.
// Visit must consume each observation synchronously or explicitly retain it.
#include "embed.hpp"
#include "a88_recycle.hpp"

namespace a90 {
using namespace a88;
using host76::Slabs;
using host76::adaptive;
using host76::bias_linear;
using a75::Group;

inline T coordinate(const Group& g,const T& x,const Key& role){
    // Match the original CUDA precision override. On CPU the original
    // accelerator-only guard does not suppress the CPU autocast key.
    c10::impl::ExcludeDispatchKeyGuard full(c10::DispatchKey::AutocastCUDA);
    return g.linear(x,role).to(x.scalar_type());
}

inline T local(const Group& g,const Slabs& windows,const T& x,const T& c,const T& pair,const T& valid){
    auto block=g.sub("attention_pair_bias");
    auto a=adaptive(block.sub("layernorm_a"),x,c);
    auto kv=adaptive(block.sub("layernorm_kv"),a,c);
    auto z=at::layer_norm(pair,{16},g.w.at(block.path+"layernorm_z.weight"));
    auto beta=block.linear(z,"linear_nobias_z").permute({3,0,1,2});
    auto att=block.sub("attention");
    auto heads=[&](T v){return v.view({windows.count,4,32}).transpose(0,1);};
    auto q=windows.q(heads(bias_linear(att,a,"linear_q"))/std::sqrt(32.));
    auto k=windows.k(heads(att.linear(kv,"linear_k")));
    auto v=windows.k(heads(att.linear(kv,"linear_v")));
    // Construct the finite padding value in query dtype *before* adding
    // the head bias. Keep autocast enabled on the original SDPA entry.
    T pad=at::zeros(valid.sizes(),q.options()).masked_fill(valid.logical_not(),-1.e10);
    auto mask=(pad.unsqueeze(0)+beta).to(at::kFloat);
    auto out=at::scaled_dot_product_attention(q.to(at::kFloat),k.to(at::kFloat),v.to(at::kFloat),
                                              mask,0.,false,1.,false).to(q.scalar_type());
    out=out.reshape({4,-1,32}).narrow(1,0,windows.count).transpose(0,1);
    auto gated=out*at::sigmoid(att.linear(a,"linear_g")).view({windows.count,4,32});
    T y=at::sigmoid(bias_linear(block,c,"linear_a_last"))*att.linear(gated.flatten(1),"linear_o")+x;
    auto ff=g.sub("conditioned_transition_block");
    auto u=adaptive(ff.sub("adaln"),y,c);
    auto hidden=at::silu(ff.linear(u,"linear_nobias_a1"))*ff.linear(u,"linear_nobias_a2");
    return at::sigmoid(bias_linear(ff,c,"linear_s"))*ff.linear(hidden,"linear_nobias_b")+y;
}

template<bool MultiWindow=false,class Visit>
T embed(const Weights& w,const Weights& f,I n,Visit&& visit){
    const auto& ids=f.at("atom_to_token_idx");
    const auto dev=ids.device();
    const bool amp=at::autocast::is_autocast_enabled(dev.type());
    const I a=ids.numel();
    need(!at::GradMode::is_enabled() && !c10::InferenceMode::is_enabled()
         && (dev.is_cpu() || (dev==at::Device(at::kCUDA,0) && amp))
         && (!amp || at::autocast::get_autocast_dtype(dev.type())==at::kBFloat16)
         && w.size()==93 && f.size()==12 && n>=2 && a>=n &&
         (MultiWindow ? (n && n<=2147483647u/512/n && a<=16384) : (n<=128 && a<=2048)),"input policy");
    const Slabs window(a);
    for(const auto& [name,t]:w){
        need(name.starts_with("input_embedder.atom_attention_encoder."),"input role");
        check(t,dev,at::kFloat,t.sizes().vec());
    }
    auto get=[&](const Key& name,D dims,at::ScalarType type=at::kLong){
        auto t=f.at(name);
        check(t,dev,type,dims);
        return t;
    };
    check(ids,dev,at::kLong,{a});
    need(ids.min().item<I>()==0 && ids.max().item<I>()==n-1,"token indices");
    Group g{w,"input_embedder.atom_attention_encoder."};
    auto valid=get("pad_info.mask_trunked",{32,window.groups,128},at::kBool).transpose(0,1);
    auto mask=get("ref_mask",{a}).view({a,1});
    auto tags=at::cat({mask,get("ref_element",{a,128}),
                      get("ref_atom_name_chars",{a,4,64}).flatten(1)},1).to(at::kFloat);
    auto c=coordinate(g,get("ref_pos",{a,3},at::kFloat),"linear_no_bias_ref_pos")+
           g.linear(at::asinh(get("ref_charge",{a})).view({a,1}),"linear_no_bias_ref_charge");
    c=(c+g.linear(tags,"linear_no_bias_f"))*mask;
    auto d=get("d_lm",{window.groups,32,128,3},at::kFloat);
    auto v=get("v_lm",{window.groups,32,128,1},at::kBool);
    auto p=coordinate(g,d,"linear_no_bias_d")*v*valid.unsqueeze(-1);
    p=p+g.linear(at::reciprocal(d.pow(2).sum(-1,true)+1),"linear_no_bias_invd")*v;
    p=p+g.linear(v.to(at::kFloat),"linear_no_bias_v");
    // The stock evaluation loop writes a fresh plane once per 64 windows.
    // Slice each affine before the MLP to preserve GEMM shapes on the tail.
    auto pair=at::empty_like(p);
    const auto queries=window.q(c),keys=window.k(c);
    for(I first=0;first<window.groups;first+=64){
        const I count=std::min<I>(64,window.groups-first);
        auto part=[&](const T& x){return x.narrow(0,first,count);};
        auto ctx=part(p)+g.linear(at::relu(part(queries).unsqueeze(-2)),"linear_no_bias_cl")+
                         g.linear(at::relu(part(keys).unsqueeze(-3)),"linear_no_bias_cm");
        auto h=ctx;
        for(int i:{1,3,5})h=g.linear(at::relu(h),"small_mlp."+std::to_string(i));
        part(pair).copy_(ctx+h);
    }
    p.reset();
    auto q=c.clone();
    visit(q);visit(c);visit(pair);
    for(int i=0;i<3;++i){
        q=local(g.sub("atom_transformer.diffusion_transformer.blocks."+std::to_string(i)),
                window,q,c,pair,valid);
        visit(q);
    }
    auto projection=g.linear(q,"linear_no_bias_q");
    visit(projection);
    auto projected=at::relu(projection);
    // Match the stock version-zero factory before scatter and division.
    auto token=at::zeros_like(projected.narrow(0,0,n),{},at::MemoryFormat::Contiguous);
    T count=at::zeros({n},projected.options());
    // Single process diagnostic. Match scatter_sum's deterministic window only.
    {
        struct ScatterScope {
            at::Context& ctx=at::globalContext();
            bool saved=ctx.deterministicAlgorithms(), warn=ctx.deterministicAlgorithmsWarnOnly();
            ScatterScope(){ctx.setDeterministicAlgorithms(true,false);}
            ~ScatterScope(){ctx.setDeterministicAlgorithms(saved,warn);}
        } scope;
        token.scatter_add_(0,ids.unsqueeze(1).expand({a,384}),projected);
        count.scatter_add_(0,ids,at::ones({a},projected.options()));
    }
    need(count.min().item<float>()>=1,"empty token");
    token.div_(count.unsqueeze(1));
    visit(token);
    auto s=at::cat({token,get("restype",{n,32},at::kFloat),get("profile",{n,32},at::kFloat),
                    get("deletion_mean",{n},at::kFloat).reshape({n,1})},1);
    check(s,dev,at::kFloat,{n,449});
    visit(s);
    return s;
}
}
