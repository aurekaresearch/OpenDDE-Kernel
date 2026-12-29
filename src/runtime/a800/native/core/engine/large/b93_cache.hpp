#include "geometry.hpp"
#pragma once
// A39 CAP24 small P1, stock35fe. After B92 + full refiner. No denoiser.
// Caller owns release, Job, device + stream, BF16 AMP, no hooks/capture.
// Fields are the structural branch (physical B63 mask, not residue ids).
#include <a75_aux.hpp>
#include <c10/core/impl/LocalDispatchKeySet.h>
#include <numbers>
#include <iostream>
#include "b93_image.hpp"
#include <b77_expand.hpp>

namespace b93 {
using b66::T;
using b66::Weights;
using b66::need;
using b66::D;
using I=int64_t;
using K=std::string;
struct Cache { T pair_z,p_lm,c_l; };

namespace detail {
constexpr auto bf=at::kBFloat16, fp=at::kFloat;
inline void check(const T& t,const D& dims,at::Device dev,at::ScalarType dt) {
    need(t.defined() && t.device()==dev && t.scalar_type()==dt && t.layout()==at::kStrided
         && !t.requires_grad() && !t.is_inference() && !t.is_neg() && !t.is_conj()
         && t.sizes().equals(dims),"B93 tensor contract");
}
inline auto policy(const T& x,bool cpu_stock){
    need(x.defined() && (x.is_cpu() || x.device()==at::Device(at::kCUDA,0))
         && !at::GradMode::is_enabled() && !c10::InferenceMode::is_enabled()
         && (!cpu_stock || x.is_cpu()),"B93 eager policy");
    const auto d=x.device().type();
    const bool amp=at::autocast::is_autocast_enabled(d);
    need(amp?at::autocast::get_autocast_dtype(d)==bf:x.is_cpu(),"B93 BF16 AMP required");
    return amp?bf:fp;
}
struct Exclude {
    c10::impl::ExcludeDispatchKeyGuard off;
    explicit Exclude(const T& t):off(t.is_cuda()?c10::DispatchKey::AutocastCUDA:
                                               c10::DispatchKey::AutocastCPU){}
};
struct Group {
    const Weights& w;
    K p;
    at::Device dev;
    bool cpu_stock;
    Group sub(const K& role)const{return {w,p+role+".",dev,cpu_stock};}
    const T& get(const K& role,D shape)const{
        const T& v=w.at(p+role);
        check(v,shape,dev,fp);
        need(v.is_contiguous(),"B93 parameter");
        return v;
    }
    T linear(const T& x,const K& k,I out,bool force=false)const{
        const auto& wt=get(k+".weight",{out,x.size(-1)});
        if(!force)return at::linear(x,wt);
        // The Python disabled_autocast context targets CUDA/MPS, NOT CPU.
        // cpu_stock is an oracle mode only, inaccessible for CUDA.
        if(cpu_stock)return at::linear(x.to(fp),wt).to(x.scalar_type());
        Exclude off(x);
        return at::linear(x.to(fp),wt).to(x.scalar_type());
    }
    T norm(const T& x,const K& k,bool bias=false)const{
        const I c=x.size(-1);
        Exclude off(x);
        const auto dt=x.scalar_type();
        T w0=get(k+".weight",{c}).to(dt);
        T b0=bias?get(k+".bias",{c}).to(dt):T{};
        return at::layer_norm(x,{c},w0,b0,1.e-5);
    }
    T projection(const T& x,const K& tag,I width)const{
        return linear(norm(x,"layernorm_"+tag),"linear_no_bias_"+tag,width,true);
    }
    T transition(const T& x)const{
        const I width=x.size(-1);
        auto flat=x.reshape({-1,width});
        need(flat.size(0)<=262144,"B93 transition size");
        auto result=at::empty_like(flat);
        I start=0;
        for(const auto& rows:flat.chunk(x.size(-2)>=3200?8:1,0)){
            auto y=norm(rows,"layernorm1",true);
            auto a=linear(y,"linear_no_bias_a",2*width);
            at::silu_(a);
            auto b=linear(y,"linear_no_bias_b",2*width);
            y.reset();
            b.mul_(a);
            a.reset();
            result.narrow(0,start,rows.size(0)).copy_(linear(b,"linear_no_bias",width));
            start+=rows.size(0);
        }
        need(start==flat.size(0),"B93 split coverage");
        return result.view(x.sizes());
    }
};

template<class Issue>
inline T conditioning(const Group& g,const T& relp,const T& z,Issue& issue,const Weights* streamed){
    auto project=[&](const T& x,const K& tag){
        if(!x.is_cuda() || x.numel()/512<I(min_rows) || x.size(1)%16==0)
            return g.projection(x,tag,256);
        need(x.dim()==3 && x.scalar_type()==bf && x.size(2)==512 &&
             x.is_contiguous() && x.stride(0)==512*x.size(1) && x.stride(1)==512,
             "B93 pair row layout");
        T ln=at::empty_like(x);
        {
            auto gain=g.get("layernorm_"+tag+".weight",{512}).to(bf);
            auto ptr=[](const T& t){return reinterpret_cast<U>(t.const_data_ptr());};
            issue(row_call(ptr(x),ptr(gain),ptr(ln),x.numel()/512,x.size(1),true));
        }
        return g.linear(ln,"linear_no_bias_"+tag,256,true);
    };
    const I m=z.size(0);
    const I tile=z.is_cuda()?I(tile_rows(m)):m;
    I made=0,high=0;
    auto prefix=[&](I start,I count){
        auto short_z=project(z.narrow(0,start,count),"z_trunk");
        T part;
        if(streamed){
            need(start==made && count<=tile,"relative producer order");
            part=b77::relative_rows(*streamed,start,count);
            check(part,{count,m,139},z.device(),fp);
            need(part.is_contiguous(),"relative rows contiguous");
            if(relp.defined())need(at::equal(part.view(at::kInt),relp.narrow(0,start,count).view(at::kInt)),
                                  "relative row bits");
            made+=count;
            high=std::max(high,count);
        }else part=relp.narrow(0,start,count);
        auto pos=g.linear(part,"relpe.linear_no_bias",256);
        part.reset();
        return project(at::cat({short_z,pos},-1),"z");
    };
    T pair;
    if(tile==m)pair=prefix(0,m);
    else for(I start=0;start<m;start+=tile){
        I count=std::min(tile,m-start);
        auto slab=prefix(start,count);
        if(!start)pair=slab.new_empty({m,m,256});
        pair.narrow(0,start,count).copy_(slab);
    }
    if(streamed){
        need(made==m && high==tile,"all relative rows");
        std::cout<<"PAIR_STREAM "<<m<<" "<<made<<" "<<high<<" "<<relp.defined()<<"\n";
    }
    auto flat=pair.view({-1,256});
    for(auto name:{"transition_z1","transition_z2"}){
        // Python's augmented slice assignment bumps the base twice.
        for(I start=0;start<flat.size(0);start+=262144){
            auto rows=flat.narrow(0,start,std::min<I>(262144,flat.size(0)-start));
            rows.add_(g.sub(name).transition(rows));
            flat.narrow(0,start,rows.size(0)).copy_(rows);
        }
    }
    return pair.contiguous();
}

template<class Issue>
Cache prepare(const Weights& w,const Weights& f,const T& z,Issue&& issue,bool cpu_stock,bool stream=false){
    const auto dt=policy(z,cpu_stock);
    const auto dev=z.device();
    check(z,{ode_request::active().m,ode_request::active().m,512},dev,dt);
    auto field=[&](const K& k,D shape,at::ScalarType type=at::kLong)->const T&{
        const auto& v=f.at(k);
        check(v,shape,dev,type);
        return v;
    };
    const T& ids=field("atom_to_token_idx",{ode_request::active().atoms});
    need(ids.is_same(field("atom_to_structural_token_idx",{ode_request::active().atoms})),"B93 not structural atom map");
    need(ids.min().item<I>()>=0 && ids.max().item<I>()<ode_request::active().m,"B93 atom index");
    T relp;
    if(!stream || f.contains("relp"))
        relp=field("relp",{ode_request::active().m,ode_request::active().m,139},fp);
    if(stream){
        need(z.is_cuda() && !cpu_stock && f.size()==(relp.defined()?71u:70u),"relative request");
        for(auto k:{"token_index","entity_id","asym_id","sym_id","residue_index"})
            field(k,{z.size(0)});
    }
    const auto& d=field("d_lm",{ode_request::active().windows(),32,128,3},fp);
    const auto& v=field("v_lm",{ode_request::active().windows(),32,128,1},at::kBool);
    auto valid=field("pad_info.mask_trunked",{32,ode_request::active().windows(),128},at::kBool).transpose(0,1);
    Group cond{w,"diffusion_module.diffusion_conditioning.",dev,cpu_stock};
    auto pair=conditioning(cond,relp,z,issue,stream?&f:nullptr);
    check(pair,{ode_request::active().m,ode_request::active().m,256},dev,dt);
    Group atom{w,"diffusion_module.atom_attention_encoder.",dev,cpu_stock};
    auto c=atom.linear(field("ref_pos",{ode_request::active().atoms,3},fp),"linear_no_bias_ref_pos",128,true);
    c=c+atom.linear(at::asinh(field("ref_charge",{ode_request::active().atoms})).reshape({ode_request::active().atoms,1}),"linear_no_bias_ref_charge",128);
    auto mask=field("ref_mask",{ode_request::active().atoms}).reshape({ode_request::active().atoms,1});
    auto tags=at::cat({mask,field("ref_element",{ode_request::active().atoms,128}),
                       field("ref_atom_name_chars",{ode_request::active().atoms,4,64}).flatten(1)},1);
    c=(c+atom.linear(tags.to(c.scalar_type()),"linear_no_bias_f",128))*mask;
    auto p=atom.linear(d,"linear_no_bias_d",16,true)*v*valid.unsqueeze(-1);
    auto inv=at::reciprocal(1+d.pow(2).sum(-1,true));
    p=p+atom.linear(inv,"linear_no_bias_invd",16)*v;
    p=p+atom.linear(v.to(p.scalar_type()),"linear_no_bias_v",16);
    p=p.unsqueeze(0);
    // Multiple slabs: preserve padding at token zero and gather before LN.
    auto q=at::constant_pad_nd(ids,{0,0+ode_request::active().pad()}).view({ode_request::active().windows(),32}).unsqueeze(-1);
    auto k=at::constant_pad_nd(ids,{48,48+ode_request::active().pad()}).unfold(0,128,32).unsqueeze(1);
    for(int start=0;start<ode_request::active().windows();start+=64){
    const int count=std::min(64,ode_request::active().windows()-start);
    auto dense=pair.index({q.narrow(0,start,count).expand({count,32,128}),
                           k.narrow(0,start,count).expand({count,32,128})});
    T norm;
    if(z.is_cuda() && U(count)*4096>=min_rows){
        need(dense.is_contiguous() && dense.scalar_type()==bf,"B93 dense row layout");
        auto gain=atom.get("layernorm_z.weight",{256}).to(bf);
        norm=at::empty_like(dense);
        auto ptr=[](const T& t){return reinterpret_cast<U>(t.const_data_ptr());};
        const auto cmd=plan(ptr(dense),ptr(gain),ptr(norm),count*4096);
        issue(cmd); // caller must submit image 21 now on the current stream
    } else norm=atom.norm(dense,"layernorm_z");
    dense.reset();
    auto extra=atom.linear(norm,"linear_no_bias_z",16,true);
    auto part=p.narrow(1,start,count);
    part.copy_(part+extra.unsqueeze(0));
    }
    check(p,{1,ode_request::active().windows(),32,128,16},dev,fp);
    check(c,{ode_request::active().atoms,128},dev,fp);
    return {pair,p,c};
}

inline T single(const Weights& w,const T& sigma,const T& embedded,const T& s,bool cpu_stock){
    const auto dt=policy(s,cpu_stock);
    const auto dev=s.device();
    check(s,{ode_request::active().m,512},dev,dt);
    check(embedded,{ode_request::active().m,449},dev,fp);
    check(sigma,{5},dev,fp);
    Group g{w,"diffusion_module.diffusion_conditioning.",dev,cpu_stock};
    auto base=g.projection(at::cat({s,embedded},-1),"s",512);
    auto time=at::log(at::clamp_min(sigma/16.,1.e-10))/4.;
    auto phi=at::cos((2.*std::numbers::pi)*(time.unsqueeze(-1)*g.get("fourier_embedding.w",{256})
                      +g.get("fourier_embedding.b",{256})));
    auto out=base.unsqueeze(0)+g.projection(phi.to(base.scalar_type()),"n",512).unsqueeze(1);
    for(auto name:{"transition_s1","transition_s2"})out=out+g.sub(name).transition(out);
    check(out,{5,ode_request::active().m,512},dev,fp);
    return out;
}
} // detail

// w: union of the full-name FP32 conditioning and atom encoder roles.
// No identity-changing device transfer between B92 and prepare.
template<class Issue>
Cache prepare(const Weights& w,const Weights& fields,const T& z,Issue&& issue){
    return detail::prepare(w,fields,z,std::forward<Issue>(issue),false);
}
// Per denoising step, not reusable across sigma changes.
inline T single(const Weights& w,const T& sigma,const T& embedded,const T& s){
    return detail::single(w,sigma,embedded,s,false);
}
} // b93
