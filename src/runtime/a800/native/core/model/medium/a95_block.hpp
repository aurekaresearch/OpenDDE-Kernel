#include "geometry.hpp"
#pragma once
// Project P1 local diffusion block. Keep the three C128 adaptive norms,
// including the second norm on the first FP32 result. Single-sample context
// broadcasts across five independent coordinate draws.
#include "a95_launch.hpp"
#include "b93_cache.hpp"
namespace a95 {
using b66::T;
using b66::D;
using b66::Weights;
using b66::need;
using b93::detail::Group;
using b93::detail::fp;
using b93::detail::bf;
inline U ptr(const T& t){return reinterpret_cast<U>(t.const_data_ptr());}
inline void tensor(const T& t,D shape,at::Device dev,at::ScalarType dt){
    b93::detail::check(t,shape,dev,dt);
    need(t.is_contiguous() && !t.storage_offset() && !(ptr(t)%16),"atom dense");
}
struct Affine { T w,b,gain; };
struct Pack {
    Affine first,second,ff;
    T qg,qbias,kv,pw,pgain,gates,gbias,wo,up,down;
};
inline Pack pack(const Group& g){
    auto a=g.sub("attention_pair_bias"),c=g.sub("conditioned_transition_block"),t=a.sub("attention");
    auto matrix=[](const Group& module,const std::string& key){return module.get(key+".weight",{128,128});};
    auto bias=[](const Group& module,const std::string& key){return module.get(key+".bias",{128});};
    auto zero=at::zeros({128},bias(t,"linear_q").options());
    auto join=[](T x0,T x1){
        // Preserve FP32 concatenation even under ambient BF16 autocast.
        b93::detail::Exclude disable(x0);
        return at::cat({x0,x1},0).to(bf).contiguous();
    };
    auto norm=[&](const Group& mod){
        return Affine{join(matrix(mod,"linear_s"),matrix(mod,"linear_nobias_s")),
                      join(bias(mod,"linear_s"),zero),mod.get("layernorm_s.weight",{128})};
    };
    return {norm(a.sub("layernorm_a")),norm(a.sub("layernorm_kv")),norm(c.sub("adaln")),
            join(matrix(t,"linear_q"),matrix(t,"linear_g")),join(bias(t,"linear_q"),zero),
            join(matrix(t,"linear_k"),matrix(t,"linear_v")),
            a.get("linear_nobias_z.weight",{4,16}).to(bf),a.get("layernorm_z.weight",{16}),
            join(matrix(a,"linear_a_last"),matrix(c,"linear_s")),
            join(bias(a,"linear_a_last"),bias(c,"linear_s")),matrix(t,"linear_o").to(bf),
            join(c.get("linear_nobias_a1.weight",{256,128}),c.get("linear_nobias_a2.weight",{256,128})),
            c.get("linear_nobias_b.weight",{128,256}).to(bf)};
}
inline std::vector<Pack> prepare(const Weights& w,at::Device dev){
    need(!at::GradMode::is_enabled() && !c10::InferenceMode::is_enabled(),"atom packing mode");
    std::vector<Pack> result;
    result.reserve(6);
    for(std::string side:{"encoder","decoder"})for(int i=0;i<3;++i)
        result.push_back(pack({w,"diffusion_module.atom_attention_"+side+
            ".atom_transformer.diffusion_transformer.blocks."+std::to_string(i)+".",dev,false}));
    return result;
}
template<class Submit>
struct Core {
    Submit& issue;
    unsigned count=0;
    void send(const Invocation& v){
        check(v,count);
        issue(v);
        ++count;
    }
    T block(const Pack& p,const T& a,const T& s,const T& z){
        auto dev=a.device();
        need(count%8==0 && !at::GradMode::is_enabled() && !c10::InferenceMode::is_enabled()
             && at::autocast::is_autocast_enabled(dev.type()) &&
             at::autocast::get_autocast_dtype(dev.type())==bf,"atom inference contract");
        tensor(a,{5,ode_request::active().atoms,128},dev,fp);
        tensor(s,{1,ode_request::active().atoms,128},dev,fp);
        tensor(z,{1,ode_request::active().windows(),32,128,16},dev,fp);
        auto adaptive=[&](const Affine& norm,const T& in,at::ScalarType type){
            auto tmp=at::empty_like(s,s.options().dtype(bf));
            tensor(norm.gain,{128},dev,fp);
            send(plan(22,ptr(s),ptr(norm.gain),ptr(tmp)));
            auto y=at::linear(tmp,norm.w,norm.b);
            // Unlike the 2895-row token path, the ode_request::active().atoms-row conditioner cannot
            // use the 11670-row fused AdaLN. Use the original broadcast math.
            auto u=at::layer_norm(in,{128},{},{},1.e-5);
            auto scale=at::sigmoid(y.narrow(-1,0,128));
            return (scale*u+y.narrow(-1,128,128)).to(type);
        };
        auto u=adaptive(p.first,a,fp);
        auto alt=adaptive(p.second,u,bf);
        auto qg=at::linear(u.to(bf),p.qg,p.qbias);
        auto kv=at::linear(alt,p.kv);
        tensor(qg,{5,ode_request::active().atoms,256},dev,bf);
        tensor(kv,{5,ode_request::active().atoms,256},dev,bf);
        tensor(p.pw,{4,16},dev,bf);
        tensor(p.pgain,{16},dev,fp);
        auto out=at::empty({5,ode_request::active().atoms,128},a.options().dtype(bf));
        send(plan(23,ptr(qg),ptr(kv),ptr(z),ptr(p.pw),ptr(p.pgain),ptr(out)));
        auto gates=at::linear(s.to(bf),p.gates,p.gbias);
        auto gated=at::empty_like(out);
        send(plan(24,ptr(out),ptr(qg),ptr(gated)));
        auto add=[&](int offset,const T& update,const T& residual){
            auto gate=gates.narrow(-1,offset,128).expand({5,ode_request::active().atoms,128}).contiguous();
            auto dst=at::empty_like(a);
            tensor(update,{5,ode_request::active().atoms,128},dev,bf);
            tensor(gate,{5,ode_request::active().atoms,128},dev,bf);
            send(plan(25,ptr(gate),ptr(update),ptr(residual),ptr(dst)));
            return dst;
        };
        auto first=add(0,at::linear(gated,p.wo),a);
        auto ff=at::linear(adaptive(p.ff,first,bf),p.up);
        tensor(ff,{5,ode_request::active().atoms,512},dev,bf);
        auto hidden=at::empty({5,ode_request::active().atoms,256},ff.options());
        send(plan(26,ptr(ff),ptr(hidden),0));
        return add(128,at::linear(hidden,p.down),first);
    }
};
}
