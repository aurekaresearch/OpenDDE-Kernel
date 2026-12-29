#include "geometry.hpp"
#pragma once
#include "a95_block.hpp"
namespace a95 {
struct Skip{T tokens,query,context,pair;};
// ids is the immutable structural assignment already checked by B93 prepare.
template<class Blocks>
Skip encode(const Weights& w,const T& ids,const b93::Cache& cache,
            const T& trunk,const T& noisy,Blocks&& blocks){
    const auto dev=trunk.device();
    need(b93::detail::policy(trunk,false)==bf,"A95 AMP");
    tensor(trunk,{ode_request::active().m,512},dev,bf);
    tensor(noisy,{5,ode_request::active().atoms,3},dev,fp);
    tensor(ids,{ode_request::active().atoms},dev,at::kLong);
    tensor(cache.c_l,{ode_request::active().atoms,128},dev,fp);
    tensor(cache.p_lm,{1,ode_request::active().windows(),32,128,16},dev,fp);
    Group enc{w,"diffusion_module.atom_attention_encoder.",dev,false};
    auto token=enc.projection(trunk.unsqueeze(0),"s",128);
    auto c=cache.c_l.unsqueeze(0)+token.index_select(1,ids);
    auto q=c+enc.linear(noisy,"linear_no_bias_r",128,true);
    // Keep the original 64-window projection and tail. Never mutate the cache.
    auto cq=at::constant_pad_nd(c,{0,0,0,0+ode_request::active().pad()}).view({1,ode_request::active().windows(),32,128});
    auto ck=at::constant_pad_nd(c,{0,0,48,48+ode_request::active().pad()}).unfold(-2,128,32).transpose(-2,-1);
    auto pair=at::empty_like(cache.p_lm);
    for(int start=0;start<ode_request::active().windows();start+=64){
        int size=std::min(64,ode_request::active().windows()-start);
        auto ctx=cache.p_lm.narrow(1,start,size)
            +enc.linear(cq.narrow(1,start,size).unsqueeze(-2).relu(),"linear_no_bias_cl",16)
            +enc.linear(ck.narrow(1,start,size).unsqueeze(-3).relu(),"linear_no_bias_cm",16);
        auto h=ctx;
        for(int i:{1,3,5})h=enc.linear(h.relu(),"small_mlp."+std::to_string(i),16);
        pair.narrow(1,start,size).copy_(ctx+h);
    }
    q=blocks(q,c,pair);
    tensor(q,{5,ode_request::active().atoms,128},dev,fp);
    auto proj=enc.linear(q,"linear_no_bias_q",768).relu();
    auto tokens=at::zeros_like(proj.narrow(1,0,ode_request::active().m),{},at::MemoryFormat::Contiguous);
    auto counts=at::zeros({ode_request::active().m},proj.options());
    // Single process diagnostic. Match scatter_sum's deterministic window only.
    {
        struct ScatterScope {
            at::Context& ctx=at::globalContext();
            bool saved=ctx.deterministicAlgorithms(), warn=ctx.deterministicAlgorithmsWarnOnly();
            ScatterScope(){ctx.setDeterministicAlgorithms(true,false);}
            ~ScatterScope(){ctx.setDeterministicAlgorithms(saved,warn);}
        } scope;
        tokens.scatter_add_(1,ids.view({1,ode_request::active().atoms,1}).expand_as(proj),proj);
        counts.scatter_add_(0,ids,at::ones({ode_request::active().atoms},proj.options()));
    }
    counts.masked_fill_(counts<1,1);
    tokens.div_(counts.view({1,ode_request::active().m,1}));
    tensor(tokens,{5,ode_request::active().m,768},dev,bf);
    return {tokens,q,c,pair};
}
template<class Blocks>
T decode(const Weights& w,const T& ids,const Skip& skip,const T& features,Blocks&& blocks){
    auto dev=features.device();
    need(b93::detail::policy(features,false)==bf,"A95 AMP");
    tensor(ids,{ode_request::active().atoms},dev,at::kLong);
    tensor(features,{5,ode_request::active().m,768},dev,fp);
    Group dec{w,"diffusion_module.atom_attention_decoder.",dev,false};
    auto q=dec.linear(features,"linear_no_bias_a",128).index_select(1,ids)+skip.query;
    q=blocks(q,skip.context,skip.pair);
    tensor(q,{5,ode_request::active().atoms,128},dev,fp);
    auto result=dec.linear(dec.norm(q,"layernorm_q"),"linear_no_bias_out",3,true);
    tensor(result,{5,ode_request::active().atoms,3},dev,fp);
    return result;
}
}
