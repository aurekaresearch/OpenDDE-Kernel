#pragma once
// Dense small-input structural refiner for the fixed FP32 CPU model.
#include <a75_aux.hpp>
#include <b75_template.hpp>

namespace host77 {
using a75::Group;
using a75::I;
using a75::T;
using a75::Key;
using a75::Weights;
using b66::need;

inline T attention(const Group& g,const T& s,const T& z,const T& extra) {
    const auto n=s.size(0);
    const Group a=g.sub("attention");
    const T u=g.ln(s,"layernorm_a");
    const T pair=g.linear(g.ln(z,"layernorm_z"),"linear_nobias_z").permute({2,0,1});
    const T mask=pair+extra.unsqueeze(0);
    auto heads=[n](T t){return t.view({n,8,64}).transpose(0,1);};
    const T q=heads(at::linear(u,a.w.at(a.path+"linear_q.weight"),
                                 a.w.at(a.path+"linear_q.bias")))/std::sqrt(64.);
    const T k=heads(a.linear(u,"linear_k"));
    const T v=heads(a.linear(u,"linear_v"));
    auto out=at::scaled_dot_product_attention(q,k,v,mask,0.,false,1.,false);
    auto gate=at::sigmoid(a.linear(u,"linear_g")).view({n,8,64});
    return a.linear((out.transpose(0,1)*gate).flatten(1),"linear_o");
}

template<class Observe>
std::pair<T,T> refine(const Weights& weights,T s,T z,const T& extra,Observe observe) {
    b75::policy();
    need(s.dim()==2 && s.size(0)>1 && s.size(0)<=256,"structural geometry");
    const auto n=s.size(0);
    b75::tensor(s,{n,512},at::kFloat);
    b75::tensor(z,{n,n,512},at::kFloat);
    b75::tensor(extra,{n,n},at::kFloat);
    need(weights.size()==228,"refiner tensor count");
    for(int layer=0;layer<4;++layer) {
        Group g{weights,"structural_token_refiner.blocks."+std::to_string(layer)+"."};
        b75::tensor(weights.at(g.path+"pair_transition.linear_no_bias_a.weight"),{1024,512},at::kFloat);
        b75::tensor(weights.at(g.path+"single_transition.linear_no_bias_a.weight"),{2048,512},at::kFloat);
        b75::tensor(weights.at(g.path+"attention_pair_bias.linear_nobias_z.weight"),{8,512},at::kFloat);
        z=g.pair(std::move(z));
        observe(layer,"pair",z);
        auto update=attention(g.sub("attention_pair_bias"),s,z,extra);
        observe(layer,"attention",update);
        s=s+update;
        observe(layer,"intermediate",s);
        auto ff=g.sub("single_transition").transition(s);
        observe(layer,"transition",ff);
        s=s+ff;
        observe(layer,"single",s);
    }
    return {s,z};
}
}
