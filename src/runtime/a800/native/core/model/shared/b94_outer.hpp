#include "geometry.hpp"
#pragma once
#include "b94_token.hpp"
namespace b94 {
// The three outer roles are separate from the 552-token pack. Both norms
// and the precision-tagged linear are FP32, not ordinary AMP projections.
inline const T& outer_weight(const Weights& w,const K& path,const D& shape,at::Device d){
    need(w.size()==3,"B94 outer inventory");
    const auto& t=w.at("diffusion_module."+path+".weight");
    detail::check(t,d,shape,fp);return t;
}
inline T assemble(const Weights& w,const T& tokens,const T& s){
    auto d=s.device();detail::policy(d);
    detail::check(s,d,{5,ode_request::active().m,512},fp);
    need(tokens.scalar_type()==bf || tokens.scalar_type()==fp,"B94 tokens");
    detail::check(tokens,d,{5,ode_request::active().m,768},tokens.scalar_type());
    detail::NoAmp off(d);
    auto a=tokens.to(fp);
    auto ln=at::layer_norm(s,{512},outer_weight(w,"layernorm_s",{512},d));
    return a+at::linear(ln,outer_weight(w,"linear_no_bias_s",{768,512},d));
}
inline T finish(const Weights& w,const T& y){
    auto d=y.device();detail::policy(d);
    detail::check(y,d,{5,ode_request::active().m,768},fp);
    detail::NoAmp off(d);
    return at::layer_norm(y,{768},outer_weight(w,"layernorm_a",{768},d));
}
}
