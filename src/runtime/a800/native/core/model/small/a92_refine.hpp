#include "geometry.hpp"
#pragma once
#include <a92_launch.hpp>
#include <b88_aux.hpp>

// Read the 228 original FP32 roles, preserve the order of both
// directions and both materialized transposes. Launch owns the device context.
namespace a92 {
using namespace b88::detail;
using b88::T;
using b88::K;
using b88::D;
using b88::I;
using b88::Weights;
using b88::need;
template<class Launch>
struct Refine {
    Launch& launch;
    unsigned count=0;
    void issue(Invocation v){
        validate(v,count);
        launch(v);
        ++count;
    }
    T tm(const Group& g,const T& z,bool incoming){
        dense(z,{ode_request::active().m,ode_request::active().m,512},g.dev,bf);
        auto weights=[&](K which){
            return at::cat({g.get("linear_a_"+which+".weight",{512,512}),
                            g.get("linear_b_"+which+".weight",{512,512})},0).to(bf);
        };
        auto packed=at::stack({weights("p"),weights("g")},1).reshape({2048,512});
        auto wo=g.get("linear_z.weight",{512,512}).to(bf);
        auto wg=g.get("linear_g.weight",{512,512}).to(bf);
        auto affine=[&](const K& key){return ptr(g.get("layer_norm_"+key,{512}));};
        const int64_t width=ode_request::active().m,pitch=(width+15)/16*16;
        auto xin=at::empty({pitch*pitch,512},z.options());
        auto x=at::empty({512,pitch,pitch},z.options());
        {
            auto ab=at::empty({1024,pitch,pitch},z.options());
            ab.narrow(1,width,pitch-width).zero_();
            ab.narrow(2,width,pitch-width).zero_();
            issue(build(14,{ptr(z),affine("in.weight"),affine("in.bias"),ptr(xin)}));
            issue(build(15,{ptr(xin),ptr(packed),ptr(z),ptr(ab)}));
            auto a=ab.narrow(0,0,512),b=ab.narrow(0,512,512);
            if(incoming)at::matmul_out(x,a.transpose(-1,-2),b);
            else at::matmul_out(x,a,b.transpose(-1,-2));
        }
        auto update=at::empty_like(z);
        auto xo=at::empty_like(xin);
        issue(build(16,{ptr(x),affine("out.weight"),affine("out.bias"),ptr(xo)}));
        issue(build(17,{ptr(xo),ptr(xin),ptr(z),ptr(wo),ptr(wg),ptr(update)}));
        return update;
    }
    T row(const Group& g,const T& x,bool flat){
        dense(x,flat?D{ode_request::active().m*ode_request::active().m,512}:D{ode_request::active().m,ode_request::active().m,512},g.dev,bf);
        auto type=flat?bf:at::kFloat;
        auto w=g.get("weight",{512}).to(type);
        auto b=g.get("bias",{512}).to(type);
        auto y=at::empty_like(x);
        issue(build(flat?19:18,{ptr(x),ptr(w),ptr(b),ptr(y)}));
        return y;
    }
    T attention(const Group& g,const T& z){
        auto mask=at::ones({ode_request::active().m,ode_request::active().m},z.options().dtype(at::kByte));
        auto y=row(g.sub("layer_norm"),z,false);
        auto bias=g.linear(y,"linear",16);
        auto w=[&](K k){return g.get("mha.linear_"+k+".weight",{512,512});};
        auto packed=at::linear(y,at::cat({w("q"),w("k"),w("v"),w("g")},0));
        dense(packed,{ode_request::active().m,ode_request::active().m,2048},g.dev,bf);
        dense(bias,{ode_request::active().m,ode_request::active().m,16},g.dev,bf);
        T gated;
        if(axis_aligned()){
            const auto pitch=(z.size(0)+63)/64*64;
            auto heads=bias.permute({2,0,1}).contiguous();
            auto tiles=at::empty({16,pitch,pitch},z.options());
            gated=at::empty_like(z);
            issue(build(11,{ptr(heads),ptr(tiles)}));
            issue(build(12,{ptr(packed),ptr(tiles),ptr(mask),ptr(gated)}));
        }else{
            auto core=at::empty_like(z);
            gated=at::empty_like(z);
            issue(build(11,{ptr(packed),ptr(bias),ptr(mask),ptr(core)}));
            issue(build(12,{ptr(core),ptr(packed),ptr(gated)}));
        }
        return g.linear(gated,"mha.linear_o",512);
    }
    T transition(const Group& g,const T& z){
        dense(z,{ode_request::active().m,ode_request::active().m,512},g.dev,bf);
        auto x=row(g.sub("layernorm1"),z.view({ode_request::active().m*ode_request::active().m,512}),true);
        auto w=[&](K k){return g.get("linear_no_bias_"+k+".weight",{1024,512}).to(bf);};
        auto packed=at::stack({w("a"),w("b")},1).view({2048,512});
        auto h=at::empty({ode_request::active().m*ode_request::active().m,1024},z.options());
        issue(build(20,{ptr(x),ptr(packed),ptr(h)}));
        auto dst=at::empty_like(x);
        auto wo=g.get("linear_no_bias.weight",{512,1024}).to(bf);
        auto slice=dst.narrow(0,0,ode_request::active().m*ode_request::active().m);
        at::matmul_out(slice,h,wo.t());
        need(dst._version()==1,"refiner PT write count");
        return dst.view_as(z);
    }
    // Both APB norms fall below the stock wrapper's 65536-row threshold.
    T single(const Group& g,const T& s,const T& z,const T& extra){
        auto a=g.sub("attention");
        auto u=g.ln(s,"layernorm_a");
        auto b=g.linear(g.ln(z,"layernorm_z"),"linear_nobias_z",8).permute({2,0,1});
        auto heads=[](T t){return t.view({ode_request::active().m,8,64}).transpose(0,1);};
        auto q=heads(a.linear(u,"linear_q",512,true))/std::sqrt(64.);
        auto k=heads(a.linear(u,"linear_k",512));
        auto v=heads(a.linear(u,"linear_v",512));
        auto out=at::scaled_dot_product_attention(q.to(at::kFloat),k.to(at::kFloat),v.to(at::kFloat),
                 (b+extra.unsqueeze(0)).to(at::kFloat),0.,false,1.,false).to(bf);
        auto gate=at::sigmoid(a.linear(u,"linear_g",512)).view({ode_request::active().m,8,64});
        return a.linear((out.transpose(0,1)*gate).flatten(1),"linear_o",512);
    }
    template<class Watch>
    std::pair<T,T> run(const Weights& w,T s,T z,const T& extra,Watch watch){
        auto d=z.device();
        need(!count && w.size()==228 && !at::GradMode::is_enabled() &&
             !c10::InferenceMode::is_enabled() && at::autocast::is_autocast_enabled(d.type()) &&
             at::autocast::get_autocast_dtype(d.type())==bf,"refiner contract");
        dense(s,{ode_request::active().m,512},d,bf);
        dense(z,{ode_request::active().m,ode_request::active().m,512},d,bf);
        dense(extra,{ode_request::active().m,ode_request::active().m},d,bf);
        for(int i=0;i<4;++i){
            Group g{w,"structural_token_refiner.blocks."+std::to_string(i)+".",d};
            z=z+tm(g.sub("tri_mul_out"),z,false);
            watch(i,"out",z);
            z=z+tm(g.sub("tri_mul_in"),z,true);
            watch(i,"in",z);
            for(auto key:{"tri_att_start","tri_att_end"}){
                z=(z+attention(g.sub(key),z)).transpose(0,1).contiguous();
                watch(i,key,z);
            }
            z=z+transition(g.sub("pair_transition"),z);
            watch(i,"pair",z);
            auto apb=single(g.sub("attention_pair_bias"),s,z,extra);
            watch(i,"attention",apb);
            s=s+apb;
            watch(i,"intermediate",s);
            auto f=g.sub("single_transition");
            auto u=f.ln(s,"layernorm1");
            auto lhs=f.linear(u,"linear_no_bias_a",2048);
            at::silu_(lhs);
            auto rhs=f.linear(u,"linear_no_bias_b",2048);
            rhs.mul_(lhs);
            auto ff=at::empty_like(s);
            ff.copy_(f.linear(rhs,"linear_no_bias",512));
            watch(i,"transition",ff);
            s=s+ff;
            watch(i,"single",s);
        }
        need(count==64,"refiner incomplete");
        return {std::move(s),std::move(z)};
    }
};
}
