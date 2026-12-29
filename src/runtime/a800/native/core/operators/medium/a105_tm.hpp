#pragma once
#include <geometry.hpp>
// Auxiliary TM keeps a separate residual. Reuse only the two dead projection
// buffers for the output normalization and gated update on the same stream.
#include "b88_aux.hpp"
namespace a105 {
using b66::T;
using b66::Weights;
using b66::need;
using b88::detail::Group;
using b88::detail::ptr;
using b88::detail::dense;
using b88::detail::bf;
using a84::Invocation;
using a84::U;
using I=int64_t;

struct Shape {
    unsigned n,pitch,rows,tiles,blocks;
    explicit Shape(unsigned length):n(length),pitch((n+15)/16*16),rows(n*n),
        tiles((n+63)/64),blocks((rows+63)/64){
        // Both scalar alignment classes are compiled. Under the flat
        // PT limit the column tile count is never a multiple of 16.
        need(n>128 && (n<=512 || ode_request::bridge_pair(n)) && tiles%16,"auxiliary TM domain");
    }
    Invocation call(unsigned step,std::initializer_list<U> addresses)const{
        const auto count=step==3?6u:4u;
        need(step<4 && addresses.size()==count,"TM argument count");
        for(auto p:addresses)need(p && p%16==0,"TM device alignment");
        Invocation v{0,0,0,{1,1,1},addresses};
        constexpr unsigned eps=std::bit_cast<unsigned>(1e-5f);
        auto set=[&](unsigned index,unsigned threads,unsigned shared,unsigned x,unsigned y,std::initializer_list<U> tail){
            v.index=index; v.threads=threads; v.smem=shared; v.grid={x,y,1};
            v.args.insert(v.args.end(),tail);
            v.args.insert(v.args.end(),{0,0});
        };
        switch(step){
        case 0:set(rows%16?14:35,256,2048,blocks,1,{rows,512,eps});break;
        case 1:set(n%16?15:56,128,32768,16,n*((n+127)/128),{n,pitch/8,(n+127)/128});break;
        case 2:set(n%16?16:55,256,32768,n*tiles,1,{n,pitch,512,tiles,eps});break;
        case 3:set(rows%16?17:36,128,49152,4,blocks,{rows});break;
        }
        return v;
    }
};

namespace detail {
template<class Launch>
T step(const Group& g,const T& z,bool incoming,Launch& issue){
    Shape shape(z.size(0));
    const I n=shape.n,p=shape.pitch,area=p*p;
    dense(z,{n,n,512},g.dev,bf);
    b88::detail::Exclude guard(z);
    auto matrix=[&](const char* key){return g.get(key,{512,512}).to(bf);};
    auto affine=[&](const char* key){return ptr(g.get(key,{512}));};
    auto xin=at::empty_like(z);
    auto ab=at::empty({1024,p,p},z.options());
    ab.narrow(1,n,p-n).zero_();
    ab.narrow(2,n,p-n).zero_();
    issue(shape.call(0,{ptr(z),affine("layer_norm_in.weight"),affine("layer_norm_in.bias"),ptr(xin)}));
    {
        // [A.P, A.G] interleaved by channel, followed by [B.P, B.G].
        auto pg=at::stack({matrix("linear_a_p.weight"),matrix("linear_a_g.weight"),
                           matrix("linear_b_p.weight"),matrix("linear_b_g.weight")},1);
        auto weight=pg.view({512,2,2,512}).transpose(0,1).contiguous().view({2048,512});
        issue(shape.call(1,{ptr(xin),ptr(weight),ptr(z),ptr(ab)}));
    }
    auto slab=ab.view({-1});
    auto xo=slab.narrow(0,0,512*n*n).view_as(z);
    auto update=slab.narrow(0,512*area,512*n*n).view_as(z);
    {
        auto a=ab.narrow(0,0,512),b=ab.narrow(0,512,512);
        auto x=at::empty({512,p,p},z.options());
        if(incoming)at::matmul_out(x,a.transpose(1,2),b);
        else at::matmul_out(x,a,b.transpose(1,2));
        // Only this point retires both padded inputs, after the contraction.
        issue(shape.call(2,{ptr(x),affine("layer_norm_out.weight"),affine("layer_norm_out.bias"),ptr(xo)}));
    }
    auto wo=matrix("linear_z.weight"),wg=matrix("linear_g.weight");
    issue(shape.call(3,{ptr(xo),ptr(xin),ptr(z),ptr(wo),ptr(wg),ptr(update)}));
    return z+update;
}
} // detail

template<class Launch>
T both(const Group& pair,const T& z,Launch&& issue){
    static_assert(std::is_same_v<std::invoke_result_t<Launch&,const Invocation&>,void>);
    need(z.defined() && z.dim()==3 && z.size(0)>128 && (z.size(0)<=512 || ode_request::bridge_pair(z.size(0))) &&
         z.device()==at::Device(at::kCUDA,0) && !at::GradMode::is_enabled() &&
         !c10::InferenceMode::is_enabled() && at::autocast::is_autocast_enabled(at::kCUDA)
         && at::autocast::get_autocast_dtype(at::kCUDA)==bf,"auxiliary TM caller");
    auto mid=detail::step(pair.sub("tri_mul_out"),z,false,issue);
    return detail::step(pair.sub("tri_mul_in"),mid,true,issue);
}
} // a105
