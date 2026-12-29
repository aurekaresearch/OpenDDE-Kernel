#include "geometry.hpp"
#pragma once
// CAP24 replay, residual outside _k_out9. Never recycle caller storage.
#include "b88_aux.hpp"
#include "b114_plan.hpp"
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

namespace detail {
template<class Launch>
T step(const Group& g,const T& z,bool incoming,Launch& issue){
    constexpr unsigned c=512;
    b114::Geo shape(z.size(0));
    const I n=shape.n,p=shape.p;
    dense(z,{n,n,512},g.dev,bf);
    b88::detail::Exclude guard(z);
    auto matrix=[&](const char* key){return g.get(key,{512,512}).to(bf);};
    auto affine=[&](const char* key){return ptr(g.get(key,{512}));};
    auto ab=at::empty({1024,p,p},z.options());
    if(p!=n){
        ab.narrow(1,n,p-n).zero_();
        ab.narrow(2,n,p-n).zero_();
    }
    auto xin=at::empty({p*p,512},z.options());
    issue(shape.tm(0,{ptr(z),affine("layer_norm_in.weight"),affine("layer_norm_in.bias"),ptr(xin)}));
    {
        // [A.P, A.G] interleaved by channel, followed by [B.P, B.G].
        auto pg=at::stack({matrix("linear_a_p.weight"),matrix("linear_a_g.weight"),
                           matrix("linear_b_p.weight"),matrix("linear_b_g.weight")},1);
        auto parts=pg.view({512,2,2,512}).transpose(0,1);
        auto weight=parts.contiguous().view({2048,512});
        issue(shape.tm(1,{ptr(xin),ptr(weight),ptr(z),ptr(ab)}));
    }
    // P1 replay: contract into the now dead, padded input norm allocation.
    // Release both projected planes, then launch the identical input norm again.
    {
        auto a=ab.narrow(0,0,c),b=ab.narrow(0,c,c);
        auto x=xin.view({512,p,p});
        auto active=x.narrow(0,0,c);
        if(incoming)at::matmul_out(active,a.transpose(1,2),b);
        else at::matmul_out(active,a,b.transpose(1,2));
    }
    ab.reset();
    auto x=std::move(xin);
    auto replay=at::empty({p*p,512},z.options());
    issue(shape.tm(0,{ptr(z),affine("layer_norm_in.weight"),affine("layer_norm_in.bias"),ptr(replay)}));
    auto xo=at::empty_like(replay);
    issue(shape.tm(2,{ptr(x),affine("layer_norm_out.weight"),affine("layer_norm_out.bias"),ptr(xo)}));
    x.reset();
    auto update=at::empty_like(z);
    auto wo=matrix("linear_z.weight"),wg=matrix("linear_g.weight");
    issue(shape.tm(3,{ptr(xo),ptr(replay),ptr(z),ptr(wo),ptr(wg),ptr(update)}));
    return z+update;
}
} // detail

template<class Launch>
T both(const Group& pair,T z,Launch&& issue,unsigned block){
    static_assert(std::is_same_v<std::invoke_result_t<Launch&,const Invocation&>,void>);
    need(z.defined() && z.dim()==3 && z.size(0)>0 && ode_request::residue_capacity(z.size(0)) &&
         z.device()==at::Device(at::kCUDA,0) && !at::GradMode::is_enabled() &&
         !c10::InferenceMode::is_enabled() && at::autocast::is_autocast_enabled(at::kCUDA)
         && at::autocast::get_autocast_dtype(at::kCUDA)==bf,"auxiliary TM caller");
    need(block<4,"MSA TM block");
    auto mid=detail::step(pair.sub("tri_mul_out"),z,false,issue);
    z.reset();
    return detail::step(pair.sub("tri_mul_in"),mid,true,issue);
}
} // a105
