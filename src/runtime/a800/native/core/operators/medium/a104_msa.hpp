#pragma once
#include <geometry.hpp>
// MSA preprocessing inside a block, through the outer-product residual.
// The caller owns the stream, validating all device images and keeping the bank alive.
#include "a104_rows.hpp"
#include "b88_aux.hpp"

namespace a104 {
using b66::T;
using b66::Weights;
using b88::detail::Group;
using b88::detail::ptr;
using b88::detail::dense;
using b88::detail::bf;
using I=int64_t;
namespace detail {
template<bool cpu,class Launch,class Observe>
std::pair<T,T> run(Group root,const T& input,const T& z,Launch&& issue,Observe&& observe){
    require(input.dim()==3 && z.dim()==3,"msa dimensions");
    const I n=z.size(0),depth=input.size(0);
    require(n>=2 && (n<=512 || ode_request::bridge_pair(n)) && depth>=1 && depth<=1280,"unsplit OPM domain");
    auto dev=z.device();
    require(!c10::InferenceMode::is_enabled() && !at::GradMode::is_enabled() &&
        dev==(cpu?at::Device(at::kCPU):at::Device(at::kCUDA,0)) &&
        at::autocast::is_autocast_enabled(dev.type()) &&
        at::autocast::get_autocast_dtype(dev.type())==bf,"msa execution");
    dense(input,{depth,n,128},dev,bf);
    dense(z,{n,n,512},dev,bf);
    require(!input.is_alias_of(z) && root.dev==dev,"msa ownership");
    const auto schedule=plan(n,depth);
    unsigned cursor=0;
    auto normalize=[&](const Group& g,const char* name,const T& x,Step step){
        const auto& row=schedule.at(cursor++);
        require(row.step==step && x.is_contiguous() && x.scalar_type()==bf &&
            x.numel()==I(row.rows)*row.c && x.storage_offset()==I(row.first)*row.c &&
            x.size(-2)==row.n2 && x.size(-1)==row.c && x.dim()==(row.flat()?2:3),"msa row order");
        auto norm=g.sub(name);
        if(row.image()){
            auto w=norm.get("weight",{row.c}).to(bf), b=norm.get("bias",{row.c}).to(bf);
            auto y=at::empty_like(x);
            auto op=row.invoke(ptr(x),ptr(w),ptr(b),ptr(y));
            if constexpr(!cpu){
                issue(op);
                return y;
            }else issue(op); // record the ABI, then use ordinary CPU normalization
        }
        return g.ln(x,name);
    };
    T m;
    {
        auto a=root.sub("msa_stack.msa_pair_weighted_averaging");
        auto u=normalize(a,"layernorm_m",input,Step::Alignment);
        auto v=a.linear(u,"linear_no_bias_mv",64).view({depth,n,8,8});
        auto gate=at::sigmoid(a.linear(u,"linear_no_bias_mg",64)).view_as(v);
        auto scores=a.linear(normalize(a,"layernorm_z",z,Step::Pair),"linear_no_bias_z",8);
        auto prob=cpu?at::softmax(scores,-2):at::softmax(scores.to(at::kFloat),-2).to(bf);
        auto values=at::einsum("...ijh,...mjhc->...mihc",{prob,v});
        auto update=a.linear((gate*values).reshape({depth,n,64}),"linear_no_bias_out",128);
        observe(update);
        m=input+update;
    }
    {
        auto t=root.sub("msa_stack.transition_m");
        auto flat=m.view({depth*n,128});
        auto dst=at::empty_like(flat);
        while(schedule.at(cursor).step==Step::Transition){
            const auto& row=schedule.at(cursor);
            auto y=normalize(t,"layernorm1",flat.narrow(0,row.first,row.rows),Step::Transition);
            auto a=t.linear(y,"linear_no_bias_a",512);
            at::silu_(a);
            auto b=t.linear(y,"linear_no_bias_b",512);
            y.reset();
            b.mul_(a);
            a.reset();
            dst.narrow(0,row.first,row.rows).copy_(t.linear(b,"linear_no_bias",128));
        }
        observe(dst.view_as(m));
        m=at::cat({m+dst.view_as(m)},0);
        observe(m);
    }
    auto g=root.sub("outer_product_mean_msa");
    auto mask=at::ones({depth,n,1},m.options());
    auto y=normalize(g,"layer_norm",m,Step::Outer);
    require(cursor==schedule.size(),"incomplete msa rows");
    auto a=(g.linear(y,"linear_1",32)*mask).transpose(0,1);
    auto b=(g.linear(y,"linear_2",32)*mask).transpose(0,1);
    y.reset();
    auto outer=at::einsum("...bac,...dae->...bdce",{a,b}).reshape({n,n,1024});
    auto out=g.linear(outer,"linear_out",512,true);
    outer.reset();
    auto delta=out/(at::einsum("...abc,...adc->...bdc",{mask,mask})+1e-3);
    observe(delta);
    return {m,z+delta};
}
}
template<class Launch>
std::pair<T,T> msa(Group root,const T& m,const T& z,Launch&& issue){
    static_assert(std::is_same_v<std::invoke_result_t<Launch&,const Invocation&>,void>);
    return detail::run<false>(root,m,z,issue,[](const T&){});
}
}
