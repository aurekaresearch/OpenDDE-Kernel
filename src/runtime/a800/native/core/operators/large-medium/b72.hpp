#pragma once
#include "b66_single.hpp"
#include <c10/core/impl/LocalDispatchKeySet.h>
#include <array>

// Frozen main-stack suffix only. Caller qualifies the actual per-layer source,
// P1, owning device/stream, no graph/hooks, and a completed row LN of THIS
// post-PT z with THIS layer's two affine weights. Caller keeps storage alive.
namespace b72 {
namespace detail {
using T = at::Tensor;
using b66::need;

inline void validate(const b66::Plan& p,const b66::Weights& w,
                     const T& s,const T& z,const T& norm_z) {
    need(p==b66::plan(p.layer,p.n) && p.device_z_row_kernel,"B72 row-LN plan");
    need(!at::GradMode::is_enabled() && !c10::InferenceMode::is_enabled()
         && w.size()==16,"B72 frozen state");
    // Disjoint dense suballocations may share a storage object. Compare
    // actual byte intervals, not just StorageImpl or individual data_ptrs.
    std::array<std::pair<std::uintptr_t,std::uintptr_t>,19> spans{};
    std::size_t used=0;
    auto check=[&](const T& t,const b66::D& shape,at::ScalarType type){
        need(t.defined() && t.device()==s.device() && !t.requires_grad()
             && !t.is_inference() && t.scalar_type()==type && t.layout()==at::kStrided
             && t.sizes().equals(shape) && t.is_contiguous() && !t.is_neg()
             && !t.is_conj(),"B72 tensor contract");
        const auto lo=reinterpret_cast<std::uintptr_t>(t.const_data_ptr());
        const auto hi=lo+t.nbytes();
        need(lo && hi>lo && !(lo%16),"B72 alignment/range");
        for(std::size_t i=0;i<used;++i)
            need(hi<=spans[i].first || lo>=spans[i].second,"B72 overlap");
        spans[used++]={lo,hi};
    };
    check(s,p.s,at::kBFloat16);
    check(z,p.z,at::kBFloat16);
#ifdef STREAM_PAIR_BIAS
    check(norm_z,{p.n,p.n,16},at::kBFloat16);
    need(norm_z.storage_offset()==0 && !norm_z.is_view(),"B72 row-LN view");
    for(auto& r:p.roles)check(w.at(r.suffix),r.shape,at::kBFloat16);
}

inline T norm(const T& x,const T& gamma,const T& beta){
    // Match stock disabled_autocast(): only these LN calls exclude CUDA AMP.
    // In particular do not disable autocast around linear, SDPA or the FF.
    c10::impl::ExcludeDispatchKeyGuard no_amp(c10::DispatchKey::AutocastCUDA);
    const auto g=gamma.to(at::kBFloat16);
    const auto b=beta.to(at::kBFloat16);
    auto y=at::layer_norm(x,{512},g,b,1e-5);
    need(y.scalar_type()==at::kBFloat16,"B72 LN precision");
    return y;
}

inline b66::Result suffix(const b66::Plan& p,const b66::Weights& w,
                          const T& s,const T& z,const T& norm_z){
    validate(p,w,s,z,norm_z);
    auto ln=[&](const T& x,const std::string& key){
        return norm(x,w.at(key+".weight"),w.at(key+".bias"));
    };
    auto linear=[&](const T& x,const std::string& key){
        auto v=at::linear(x,w.at(key+".weight"));
        need(v.scalar_type()==at::kBFloat16,"B72 linear precision");
        return v;
    };
    const std::string a="attention_pair_bias.", g=a+"attention.linear_", f="single_transition.";
    auto apb=[&](){
        auto u=ln(s,a+"layernorm_a");
        auto bias=norm_z.permute({2,0,1});
#else
    check(norm_z,p.z,at::kBFloat16);
    need(norm_z.storage_offset()%8==0 && norm_z.strides()==z.strides(),"B72 row-LN view");
    for(auto& r:p.roles)check(w.at(r.suffix),r.shape,at::kBFloat16);
}

inline T norm(const T& x,const T& gamma,const T& beta){
    // Match stock disabled_autocast(): only these LN calls exclude CUDA AMP.
    // In particular do not disable autocast around linear, SDPA or the FF.
    c10::impl::ExcludeDispatchKeyGuard no_amp(c10::DispatchKey::AutocastCUDA);
    const auto g=gamma.to(at::kBFloat16);
    const auto b=beta.to(at::kBFloat16);
    auto y=at::layer_norm(x,{512},g,b,1e-5);
    need(y.scalar_type()==at::kBFloat16,"B72 LN precision");
    return y;
}

inline b66::Result suffix(const b66::Plan& p,const b66::Weights& w,
                          const T& s,const T& z,const T& norm_z){
    validate(p,w,s,z,norm_z);
    auto ln=[&](const T& x,const std::string& key){
        return norm(x,w.at(key+".weight"),w.at(key+".bias"));
    };
    auto linear=[&](const T& x,const std::string& key){
        auto v=at::linear(x,w.at(key+".weight"));
        need(v.scalar_type()==at::kBFloat16,"B72 linear precision");
        return v;
    };
    const std::string a="attention_pair_bias.", g=a+"attention.linear_", f="single_transition.";
    auto apb=[&](){
        auto u=ln(s,a+"layernorm_a");
        auto bias=linear(norm_z,a+"linear_nobias_z").permute({2,0,1});
#endif
        auto heads=[&](const T& t){return t.view({p.n,16,32}).transpose(0,1);};
        auto q=heads(at::linear(u,w.at(g+"q.weight"),w.at(g+"q.bias")));
        auto k=heads(linear(u,g+"k"));
        auto v=heads(linear(u,g+"v"));
        q=at::div(q,std::sqrt(32.0));
        for(auto& t:{q,k,v})need(t.scalar_type()==at::kBFloat16 &&
            t.sizes().equals(p.heads) && t.strides().equals(p.head_stride),"B72 QKV");
        need(bias.sizes().equals(p.bias) && bias.strides().equals(p.bias_stride),"B72 bias");
        auto value=[&](){
            auto qf=q.to(at::kFloat);
            auto kf=k.to(at::kFloat);
            auto vf=v.to(at::kFloat);
            auto bf=bias.to(at::kFloat);
            return at::scaled_dot_product_attention(qf,kf,vf,bf,0.0,false,1.0,false)
                .to(at::kBFloat16);
        }();
        auto gate=at::sigmoid(linear(u,g+"g")).view({p.n,16,32});
        return linear((value.transpose(0,1)*gate).reshape(p.s),g+"o");
    }();
    auto mid=s+apb;
    auto ff=at::empty(p.s,s.options());
    {
        auto y=ln(mid.reshape(p.s),f+"layernorm1");
        auto lhs=linear(y,f+"linear_no_bias_a");
        at::silu_(lhs);
        auto rhs=linear(y,f+"linear_no_bias_b");
        rhs.mul_(lhs);
        ff.narrow(0,0,p.n).copy_(linear(rhs,f+"linear_no_bias"));
    }
    ff=ff.reshape(p.s);
    auto out=mid+ff;
    need(mid.scalar_type()==at::kBFloat16 && out.scalar_type()==at::kBFloat16 &&
         out.sizes().equals(p.s) && out.is_contiguous() && !out.is_view() &&
         apb._version()==0 && mid._version()==0 && ff._version()==1 &&
         out._version()==0,"B72 handoff");
    return {apb,mid,ff,out,z};
}
} // detail

inline b66::Result run(const b66::Plan& p,const b66::Weights& w,
                       const at::Tensor& s,const at::Tensor& z,const at::Tensor& norm_z) {
    b66::need(s.defined() && s.is_cuda() && at::autocast::is_autocast_enabled(at::kCUDA)
              && at::autocast::get_autocast_dtype(at::kCUDA)==at::kBFloat16,"B72 CUDA BF16 AMP");
    return detail::suffix(p,w,s,z,norm_z);
}
} // namespace b72
