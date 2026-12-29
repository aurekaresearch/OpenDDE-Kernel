#include "geometry.hpp"
#pragma once
// B100. Own C++/ATen adapter for the stock35fe residue output space.
// The caller owns the already-admitted context and current stream; no host
// copies of score planes and no expansion of tokens inside this helper.
#include <b66_single.hpp>
#include <c10/core/impl/LocalDispatchKeySet.h>
#include <limits>
namespace b100 {
using b66::T;
using b66::Weights;
using b66::need;
using I=int64_t;
inline constexpr const char* keys[]={
    "shape_comp_uses_structural_tokens","shape_comp_token_pred",
    "shape_comp_global_pred","shape_comp_token_mask","shape_comp_pair_mean_pred",
    "shape_comp_pair_topk_mean_pred","shape_comp_valid_pair_frac_pred"
};
// Fixed configuration decoded from build_inference_config(opendde_v2).
struct Config {
    double alpha=.03, pair=.4, token=1., global=.4;
    double sigma=1.5, cutoff=16., gap=6., scale=3., clash=2., clash_scale=.5;
    double temperature=16., min_strength=1.e-4, eps=1.e-6;
    I chunk=128;
    bool checkpoint=true, debug=false;
    bool enabled() const {
        return alpha*pair>0 || alpha*token>0 || alpha*global>0 || debug;
    }
    bool operator==(const Config&) const=default;
};
namespace detail {
constexpr I batch=5,top=32;
inline T norm(const T& x) { return at::linalg_vector_norm(x,2,{-1}); }
inline T representatives(const T& mask,const T& tok){
    const I n=ode_request::active().n;
    auto ids=at::nonzero(mask).squeeze(-1);
    need(ids.numel()==n,"B100 representative count");
    auto [unique,order]=at::sort(tok.index_select(0,ids));
    need(at::equal(unique,at::arange(n,tok.options())),"B100 representative coverage");
    return ids.index_select(0,order);
}
inline T protein_mask(const Weights& f,const T& tok){
    const I n=ode_request::active().n;
    auto scatter=[&](const T& values){
        auto bins=at::zeros({n},values.options());
        bins.scatter_add_(0,tok,values);
        return bins;
    };
    auto count=scatter(at::ones_like(tok,tok.options().dtype(at::kFloat)));
    auto present=[&](const char* k){return scatter(f.at(k).to(at::kFloat)).gt(.5);};
    auto p=present("is_protein"),l=present("is_ligand"),d=present("is_dna"),r=present("is_rna");
    return p & (~l) & (~d) & (~r) & count.gt(1);
}
inline T pool(const T& score,const T& keep,const T& dist,const Config& cfg) {
    auto logits=-(dist*dist)/cfg.temperature;
    auto masked=at::where(keep,logits,at::full_like(logits,std::numeric_limits<float>::lowest()));
    auto mx=masked.amax({-1},true);
    mx=at::where(keep.any(-1,true),mx,at::zeros_like(mx));
    auto ex=at::where(keep,at::exp(masked-mx),at::zeros_like(logits));
    auto den=ex.sum(-1,true).clamp_min(cfg.eps);
    auto w=at::where(keep,ex/den,at::zeros_like(logits));
    auto value=(w*score).sum(-1);
    return at::where(keep.any(-1),value,at::zeros_like(value));
}
inline void merge(T& best,const T& scores,const T& mask) {
    auto s=scores.reshape({batch,-1}),m=mask.reshape({batch,-1});
    for(I i=0;i<batch;++i){
        auto v=s[i].index({m[i]});
        if(!v.numel())continue;
        auto candidate=std::get<0>(v.topk(std::min<I>(top,v.numel())));
        best[i].copy_(std::get<0>(at::cat({best[i],candidate},0).topk(top)));
    }
}
// Observe is for CPU tests only. Preserve the original 128-row chunk order.
// expanded token-space and debug-pair-map configurations are not admitted.
template<class Observe>
Weights compute(const Weights& f,const T& xyz,const Config& cfg,Observe&& observe) {
    const I n=ode_request::active().n,a=ode_request::active().atoms;
    need(cfg.enabled() && cfg==Config{},"B100 stock recipe required");
    need(!at::GradMode::is_enabled() && !c10::InferenceMode::is_enabled(),"B100 no-grad eager only");
    const auto dev=xyz.device();
    need(dev.is_cpu() || dev==at::Device(at::kCUDA,0),"B100 device");
    c10::impl::ExcludeDispatchKeyGuard no_amp(dev.is_cuda()?c10::DispatchKey::AutocastCUDA:c10::DispatchKey::AutocastCPU);
    auto check=[&](const T& t,at::IntArrayRef shape,at::ScalarType dt){
        need(t.device()==dev && t.layout()==at::kStrided && t.is_contiguous() &&
            !t.requires_grad() && !t.is_inference() && t.scalar_type()==dt &&
            !t.is_neg() && !t.is_conj() && t.sizes()==shape,"B100 layout/dtype");
    };
    check(xyz,{batch,a,3},at::kFloat);
    for(auto k:{"atom_to_token_idx","distogram_rep_atom_mask","ref_mask",
                "is_protein","is_ligand","is_dna","is_rna"})check(f.at(k),{a},at::kLong);
    for(auto k:{"token_index","asym_id"})check(f.at(k),{n},at::kLong);
    need(!f.contains("residue_level_token_index") && !f.contains("residue_level_asym_id") &&
         !f.contains("structural_pair_attn_bias") && !f.contains("is_protein_token"),
         "B100 original B63 residue fields only");
    check(f.at("subtoken_role_id"),{ode_request::active().m},at::kLong);
    const auto& tok=f.at("atom_to_token_idx");
    const auto& asym=f.at("asym_id");
    auto marker=at::scalar_tensor(0,tok.options()).reshape({1});
    auto available=f.at("ref_mask").to(at::kBool);
    need(tok.max().item<I>()==n-1 && tok.min().item<I>()>=0,"B100 token range");
    auto mask=f.at("distogram_rep_atom_mask").to(at::kBool);
    // Reject corrupt residue representatives instead of switching token space.
    auto hits=at::nonzero(mask).squeeze(-1);
    need(hits.numel()==n && at::equal(std::get<0>(at::sort(tok.index_select(0,hits))),
                                     at::arange(n,tok.options())),"B100 residue mask");
    auto protein=protein_mask(f,tok);
    auto rep=representatives(mask,tok);
    auto center=xyz.index_select(-2,rep);
    auto valid_center=available.index_select(0,rep);
    auto same=asym.unsqueeze(1).eq(asym.index_select(0,tok).unsqueeze(0)) & available.unsqueeze(0);
    std::vector<T> grads;
    for(I first=0;first<n;first+=cfg.chunk){
        I count=std::min(n-first,cfg.chunk);
        auto delta=center.narrow(-2,first,count).unsqueeze(-2)-xyz.unsqueeze(-3);
        auto d2=(delta*delta).sum(-1);
        auto gauss=at::exp(-d2/(2.*cfg.sigma*cfg.sigma))*same.narrow(0,first,count).reshape({1,count,a}).to(at::kFloat);
        grads.push_back((gauss.unsqueeze(-1)*delta).sum(-2)/(cfg.sigma*cfg.sigma));
    }
    auto grad=at::cat(grads,-2);
    auto strength=detail::norm(grad);
    auto normal=grad/strength.clamp_min(cfg.eps).unsqueeze(-1);
    auto valid=(valid_center & protein).reshape({1,n}) & strength.gt(cfg.min_strength);
    observe("center",center);observe("normal_strength",strength);observe("normal",normal);

    auto count=xyz.new_zeros({batch}),sum=xyz.new_zeros({batch});
    auto best=xyz.new_full({batch,top},-std::numeric_limits<float>::infinity());
    auto cross=asym.unsqueeze(1).ne(asym.unsqueeze(0));
    std::vector<T> tokens,masks;
    for(I first=0;first<n;first+=cfg.chunk){
    I rows=std::min(n-first,cfg.chunk);
    auto rel=center.unsqueeze(-3)-center.narrow(-2,first,rows).unsqueeze(-2);
    auto dist=detail::norm(rel);
    auto dir=rel/dist.clamp_min(cfg.eps).unsqueeze(-1);
    auto ni=normal.narrow(-2,first,rows).unsqueeze(-2),nj=normal.unsqueeze(-3);
    auto facing=at::relu((ni*dir).sum(-1))*at::relu((nj*(-dir)).sum(-1));
    auto opposite=.5*(1.-(ni*nj).sum(-1));
    auto gap=at::exp(-at::pow((dist-cfg.gap)/cfg.scale,2));
    auto repel=1.-at::sigmoid((cfg.clash-dist)/cfg.clash_scale);
    auto raw=facing*opposite*gap*repel;
    auto keep=valid.narrow(-1,first,rows).unsqueeze(-1)&valid.unsqueeze(-2)&cross.narrow(0,first,rows).reshape({1,rows,n})&dist.le(cfg.cutoff);
    auto score=at::where(keep,raw,at::zeros_like(raw));
    observe("raw",raw);observe("mask",keep);observe("score",score);
    auto token=pool(score,keep,dist,cfg);
    auto any=keep.any(-1);
    auto mf=keep.to(at::kFloat);
    sum=sum+(score*mf).sum({-2,-1});
    count=count+mf.sum({-2,-1});
    merge(best,score,keep);
    tokens.push_back(token);
    masks.push_back(any);
    }
    auto token=at::cat(tokens,-1);
    auto any=at::cat(masks,-1);
    auto denom=any.to(at::kFloat).sum(-1).clamp_min(1.);
    auto global=token.sum(-1)/denom;
    global=at::where(any.any(-1),global,at::zeros_like(global));
    auto mean=sum/count.clamp_min(1.);
    mean=at::where(count.gt(0),mean,at::zeros_like(mean));
    auto frac=count/double(n*n);
    auto finite=at::isfinite(best);
    auto high=at::where(finite.any(-1),
        at::where(finite,best,at::zeros_like(best)).sum(-1)/finite.to(at::kFloat).sum(-1).clamp_min(1.),
        at::zeros({batch},xyz.options())).reshape({batch});
    return {{keys[0],marker},{keys[1],token},{keys[2],global},{keys[3],any},
        {keys[4],mean.detach()},{keys[5],high.detach()},{keys[6],frac.detach()}};
}
} // detail
inline Weights run(const Weights& f,const T& coords){
    return detail::compute(f,coords,Config{},[](const char*,const T&){});
}
} // b100
