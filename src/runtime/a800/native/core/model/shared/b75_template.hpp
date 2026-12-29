#pragma once
// OpenDDE 2.0 TemplateEmbedder boundary. Pair stack, policy and input ownership
// remain caller responsibilities. No model/checkpoint/geometry cache.
#include <b66_single.hpp>

namespace b75 {
using b66::T;
using b66::Weights;
using b66::D;
using b66::need;

inline void policy() {
    need(!at::GradMode::is_enabled() && !c10::InferenceMode::is_enabled()
         && !at::autocast::is_autocast_enabled(at::kCPU), "template CPU eager no-grad");
}
inline void tensor(const T& x, const D& dims, at::ScalarType type) {
    need(x.defined() && x.device().is_cpu() && x.layout()==at::kStrided
         && x.scalar_type()==type && x.sizes().vec()==dims
         && !x.requires_grad() && !x.is_inference() && !x.is_neg() && !x.is_conj(),
         "template tensor contract");
}

// Enabled two-block family only. pair(v) -> T: s=None, z=v, pair_mask=ones.
// No shortcut for missing features, repeated/empty-looking or invisible templates.
template<class Fn>
T run(const Weights& w, const Weights& feat, const T& z, Fn&& pair) {
    policy();
    need(z.defined() && z.dim()==3 && z.size(0)>0,"template z");
    const int64_t n=z.size(0);
    tensor(z,{n,n,512},at::kFloat);
    const auto& aa=feat.at("template_aatype");
    need(aa.defined() && aa.dim()==2 && aa.size(0)>0,"template count");
    const int64_t t=aa.size(0);
    tensor(aa,{t,n},at::kLong);
    const auto& dist=feat.at("template_distogram");
    const auto& beta=feat.at("template_pseudo_beta_mask");
    const auto& unit=feat.at("template_unit_vector");
    const auto& back=feat.at("template_backbone_frame_mask");
    tensor(dist,{t,n,n,39},at::kFloat);
    tensor(beta,{t,n,n},at::kFloat);
    tensor(unit,{t,n,n,3},at::kFloat);
    tensor(back,{t,n,n},at::kFloat);
    const bool has_vis=feat.contains("template_visibility_id");
    const auto& ids=feat.at(has_vis?"template_visibility_id":"asym_id");
    tensor(ids,has_vis?D{t,n}:D{n},at::kLong);
    const T* tok=has_vis && feat.contains("template_token_mask")
                 ? &feat.at("template_token_mask") : nullptr;
    if(tok) tensor(*tok,{t,n},at::kBool);
    need(aa.min().item<int64_t>()>=0 && aa.max().item<int64_t>()<32,"template alphabet");
    auto weight=[&](const char* suffix,D dims)->const T&{
        const auto& x=w.at(std::string("template_embedder.")+suffix);
        tensor(x,dims,at::kFloat);
        return x;
    };
    const auto& zw=weight("layernorm_z.weight",{512});
    const auto& zb=weight("layernorm_z.bias",{512});
    const auto& wz=weight("linear_no_bias_z.weight",{64,512});
    const auto& wa=weight("linear_no_bias_a.weight",{64,108});
    const auto& vw=weight("layernorm_v.weight",{64});
    const auto& vb=weight("layernorm_v.bias",{64});
    const auto& wu=weight("linear_no_bias_u.weight",{512,64});
    const auto mask=at::ones({n,n},z.options());
    const auto zn=at::layer_norm(z,{512},zw,zb,1e-5);
    T sum;
    for(int64_t i=0;i<t;++i) {
        const auto id=has_vis?ids[i]:ids;
        auto geometry=id.unsqueeze(1).eq(id.unsqueeze(0));
        if(tok) {
            const auto keep=(*tok)[i];
            geometry=geometry & keep.unsqueeze(1) & keep.unsqueeze(0);
        }
        const auto geo=geometry.to(at::kFloat);
        const auto oh=at::one_hot(aa[i],32);
        // expand(-3) puts the column residue first, expand(-2) the row.
        const auto features=at::cat({
            dist[i]*geo.unsqueeze(-1)*mask.unsqueeze(-1),
            (beta[i]*geo*mask).unsqueeze(-1),
            oh.unsqueeze(0).expand({n,n,32}),
            oh.unsqueeze(1).expand({n,n,32}),
            unit[i]*geo.unsqueeze(-1)*mask.unsqueeze(-1),
            (back[i]*geo*mask).unsqueeze(-1)
        },-1);
        auto v=at::linear(zn,wz);
        v=v+at::linear(features,wa);
        const T h=pair(v);
        policy();
        tensor(h,{n,n,64},at::kFloat);
        const auto y=at::layer_norm(h,{64},vw,vb,1e-5);
        sum=i==0 ? at::add(y,0) : sum+y;
    }
    return at::linear(at::relu(at::div(sum,1e-7+static_cast<double>(t))),wu);
}
} // namespace b75
