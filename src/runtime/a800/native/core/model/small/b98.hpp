#include "geometry.hpp"
#include "recycle.hpp"
#pragma once
// Own B81 + OpenDDE 35fe. Inference monomer after residue logits, no label.
// Caller owns CUDA device/stream and runs shape complementarity separately.
#include <b81_confidence.hpp>
#include <c10/core/impl/LocalDispatchKeySet.h>
namespace b98 {
using b81::T;
using b81::Weights;
using b81::Result;
using b81::I;
using b66::need;
using at::indexing::Slice;
namespace detail {
using b81::detail::one_chain;
using at::indexing::Slice;
using b81::detail::zero;
inline void validate(const Weights& f,const Weights& p,I cycles) {
    need(!at::GradMode::is_enabled() && !c10::InferenceMode::is_enabled(),"B98 no-grad only");
    const auto dev=p.at("plddt").device();
    need(dev.is_cpu() || (dev.is_cuda() && dev.index()==0),"B98 device");
    auto tensor=[&](const T& x,at::IntArrayRef dims,at::ScalarType dt){
        need(x.device()==dev && x.layout()==at::kStrided && x.sizes()==dims &&
             x.scalar_type()==dt && !x.requires_grad() && !x.is_inference() &&
             x.is_contiguous() && !x.is_neg() && !x.is_conj(),"B98 tensor");
    };
    need(p.size()==6 && cycles==recycle36::rounds(),"unexpected output depth");
    need(!f.contains("structural_pair_attn_bias") && !f.contains("residue_level_asym_id"),
         "B98 residue fields only");
    const auto& asym=f.at("asym_id");
    const auto& tok=f.at("atom_to_token_idx");
    const I n=asym.numel(),a=tok.numel();
    need(n==ode_request::active().n && a==ode_request::active().atoms,"B98 residue/atom count");
    tensor(asym,{n},at::kLong);
    tensor(tok,{a},at::kLong);
    tensor(f.at("has_frame"),{n},at::kLong);
    for(auto key:{"is_ligand","is_protein","is_rna","is_dna"})tensor(f.at(key),{a},at::kLong);
    need(asym.eq(0).all().item<bool>() && f.at("is_protein").eq(1).all().item<bool>() &&
         !f.at("is_ligand").any().item<bool>() && !f.at("is_dna").any().item<bool>() &&
         !f.at("is_rna").any().item<bool>(),"B98 requires a single protein chain without ligand");
    need(tok.min().item<I>()>=0 && tok.max().item<I>()<n,"B98 atom map");
    const auto& frame=f.at("has_frame");
    need(frame.min().item<I>()>=0 && frame.max().item<I>()<=1,"B98 binary frame mask");
    tensor(p.at("coordinate"),{5,a,3},at::kFloat);
    tensor(p.at("contact_probs"),{n,n},at::kFloat);
    tensor(p.at("plddt"),{5,a,50},at::kFloat);
    tensor(p.at("pae"),{5,n,n,64},at::kFloat);
    tensor(p.at("pde"),{5,n,n,64},at::kFloat);
    tensor(p.at("resolved"),{5,a,2},at::kFloat); // required by the protocol, not a score input
}

template<size_t N>
inline Weights host(Weights row,const char* const (&keys)[N]) {
    need(row.size()==N,"B98 schema");
    // Synchronous, insertion order of the original per-sample dict, not map order.
    for(auto k:keys) {
        auto& v=row.at(k);
        v=v.detach().to(at::kCPU).contiguous();
    }
    return row;
}
}
inline Result run(const Weights& f,const Weights& pred,I cycles) {
    detail::validate(f,pred,cycles);
    const auto dev=pred.at("plddt").device();
    c10::impl::ExcludeDispatchKeyGuard no_amp(dev.is_cuda()?c10::DispatchKey::AutocastCUDA:c10::DispatchKey::AutocastCPU);
    const auto& asym=f.at("asym_id");
    const auto& frame=f.at("has_frame");
    const auto& tok=f.at("atom_to_token_idx");
    const auto& cp=pred.at("contact_probs");
    const auto options=cp.options();
    const auto polymer=1-f.at("is_ligand");
    const auto valid=frame.to(at::kBool);
    const auto is_other=asym.unsqueeze(0).ne(asym.unsqueeze(1));
    const auto atom_mask=asym.eq(0).index({tok});
    const auto mask=asym.eq(0);
    const auto cpu=at::TensorOptions().device(at::kCPU).dtype(at::kFloat);
    const double d0=1.24*std::pow(double(std::max<I>(19,frame.numel())-15),1./3.)-1.8;
    auto tm_weights=[&](){
        auto bins=b81::detail::centers(32.,64,cpu);
        return at::reciprocal(1.+at::pow(bins/d0,2)).to(dev);
    };
    const bool has_frame=valid.any().item<bool>();
    Result out;
    for(I i=0;i<5;++i) {
        auto input=[&](const char* key){return pred.at(key).narrow(0,i,1);};
        auto prob=[&](const char* key){return at::softmax(input(key),-1);};
        // CPU linspace and arithmetic are intentional. H2D comes after softmax.
        auto score=[&](const T& prob,I width,double hi){
            return at::matmul(prob,b81::detail::centers(hi,width,cpu).to(dev));
        };
        const auto ld=score(prob("plddt"),50,1.);
        const auto de=score(prob("pde"),64,32.);
        const auto contact=cp.clone();
        const auto pae_prob=prob("pae");
        const auto ae=score(pae_prob,64,32.);
        const auto raw=(de*cp).sum({-1,-2});
        const auto total=cp.sum({-1,-2});
        auto ptm=detail::zero({1},options),iptm=detail::zero({1},options);
        auto chain_ptm=detail::zero({1},options);
        auto best=[](const T& rows,const T& frame_mask){
            return std::get<0>(rows.index({Slice(),frame_mask}).max(-1));
        };
        if(has_frame) {
            ptm=best((pae_prob*tm_weights()).sum(-1).mean(-1),valid);
            auto value=(pae_prob*tm_weights()).sum(-1);
            iptm=best((value*is_other).sum(-1)/(1.e-8+is_other.sum(-1)),valid);
        }
        const auto mc=cp.index({mask,Slice()}).index({Slice(),mask});
        const auto md=de.index({Slice(),mask,Slice()}).index({Slice(),Slice(),mask});
        const auto chain_gpde=(md*mc).sum({-1,-2})/(mc.sum({-1,-2})+1.e-8);
        if(has_frame) {
            auto local=pae_prob.index({Slice(),mask,Slice(),Slice()}).index({Slice(),Slice(),mask,Slice()});
            chain_ptm=best((local*tm_weights()).sum(-1).mean(-1),valid.index({mask}));
        }
        // Clash checks i<j only. No chain pairs in this domain, so diagonal
        // pair tables and the interface-only flag remain at their initial values.
        const auto clash=detail::zero({1},options.dtype(at::kBool));
        const auto disorder=at::zeros_like(ptm);
        const auto rank=.8*iptm+.2*ptm+.5*disorder-100*clash;
        auto diagonal=[&](){return detail::zero({1,1,1},options)[0];};
        const auto chain_ld=ld.index({detail::Slice(),atom_mask}).to(at::kDouble).mean(-1).to(at::kFloat);
        Weights summary{
            {"plddt",(ld.mean(-1)*100)[0]}, {"gpde",(raw/total)[0]},
            {"ptm",ptm[0]}, {"iptm",iptm[0]},
            {"chain_gpde",detail::one_chain(chain_gpde)}, {"chain_pair_gpde",diagonal()},
            {"chain_ptm",detail::one_chain(chain_ptm)}, {"chain_iptm",detail::zero({1,1},options)[0]},
            {"chain_pair_iptm",diagonal()}, {"chain_pair_iptm_global",diagonal()},
            {"chain_plddt",detail::one_chain(chain_ld)}, {"chain_pair_plddt",diagonal()},
            {"has_clash",clash[0]}, {"disorder",disorder[0]}, {"ranking_score",rank[0]},
            {"num_recycles",at::scalar_tensor(cycles,options.dtype(at::kLong))}
        };
        Weights full{
            {"atom_plddt",ld[0]}, {"token_pair_pde",de[0]}, {"token_pair_pae",ae[0]},
            {"atom_coordinate",input("coordinate").clone()[0]}, {"contact_probs",contact},
            {"token_has_frame",frame.clone()}, {"token_asym_id",asym.clone()},
            {"atom_to_token_idx",tok.clone()}, {"atom_is_polymer",polymer.clone()}
        };
        out.summary_confidence.push_back(detail::host(std::move(summary),b81::summary_keys));
        out.full_data.push_back(detail::host(std::move(full),b81::full_keys));
    }
    return out;
}


inline T coordinates(const Result& r) {
    need(r.full_data.size()==5,"B98 samples");
    std::vector<T> xyz;
    for(const auto& row:r.full_data){
        const auto& x=row.at("atom_coordinate");
        b75::tensor(x,{ode_request::active().atoms,3},at::kFloat);
        xyz.push_back(x);
    }
    return at::stack(xyz);
}
} // b98
