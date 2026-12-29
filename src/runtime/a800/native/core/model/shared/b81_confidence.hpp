#pragma once
// OpenDDE 2.0 CPU residue inference, standard single protein, return_full_data.
// Kept in generation order. Serialization (including rounding) is a separate stage.
#include <b75_template.hpp>
#include <cmath>

namespace b81 {
using b66::T;
using b66::Weights;
using b66::need;
using b75::tensor;
using I=int64_t;
struct Result { std::vector<Weights> summary_confidence,full_data; };

// break_down_to_per_sample_dict appends shared keys after per-sample keys.
inline constexpr const char* summary_keys[]={
    "plddt","gpde","ptm","iptm","chain_gpde","chain_pair_gpde",
    "chain_ptm","chain_iptm","chain_pair_iptm","chain_pair_iptm_global",
    "chain_plddt","chain_pair_plddt","has_clash","disorder","ranking_score","num_recycles"
};
inline constexpr const char* full_keys[]={
    "atom_plddt","token_pair_pde","token_pair_pae","atom_coordinate",
    "contact_probs","token_has_frame","token_asym_id","atom_to_token_idx","atom_is_polymer"
};

namespace detail {
using at::indexing::Slice;
// Keep fresh version counters: C++ at::zeros here performs a tracked fill.
// zeros_like starts at version 0, before the stock per-chain assignment.
inline T zero(at::IntArrayRef shape,const at::TensorOptions& options) {
    return at::zeros_like(at::empty(shape,options));
}
inline T centers(double hi,I count,const at::TensorOptions& options) {
    const double step=hi/count;
    return at::linspace(0.,hi-step,count,options)+step*.5;
}
inline T one_chain(const T& value) {
    auto out=detail::zero({1,1},value.options());
    out.select(1,0).copy_(value);
    return out[0];
}
inline void validate(const Weights& f,const Weights& p,I cycles) {
    b75::policy();
    need(p.size()==6 && cycles>0,"B81 six predictions and positive cycle count");
    need(!f.contains("structural_pair_attn_bias") && !f.contains("residue_level_asym_id"),
         "B81 residue fields only");
    const auto& asym=f.at("asym_id");
    const auto& tok=f.at("atom_to_token_idx");
    const I n=asym.numel(),a=tok.numel();
    need(n>=2 && a>=n,"B81 residue/atom count");
    tensor(asym,{n},at::kLong);
    tensor(tok,{a},at::kLong);
    tensor(f.at("has_frame"),{n},at::kLong);
    for(auto key:{"is_ligand","is_protein","is_rna","is_dna"})tensor(f.at(key),{a},at::kLong);
    need(asym.eq(0).all().item<bool>() && f.at("is_protein").eq(1).all().item<bool>() &&
         !f.at("is_ligand").any().item<bool>() && !f.at("is_dna").any().item<bool>() &&
         !f.at("is_rna").any().item<bool>(),"B81 requires a single protein chain without ligand");
    need(tok.min().item<I>()>=0 && tok.max().item<I>()<n,"B81 atom map");
    const auto& frame=f.at("has_frame");
    need(frame.min().item<I>()>=0 && frame.max().item<I>()<=1,"B81 binary frame mask");
    tensor(p.at("coordinate"),{5,a,3},at::kFloat);
    tensor(p.at("contact_probs"),{n,n},at::kFloat);
    tensor(p.at("plddt"),{5,a,50},at::kFloat);
    tensor(p.at("pae"),{5,n,n,64},at::kFloat);
    tensor(p.at("pde"),{5,n,n,64},at::kFloat);
    tensor(p.at("resolved"),{5,a,2},at::kFloat); // required by the protocol, not a score input
}
} // namespace detail

inline Result run(const Weights& f,const Weights& pred,I cycles) {
    detail::validate(f,pred,cycles);
    const auto& asym=f.at("asym_id");
    const auto& frame=f.at("has_frame");
    const auto& tok=f.at("atom_to_token_idx");
    const auto& cp=pred.at("contact_probs");
    const auto options=cp.options();
    const auto polymer=1-f.at("is_ligand");
    const auto valid=frame.to(at::kBool);
    const auto is_other=asym.unsqueeze(0).ne(asym.unsqueeze(1));
    const auto atom_mask=asym.eq(0).index({tok});
    const auto ld_bins=detail::centers(1.,50,options);
    const auto err_bins=detail::centers(32.,64,options);
    const double d0=1.24*std::pow(double(std::max<I>(19,frame.numel())-15),1./3.)-1.8;
    const auto tm=at::reciprocal(1.+at::pow(err_bins/d0,2));
    const bool has_frame=valid.any().item<bool>();
    Result out;
    for(I i=0;i<5;++i) {
        auto input=[&](const char* key){return pred.at(key).narrow(0,i,1);};
        auto prob=[&](const char* key){return at::softmax(input(key),-1);};
        const auto ld=at::matmul(prob("plddt"),ld_bins);
        const auto de=at::matmul(prob("pde"),err_bins);
        const auto pae_prob=prob("pae");
        const auto ae=at::matmul(pae_prob,err_bins);
        const auto raw=(de*cp).sum({-1,-2});
        const auto total=cp.sum({-1,-2});
        auto ptm=detail::zero({1},options);
        auto iptm=detail::zero({1},options);
        if(has_frame) {
            const auto value=(pae_prob*tm).sum(-1);
            auto best=[&](const T& rows){
                return std::get<0>(rows.index({detail::Slice(),valid}).max(-1));
            };
            ptm=best(value.mean(-1));
            iptm=best((value*is_other).sum(-1)/(1.e-8+is_other.sum(-1)));
        }
        // Clash checks i<j only. No chain pairs in this domain, so diagonal
        // pair tables and the interface-only flag remain at their initial values.
        const auto clash=detail::zero({1},options.dtype(at::kBool));
        const auto disorder=at::zeros_like(ptm);
        const auto rank=.8*iptm+.2*ptm+.5*disorder-100*clash;
        auto diagonal=[&](){return detail::zero({1,1,1},options)[0];};
        const auto chain_ld=ld.index({detail::Slice(),atom_mask}).to(at::kDouble).mean(-1).to(at::kFloat);
        out.summary_confidence.push_back({
            {"plddt",(ld.mean(-1)*100)[0]}, {"gpde",(raw/total)[0]},
            {"ptm",ptm[0]}, {"iptm",iptm[0]},
            {"chain_gpde",detail::one_chain(raw/(total+1.e-8))}, {"chain_pair_gpde",diagonal()},
            {"chain_ptm",detail::one_chain(ptm)}, {"chain_iptm",detail::zero({1,1},options)[0]},
            {"chain_pair_iptm",diagonal()}, {"chain_pair_iptm_global",diagonal()},
            {"chain_plddt",detail::one_chain(chain_ld)}, {"chain_pair_plddt",diagonal()},
            {"has_clash",clash[0]}, {"disorder",disorder[0]}, {"ranking_score",rank[0]},
            {"num_recycles",at::scalar_tensor(cycles,options.dtype(at::kLong))}
        });
        out.full_data.push_back({
            {"atom_plddt",ld[0]}, {"token_pair_pde",de[0]}, {"token_pair_pae",ae[0]},
            {"atom_coordinate",input("coordinate").clone()[0]}, {"contact_probs",cp.clone()},
            {"token_has_frame",frame.clone()}, {"token_asym_id",asym.clone()},
            {"atom_to_token_idx",tok.clone()}, {"atom_is_polymer",polymer.clone()}
        });
    }
    return out;
}

// DataDumper uses inverse descending argsort, not the permutation itself.
inline T ranks(const Result& out) {
    need(out.summary_confidence.size()==5,"B81 five scores");
    std::vector<T> values;
    for(const auto& r:out.summary_confidence) {
        need(!r.contains("final_score"),"B81 ranking_score only");
        values.push_back(r.at("ranking_score"));
    }
    return at::argsort(at::argsort(at::stack(values),-1,true),-1,false);
}
} // namespace b81
