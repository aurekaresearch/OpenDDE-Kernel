#pragma once
#include "b77_expand.hpp"
#include <vector>
#include <utility>
#include <string>
namespace retire {
using b66::T;
using b66::Weights;
using b66::need;

// Only for the one-shot, default-stream native runner. First finish the
// ten cycles and ALL normal B109 validation + numerical expansion. The
// caller still owns Job.fields on CPU. Do not mutate tensor values.
inline void release(Weights& embedding,Weights& trunk,Weights& residue,Weights& expanded){
    need(embedding.size()==12 && trunk.size()==13 && residue.size()==79 &&
         expanded.size()==90 && !expanded.contains("relp"),"retire scope");
    for(auto k:{"asym_id","entity_id","residue_index","token_index","sym_id"})
        need(expanded.at(k).defined() && residue.at(k).defined(),"relative inputs");
    for(auto k:{"msa","msa_mask","has_deletion","deletion_value","template_distogram",
                "template_unit_vector","template_pseudo_beta_mask","template_backbone_frame_mask",
                "token_bonds"})
        need(trunk.at(k).is_same(residue.at(k)) && residue.at(k).is_same(expanded.at(k)),
             "unexpected trunk field alias");
    need(trunk.at("relp").is_same(residue.at("relp")) &&
         residue.at("bond_mask").is_same(expanded.at("bond_mask")) &&
         expanded.at("atom_to_token_idx").is_same(expanded.at("atom_to_structural_token_idx")),
         "unexpected post aliases");
    trunk.clear();
    embedding.clear();
    // No later consumer reads these keys in either map. Keep all original
    // CPU fields, residue s/z, embedding, atom masks, frames, and chain IDs.
    b77::drop_residue_only(residue);
    b77::drop_residue_only(expanded);
    need(residue.erase("relp")==1 && residue.erase("bond_mask")==1 &&
         expanded.erase("bond_mask")==1 && residue.size()==58 && expanded.size()==70,
         "post-release inventory");
}
inline void restore(Weights& x){
    need(x.size()==70 && !x.contains("relp"),"late relative state");
    auto rel=b77::relative(x); // original scatter order and dtype, exactly once
    need(x.emplace("relp",std::move(rel)).second && x.size()==71,"late relative");
}
} // namespace retire
