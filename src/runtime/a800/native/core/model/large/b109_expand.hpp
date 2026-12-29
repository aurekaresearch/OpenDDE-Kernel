#pragma once
#include "geometry.hpp"
// OpenDDE 2.0: post-trunk, pre-refiner. Caller owns verified B63 fields,
// frozen release, device/stream and eager no-hook execution (no capture).
// No cached state. Result.fields retains input aliases; keep Job alive.
// Drop residue-only fields with b77::drop_residue_only AFTER refinement.
#include <b77_expand.hpp>
#include <c10/core/impl/LocalDispatchKeySet.h>

namespace b109 {
using b66::T;
using b66::Weights;
using b66::need;
using b77::I;
using b77::Key;
using b77::Result;

inline Result pending(const Weights& w,const Weights& fields,const T& embedded,const T& s,const T& z) {
    const auto& f=fields;
    need(!at::GradMode::is_enabled() && !c10::InferenceMode::is_enabled()
         && s.defined() && s.dim()==2 && (s.is_cpu() || s.is_cuda()),"B109 frozen eager state");
    const auto dev=s.device();
    const auto kind=dev.type();
    const bool amp=at::autocast::is_autocast_enabled(kind);
    need((amp && at::autocast::get_autocast_dtype(kind)==at::kBFloat16) ||
         (!amp && s.is_cpu()),"B109 AMP policy");
    const auto dt=amp?at::kBFloat16:at::kFloat;
    need(w.size()==65 && f.size()==79 && !f.contains("structural_pair_attn_bias"),
         "B109 weight and residue input inventory");
    auto tensor=[&](const T& x,const b66::D& dims,at::ScalarType dtype){
        need(x.defined() && x.device()==dev && x.layout()==at::kStrided &&
             x.scalar_type()==dtype && x.sizes().equals(dims) && !x.requires_grad() &&
             !x.is_inference() && !x.is_neg() && !x.is_conj(),"B109 tensor contract");
    };
    const auto& parent=f.at("parent_residue_idx");
    const auto& role=f.at("subtoken_role_id");
    const I n=s.size(0),m=parent.numel(),a=f.at("atom_to_token_idx").numel();
    need(n>=725 && ode_request::residue_capacity(n) && ode_request::expanded_plane(m) && m>=n && a>0 && a<=16384,"B109 geometry");
    tensor(embedded,{n,449},at::kFloat);
    tensor(s,{n,512},dt);
    tensor(z,{n,n,512},dt);
    tensor(f.at("relp"),{n,n,139},at::kFloat);
    for (const auto& kv:f) {
        const auto& v=kv.second;
        need(v.defined() && !v.is_inference() && !v.requires_grad() &&
             (v.device()==dev || (kv.first=="bond_mask" && v.is_cpu() && v.dim()==2 &&
                                  v.scalar_type()==at::kLong && v.size(0)==a && v.size(1)==a &&
                                  v.is_contiguous()) || (kv.first=="inference_seed" && v.is_cpu() && v.numel()==1)) &&
             !kv.first.starts_with("residue_level_"),"B109 residue field");
    }
    for(auto k:{"token_index","asym_id","residue_index","entity_id","sym_id","has_frame"})
        tensor(f.at(k),{n},at::kLong);
    for(auto k:{"parent_residue_idx","subtoken_role_id","structural_token_index","structural_has_frame"})
        tensor(f.at(k),{m},at::kLong);
    for(auto k:{"atom_to_token_idx","atom_to_tokatom_idx","pae_rep_atom_mask","distogram_rep_atom_mask",
                "atom_to_structural_token_idx","atom_to_structural_tokatom_idx",
                "structural_pae_rep_atom_mask","structural_distogram_rep_atom_mask"})
        tensor(f.at(k),{a},at::kLong);
    tensor(f.at("frame_atom_index"),{n,3},at::kLong);
    tensor(f.at("structural_frame_atom_index"),{m,3},at::kLong);
    need(parent.min().item<I>()>=0 && parent.max().item<I>()<n &&
         role.min().item<I>()>=0 && role.max().item<I>()<7,"B109 parent or role");
    for(auto k:{"prev_parent_residue_idx","next_parent_residue_idx","structural_polymer_type"})
        tensor(f.at(k),{m},at::kLong);
    const auto& prev=f.at("prev_parent_residue_idx");
    const auto& next=f.at("next_parent_residue_idx");
    auto param=[&](const Key& k,b66::D dims)->const T& {
        const auto& t=w.at("structural_token_expander."+k);
        tensor(t,dims,at::kFloat);
        return t;
    };
    const auto& lw=param("single_split_mlp.0.weight",{512});
    const auto& lb=param("single_split_mlp.0.bias",{512});
    const auto& wi=param("single_split_mlp.1.weight",{1024,512});
    const auto& wo=param("single_split_mlp.3.weight",{512,1024});
    auto inputs=embedded.index_select(0,parent)
                   +at::embedding(param("single_input_role_embedding.weight",{7,449}),role);
    auto base=s.index_select(0,parent);
    T norm;
    {
        // OpenFoldLayerNorm: explicit low-precision affine and no AMP promotion.
        c10::impl::ExcludeDispatchKeyGuard off(s.is_cuda()?c10::DispatchKey::AutocastCUDA:
                                                         c10::DispatchKey::AutocastCPU);
        norm=at::layer_norm(base,{512},lw.to(dt),lb.to(dt),1e-5);
    }
    auto hidden=at::linear(norm,wi);
    auto single=(base+at::linear(at::silu(hidden),wo))
                   +at::embedding(param("single_role_embedding.weight",{7,512}),role).to(dt);

    Weights out=f;
    for(auto k:{"token_index","asym_id","residue_index","entity_id","sym_id","atom_to_token_idx",
                "atom_to_tokatom_idx","has_frame","frame_atom_index","pae_rep_atom_mask","distogram_rep_atom_mask"})
        out[Key("residue_level_")+k]=f.at(k);
    for(auto k:{"asym_id","residue_index","entity_id","sym_id"})out[k]=f.at(k).index_select(0,parent);
    out["token_index"]=f.at("structural_token_index");
    out["atom_to_token_idx"]=f.at("atom_to_structural_token_idx");
    out["atom_to_tokatom_idx"]=f.at("atom_to_structural_tokatom_idx");
    out["has_frame"]=f.at("structural_has_frame");
    out["frame_atom_index"]=f.at("structural_frame_atom_index");
    const auto& chain=out.at("asym_id");
    // atom, protein BB/SC, DNA BB/base, RNA BB/base -> BB,SC,base,other.
    auto bb=role.eq(1)|role.eq(3)|role.eq(5);
    auto sc=role.eq(2), nuc=role.eq(4)|role.eq(6);
    auto partner=sc|nuc;
    auto category=at::full_like(role,3);
    category.masked_fill_(bb,0).masked_fill_(sc,1).masked_fill_(nuc,2);
    const auto type_lut=at::tensor(std::initializer_list<I>{0,1,4,7,2,3,7,7,5,7,6,7,7,7,7,7},role.options().device(at::kCPU)).to(dev);
    // Existing P1 bias LUT: role pair in the high three bits, then four flags.
    // Cast EACH embedding before left-to-right addition. No leading +0.
    const auto key=at::arange(128,role.options());
    T lut;
    I shift=3;
    for (Key tag:{"same_parent","same_residue_twin","prev_bb_chain","next_bb_chain"}) {
        auto bit=at::bitwise_and(at::bitwise_right_shift(key,shift--),1);
        auto row=at::embedding(param(tag+"_embedding.weight",{2,512}),bit).to(dt);
        lut=lut.defined()?lut+row:row;
    }
    lut=lut+at::embedding(param("role_pair_type_embedding.weight",{8,512}),
                          at::bitwise_right_shift(key,4)).to(dt);
    auto pair=at::empty({m,m,512},z.options());
    auto bias=at::empty({m,m},z.options());
    for(I start=0;start<m;start+=128) {
        const I len=std::min<I>(128,m-start);
        auto rows=[&](const T& t){return t.narrow(0,start,len).unsqueeze(1);};
        auto x=z.index_select(0,parent.narrow(0,start,len)).index_select(1,parent);
        auto flat=x.view({len*m,512});
        auto change=at::zeros_like(flat);
        auto dummy=at::zeros({},z.options());
        const auto id=(rows(role)*7+role).reshape({-1});
        for(I i=0;i<49;++i) {
            const T& matrix=param("pair_block_proj."+std::to_string(i)+".weight",{512,512});
            auto mask=id.eq(i);
            if(mask.any().item<bool>()) {
                auto update=at::linear(flat.index({mask}),matrix);
                change.index_put_({mask},update);
            } else {
                // Preserve stock's empty-pair projection and floating-point add.
                dummy=dummy+at::linear(flat.narrow(0,0,1),matrix).sum()*0.0;
            }
        }
        auto updated=x+(change.view_as(x)+dummy);
        auto same=rows(parent).eq(parent);
        auto twin=same & ((rows(bb)&partner)|(rows(partner)&bb));
        auto along=rows(bb)&bb&rows(chain).eq(chain);
        auto prev_bb=along&rows(prev).eq(parent), next_bb=along&rows(next).eq(parent);
        auto type=type_lut.index({rows(category)*4+category});
        T score;
        auto codes=type.clamp(-1,8);
        auto add=[&](const Key& tag,const T& flag){
            codes.mul_(2).add_(flag);
            auto b=param("attn_bias_"+tag,{}).to(dt)*flag.to(dt);
            score=score.defined()?score+b:b;
        };
        add("same_parent",same);
        add("same_residue_twin",twin);
        add("prev_bb_chain",prev_bb);
        add("next_bb_chain",next_bb);
        auto channels=lut.index_select(0,codes.reshape({-1})).view({len,m,512});
        score=score+param("attn_bias_role_pair_type",{8}).index({type}).to(dt);
        need(updated.scalar_type()==dt && score.scalar_type()==dt,"B109 pair dtype");
        pair.narrow(0,start,len).copy_(updated+channels);
        bias.narrow(0,start,len).copy_(score);
    }
    out["structural_pair_attn_bias"]=std::move(bias);
    need(out.erase("relp")==1,"drop residue relative alias");
    need(inputs.scalar_type()==at::kFloat && single.scalar_type()==dt && out.size()==90,
         "B109 expanded outputs");
    return {std::move(out),std::move(inputs),std::move(single),std::move(pair)};
}
} // namespace b109
