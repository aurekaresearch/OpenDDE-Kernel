#pragma once
// OpenDDE 2.0 7-role/full/chunk128 CPU path. Caller holds Job.fields' owner
// while Result.fields lives. No dispatcher registration or cached state.
#include <b75_template.hpp>

namespace b77 {
using b66::T;
using b66::Weights;
using b66::need;
using b75::tensor;
using I=int64_t;
using Key=std::string;
struct Result {
    Weights fields;
    T s_inputs,s,z;
};

// generate_relp is not the projection through the relative position weights.
inline T relative_rows(const Weights& f,I start,I count) {
    const auto width=f.at("asym_id").numel();
    need(width>1 && start>=0 && count>0 && start<=width-count,"relative row span");
    auto delta=[&](const char* k) {
        const auto& t=f.at(k);
        need(t.dim()==1 && t.size(0)==width && t.scalar_type()==at::kLong,"relative index");
        return t.narrow(0,start,count).unsqueeze(1)-t.unsqueeze(0);
    };
    // One float output. Each slice receives exactly one positive entry
    // per token pair. This avoids integer one_hot, concatenation and cast
    // materializations, all of which formerly overlapped at expanded M.
    auto chain=delta("asym_id").eq(0), entity=delta("entity_id").eq(0);
    auto res=delta("residue_index");
    const auto m=res.size(0);
    need(m==count && res.dim()==2 && res.size(1)==width && res.scalar_type()==at::kLong,
         "relative feature shape");
    T encoded=at::zeros({m,width,139},res.options().dtype(at::kFloat));
    auto fill=[&](const T& d,I lim,const T& valid,I first){
        auto idx=at::where(valid,(d+lim).clamp(0,2*lim),2*lim+1);
        encoded.narrow(2,first,2*lim+2).scatter_(2,idx.unsqueeze(2),1.);
    };
    fill(res,32,chain,0);
    fill(delta("token_index"),32,chain & res.eq(0),66);
    encoded.select(2,132).copy_(entity);
    fill(delta("sym_id"),2,entity,133);
    return encoded;
}
inline T relative(const Weights& f) {
    return relative_rows(f,0,f.at("asym_id").numel());
}

// Only call after the refiner. Leaves the caller's residue dictionary intact.
inline void drop_residue_only(Weights& expanded) {
    for(auto k:{"msa","has_deletion","deletion_value","msa_mask","profile","deletion_mean","token_bonds"})
        expanded.erase(k);
    std::erase_if(expanded,[](const auto& e){return e.first.starts_with("template_");});
}

inline Result run(const Weights& w,const Weights& f,const T& embedded,const T& s,const T& z) {
    b75::policy();
    need(s.dim()==2,"B77 single rank");
    const auto& parent=f.at("parent_residue_idx");
    const auto& role=f.at("subtoken_role_id");
    const I n=s.size(0),m=parent.numel(),a=f.at("atom_to_token_idx").numel();
    need(n>=2 && n<=128 && m>=1 && m<=256 && a>0 && a<=2048,"B77 small CPU geometry");
    tensor(embedded,{n,449},at::kFloat);
    tensor(s,{n,512},at::kFloat);
    tensor(z,{n,n,512},at::kFloat);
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
         role.min().item<I>()>=0 && role.max().item<I>()<7,"B77 parent or role");
    auto optional=[&](const char* k,I value) {
        if(!f.contains(k))return at::full_like(parent,value);
        tensor(f.at(k),{m},at::kLong);
        return f.at(k);
    };
    auto prev=optional("prev_parent_residue_idx",-1), next=optional("next_parent_residue_idx",-1);
    if(f.contains("structural_polymer_type"))tensor(f.at("structural_polymer_type"),{m},at::kLong);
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
    auto hidden=at::linear(at::layer_norm(base,{512},lw,lb,1e-5),wi);
    auto single=(base+at::linear(at::silu(hidden),wo))
                   +at::embedding(param("single_role_embedding.weight",{7,512}),role);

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
    const auto type_lut=at::tensor(std::initializer_list<I>{0,1,4,7,2,3,7,7,5,7,6,7,7,7,7,7},role.options());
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
        T channels,score;
        auto add=[&](const Key& tag,const T& flag){
            auto e=at::embedding(param(tag+"_embedding.weight",{2,512}),flag.to(at::kLong));
            auto b=param("attn_bias_"+tag,{})*flag.to(at::kFloat);
            channels=channels.defined()?channels+e:e;
            score=score.defined()?score+b:b;
        };
        add("same_parent",same);
        add("same_residue_twin",twin);
        add("prev_bb_chain",prev_bb);
        add("next_bb_chain",next_bb);
        channels=channels+at::embedding(param("role_pair_type_embedding.weight",{8,512}),type);
        score=score+param("attn_bias_role_pair_type",{8}).index({type});
        pair.narrow(0,start,len).copy_(updated+channels);
        bias.narrow(0,start,len).copy_(score);
    }
    out["structural_pair_attn_bias"]=std::move(bias);
    out["relp"]=relative(out);
    return {std::move(out),std::move(inputs),std::move(single),std::move(pair)};
}
} // namespace b77
