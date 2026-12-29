#include "geometry.hpp"
#include "recycle.hpp"
#pragma once
// Own B81 + OpenDDE 35fe. Inference monomer after residue logits, no label.
// Caller owns CUDA device/stream and runs shape complementarity separately.
#include <b81_confidence.hpp>
#include <c10/core/impl/LocalDispatchKeySet.h>
namespace p21score {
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
inline void validate(const Weights& f,const Weights& p,I cycles,bool test_geometry=false) {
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
    need(n>4 && a>=n && test_geometry,"mixed geometry");
    tensor(asym,{n},at::kLong);
    
    tensor(tok,{a},at::kLong);
    tensor(f.at("has_frame"),{n},at::kLong);
    for(auto key:{"is_ligand","is_protein","is_rna","is_dna"})tensor(f.at(key),{a},at::kLong);
    need(asym.min().item<I>()==0 && asym.max().item<I>()<n,"chain range");
    need((f.at("is_protein")+f.at("is_rna")+f.at("is_dna")+f.at("is_ligand")).eq(1).all().item<bool>(),"atom types");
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
inline Result run_impl(const Weights& f,const Weights& pred,I cycles,bool test_geometry) {
    detail::validate(f,pred,cycles,test_geometry);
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
    const auto cpu=at::TensorOptions().device(at::kCPU).dtype(at::kFloat);
    const double d0=1.24*std::pow(double(std::max<I>(frame.numel(),19)-15),1./3.)-1.8;
    auto tm_weights=[&](){
        auto bins=b81::detail::centers(32.,64,cpu);
        return at::reciprocal(1.+at::pow(bins/d0,2)).to(dev);
    };
    auto lig=f.at("is_ligand");
    auto token_lig=at::zeros_like(asym).scatter_add(0,tok,lig).gt(0);
    std::vector<bool> ligand_chain, nonpolymer;
    for(I c=0;c<=asym.max().item<I>();++c) {
        auto mask=asym.eq(c);
        ligand_chain.push_back(token_lig.index({mask}).sum().item<I>() >= mask.sum().item<I>()/2);
        nonpolymer.push_back(lig.index({mask.index({tok})}).all().item<bool>());
    }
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

        auto best=[](const T& rows,const T& frame_mask){
            return std::get<0>(rows.index({Slice(),frame_mask}).max(-1));
        };
        if(has_frame) {
            ptm=best((pae_prob*tm_weights()).sum(-1).mean(-1),valid);
            auto value=(pae_prob*tm_weights()).sum(-1);
            iptm=best((value*is_other).sum(-1)/(1.e-8+is_other.sum(-1)),valid);
        }
        const I nc=asym.max().item<I>()+1;
        std::vector<T> masks;
        for(I c=0;c<nc;++c){auto m=asym.eq(c);need(m.any().item<bool>(),"P21 missing chain");masks.push_back(m);}
        auto gpde=detail::zero({1,nc},options),pair_gpde=detail::zero({1,nc,nc},options);
        auto cptm=detail::zero({1,nc},options),ciptm=detail::zero({1,nc},options);
        auto piptm=detail::zero({1,nc,nc},options),pglobal=detail::zero({1,nc,nc},options);
        auto cld=detail::zero({1,nc},options),pld=detail::zero({1,nc,nc},options);
        auto select2=[&](const T& x,const T& r,const T& c){return x.index({Slice(),r,Slice()}).index({Slice(),Slice(),c});};
        auto gp=[&](const T& r,const T& c){
            auto co=cp.index({r,Slice()}).index({Slice(),c});
            auto val=select2(de,r,c);return (val*co).sum({-1,-2})/(co.sum({-1,-2})+1.e-8);
        };
        for(I c=0;c<nc;++c){
            gpde.select(1,c).copy_(gp(masks[c],masks[c]));
            auto fr=valid.index({masks[c]});
            if(fr.any().item<bool>()){
                auto local=pae_prob.index({Slice(),masks[c],Slice(),Slice()}).index({Slice(),Slice(),masks[c],Slice()});
                const double dc=1.24*std::pow(double(std::max<I>(fr.numel(),19)-15),1./3.)-1.8;
                auto bins=b81::detail::centers(32.,64,cpu);
                auto ww=at::reciprocal(1.+at::pow(bins/dc,2)).to(dev);
                cptm.select(1,c).copy_(best((local*ww).sum(-1).mean(-1),fr));
            }
            cld.select(1,c).copy_(ld.index({Slice(),masks[c].index({tok})}).to(at::kDouble).mean(-1).to(at::kFloat));
            for(I e=c+1;e<nc;++e){
                auto pair=masks[c]|masks[e];
                auto value=gp(masks[c],masks[e]);pair_gpde.index_put_({Slice(),c,e},value);
                pair_gpde.index_put_({Slice(),e,c},pair_gpde.index({Slice(),c,e}));
                // On two chains this is the global score. Otherwise both
                // axes, frame validity AND length normalization are local.
                auto pv=iptm;
                if(nc>2){
                    auto fr2=valid.index({pair});
                    if(!fr2.any().item<bool>())pv=detail::zero({1},options);
                    else{
                        const double scale=1.24*std::pow(double(std::max<I>(fr2.numel(),19)-15),1./3.)-1.8;
                        auto bins=b81::detail::centers(32.,64,cpu);
                        auto ww=at::reciprocal(1.+at::pow(bins/scale,2)).to(dev);
                        auto ids=asym.index({pair});
                        auto other=ids.unsqueeze(0).ne(ids.unsqueeze(1));
                        auto slice=pae_prob.index({Slice(),pair,Slice(),Slice()})
                                           .index({Slice(),Slice(),pair,Slice()});
                        auto expected=(slice*ww).sum(-1);
                        pv=best((expected*other).sum(-1)/(1.e-8+other.sum(-1)),fr2);
                    }
                }
                piptm.index_put_({Slice(),c,e},pv);piptm.index_put_({Slice(),e,c},piptm.index({Slice(),c,e}));
                auto dl=ld.index({Slice(),pair.index({tok})}).to(at::kDouble).mean(-1).to(at::kFloat);
                pld.index_put_({Slice(),c,e},dl);pld.index_put_({Slice(),e,c},dl);
            }
        }
        if(nc>=2){
            // Ordered (i,j) pairs with a frame on i, in stock insertion
            // order. Cache the frame flag instead of synchronizing per pair.
            std::vector<bool> framed;
            for(const auto& m:masks)framed.push_back((m&valid).any().item<bool>());
            for(I c=0;c<nc;++c){
                std::vector<T> vals;
                for(I p=0;p<nc;++p)if(framed[p]){
                    if(p==c){
                        for(I q=0;q<nc;++q)if(q!=p)vals.push_back(piptm.index({Slice(),p,q}));
                    }else vals.push_back(piptm.index({Slice(),p,c}));
                }
                if(!vals.empty())ciptm.select(1,c).copy_(at::stack(vals,-1).mean(-1));
            }
            for(I c=0;c<nc;++c)for(I e=0;e<nc;++e)if(c!=e)
                pglobal.index_put_({Slice(),c,e},ligand_chain[c]?ciptm.select(1,c):ligand_chain[e]?ciptm.select(1,e):(ciptm.select(1,c)+ciptm.select(1,e))*.5);
        }
        bool collision=false;
        for(I c=0;c<nc;++c)for(I e=c+1;e<nc;++e){
            if(nonpolymer[c] || nonpolymer[e])continue;
            auto x=input("coordinate")[0].index({masks[c].index({tok}),Slice()});
            auto y=input("coordinate")[0].index({masks[e].index({tok}),Slice()});
            auto cnt=at::cdist(x,y).lt(1.1).sum().item<I>();
            collision=collision || cnt>100 || double(cnt)/std::min(x.size(0),y.size(0))>.5;
        }
        const auto clash=at::full({1},collision,options.dtype(at::kBool));
        const auto disorder=at::zeros_like(ptm);
        const auto rank=.8*iptm+.2*ptm+.5*disorder-100*clash;
        Weights summary{
            {"plddt",(ld.mean(-1)*100)[0]}, {"gpde",(raw/total)[0]},
            {"ptm",ptm[0]}, {"iptm",iptm[0]}, {"chain_gpde",gpde[0]},
            {"chain_pair_gpde",pair_gpde[0]}, {"chain_ptm",cptm[0]}, {"chain_iptm",ciptm[0]},
            {"chain_pair_iptm",piptm[0]}, {"chain_pair_iptm_global",pglobal[0]},
            {"chain_plddt",cld[0]}, {"chain_pair_plddt",pld[0]},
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


inline Result run(const Weights& f,const Weights& p,I cycles=10){return run_impl(f,p,cycles,false);}
inline T coordinates(const Result& r) {
    need(r.full_data.size()==5,"B98 samples");
    std::vector<T> xyz;
    for(const auto& row:r.full_data){
        const auto& x=row.at("atom_coordinate");
        need(x.device().is_cpu() && x.dim()==2 && x.size(1)==3 && x.scalar_type()==at::kFloat,"P21 coordinates");
        xyz.push_back(x);
    }
    return at::stack(xyz);
}
} // p21score
