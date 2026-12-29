#include "geometry.hpp"
// Included in a91::run immediately after both ten-cycle trunk outputs exist.
{
    owner->stack.release_workspace();
    const auto before=state(d);
    Weights fields;
    for(auto& [key,value]:job.fields){
        if(key=="bond_mask"){
            // The only downstream uses are checked identity and erasure by retire::release.
            const auto atoms=job.fields.at("atom_to_token_idx").numel();
            need(value.is_cpu() && value.scalar_type()==at::kLong && value.is_contiguous() &&
                 value.dim()==2 && value.size(0)==atoms && value.size(1)==atoms,
                 "unused host atom mask");
            fields.emplace(key,value);
        }
        else if(key=="inference_seed")fields.emplace(key,value);
        else if(e.contains(key))fields.emplace(key,e.at(key));
        else if(f.contains(key))fields.emplace(key,f.at(key));
        else fields.emplace(key,value.to(d));
    }
    fields.emplace("relp",f.at("relp"));
    auto out=b109::pending(expander,fields,embedded,s,z);
    retire::release(e,f,fields,out.fields);
    at::accelerator::emptyCache(); // explicit trim variant only
    unsigned observed=0;
    auto record=[&](Key name,const T& x){
        if(!proof){++observed;return;}
        auto digest=hash(x);
        std::cout<<"POST "<<name<<" "<<digest<<"\n";
        ++observed;
    };
    std::vector<std::pair<Key,Key>> delayed_post;
    auto watch=[&](int i,const char* k,const T& x){
        if(proof)delayed_post.emplace_back(std::to_string(i)+"."+k,hash(x));
        ++observed;
    };
    const auto& bias=out.fields.at("structural_pair_attn_bias");
    record("expanded.input",out.s_inputs);
    record("expanded.s",out.s);
    record("expanded.z",out.z);
    record("expanded.bias",bias);
#ifdef ODE91_CUDA
    owner->assert_owner();
    auto send=[&](const a84::Invocation& op){owner->refine_issue(op);};
    b109::Refine<decltype(send)> runner{send};
        clock304.mark("refine");
    std::tie(out.s,out.z)=runner.run(refiner,std::move(out.s),std::move(out.z),bias,watch);
    need(observed==40 && owner->refine_count==b109::commands(ode_request::active().m)*((ordinal+1)),"refiner coverage");
#else
    std::tie(out.s,out.z)=host77::refine(refiner,std::move(out.s),std::move(out.z),bias,watch);
    need(observed==24,"refiner coverage");
#endif
    need(!proof || delayed_post.size()+4==observed,"proof count");
    need(out.fields.size()==70 && !out.fields.contains("relp"),"late relative streaming");
    // Full diagnostic has the original value available for the reference hash.
    if(proof){
        retire::restore(out.fields);
        record("expanded.relative",out.fields.at("relp"));
    }else ++observed;
    for(const auto& [name,digest]:delayed_post)std::cout<<"POST "<<name<<" "<<digest<<"\n";
#ifdef ODE91_CUDA
    need(observed==41,"refiner records");
    std::cout<<"REFINER "<<owner->refine_count<<"\n";
#else
    need(observed==25,"refiner records");
#endif
    need(out.fields.size()==(proof ? 71u : 70u) && state(d)==before,"post-trunk RNG or fields");
    at::accelerator::emptyCache();
        clock304.mark("sample");
    auto coordinates=a96::run(network,out,hash,proof);
        clock304.mark("retire");
    // All graph, cache and device consumers of the expanded states are done.
    // Confidence uses the original residue states and the sampled coordinates.
    out=b77::Result{};
    at::accelerator::emptyCache();
    need(state(d)==before && coordinates.sizes().equals({5,ode_request::active().atoms,3}),"diffusion RNG or shape");
#include "a99_result.inc"
}
