#pragma once
#include "b111_bind.hpp"
#include "b114_schedule.hpp"
namespace b115 {
// Verified large auxiliary + expanded + confidence images only.
// No data-specific routing. #120 is optional and belongs to the sampler.
template<class Add>void register_images(const a105::Schedule& plan,unsigned m,Add&& add,bool gain_only=false){
    std::set<unsigned> ids;
    for(const auto& op:plan.commands){
        auto& ref=a105::image(op.index);
        auto& r=member(op.index);
        a104::require(ref.sha==r.sha && ref.length==r.length && ref.name==r.name &&
               ref.threads==r.threads && ref.shared==r.shared && ref.slots==r.slots,"A105 bank mismatch");
        check_image(op);
        ids.insert(op.index);
    }
    preload(plan.n,m,[&](const ta50::Image& im){ids.insert(im.index);});
    if(gain_only)ids.insert(120);
    for(auto id:ids)add(member(id));
}
} // b115
