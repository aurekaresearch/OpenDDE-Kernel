#pragma once
#include "b115_routes.hpp"
#include <set>
namespace b115 {
inline const ta50::Image& member(unsigned index){
    // Match A105's exact positive NT/NJT signatures in the common pair bank.
    if(index==57 || index==58 || index==43 || index==44 || index==59 || index==60)return ta50::image(index);
    static const ta50::Image bank[]={
#include "b115_images.inc"
    };
    for(const auto& r:bank)if(r.index==index)return r;
    throw std::invalid_argument("missing post-stack image");
}
inline void check_image(const Invocation& op){
    const auto& img=member(op.index);
    a104::require(op.threads==img.threads && op.smem==img.shared && op.args.size()==img.slots.size(),
                  "post-stack image mismatch");
    for(unsigned i=0;i<op.args.size();++i)
        a104::require(img.slots[i].bytes==8 || (img.slots[i].bytes==4 && op.args[i]<=UINT32_MAX),
                      "post-stack scalar");
}
template<class Add>void preload(unsigned n,unsigned m,Add&& add){
    // The two stages own distinct plans and dedicated invocation
    // sequences. Their logical widths may coincide for glycine-only jobs.
    a104::require(m>=n,"expanded width smaller than input");
    const b109::Plan r(m);
    const b111::Plan h(n);
    std::set<unsigned> ids;
    for(unsigned i=0;i<r.steps.size();++i){
        auto q=refiner(r,i);
        r.check(q,i);check_image(q);ids.insert(q.index);
    }
    for(unsigned i=0;i<h.per_block;++i){
        auto q=confidence(h,i);
        h.check(q,i);check_image(q);ids.insert(q.index);
    }
    for(auto id:ids)add(member(id));
}
} // b115
namespace b111 {using b115::check_image;}
