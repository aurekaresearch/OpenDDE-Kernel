#pragma once
#include "b111_launch.hpp"
#include <ta_launch.hpp>
namespace b111 {
inline const auto& images(){
    static const std::array<ta50::Image,18> data{{
#include "b111_images.inc"
    }};
    return data;
}
inline const ta50::Image& member(unsigned id){
    if(auto* record=dense_images::lookup(id))return *record;
    if(id==110 || id==12)return b109::member(id);
    for(const auto& v:images())if(v.index==id)return v;
    throw std::invalid_argument("B111 missing image");
}
inline void check_image(const Invocation& op){
    const auto& v=member(op.index);
    if(op.threads!=v.threads || op.smem!=v.shared || op.args.size()!=v.slots.size())
        throw std::invalid_argument("B111 image mismatch");
    for(unsigned i=0;i<op.args.size();++i)
        if(v.slots[i].bytes!=8 && !(v.slots[i].bytes==4 && op.args[i]<=UINT32_MAX))
            throw std::invalid_argument("B111 scalar");
}
}
