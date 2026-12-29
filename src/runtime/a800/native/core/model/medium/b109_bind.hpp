#pragma once
#include "b109_launch.hpp"

namespace dense_images {
inline const ta50::Image* lookup(unsigned index){
    if(index==51 || (index>=54 && index<=58))return &ta50::image(index);
    static const std::array<ta50::Image,3> aligned{{
{115,"p1_bias64_bf16","aa19b4d03236c180b93ec5b4ed3b5d9961d454a60fabb9c488e81f220408a83f",8808,128,0,{{0,8},{8,8},{16,4},{20,4},{24,8},{32,8}}},
{116,"triattn_gated_R2_private_v1_uniform_g4_lane_tile64_pairs","2f507ca03b3982c7bbee6845cb47f121eaf5bc2b25b809dd651e1342892a421d",127280,128,57344,{{0,8},{8,8},{16,8},{24,8},{32,8},{40,8},{48,8},{56,4},{64,8},{72,4},{76,4},{80,4},{84,4},{88,4},{92,4},{96,4},{100,4},{104,4},{108,4},{112,4},{116,4},{120,4},{124,4},{128,4},{132,4},{136,4},{140,4},{144,4},{152,8},{160,8}}},
{117,"_residual_projection_kernel","c98158edc677f042c8987bd3dac84eef7f2ad123adba4b711d7939052aa4c7ff",125280,128,81920,{{0,8},{8,8},{16,8},{24,8},{32,4},{36,4},{40,4},{44,4},{48,4},{52,4},{56,4},{60,4},{64,4},{68,4},{72,8},{80,8}}},
    }};
    for(const auto& entry:aligned)if(entry.index==index)return &entry;
    return nullptr;
}
}
namespace b109 {
inline const auto& images(){
    static const std::array<ta50::Image,13> data{{
#include "b109_images.inc"
    }};
    return data;
}
inline const auto& aligned_images(){
    static const std::array<ta50::Image,4> extra{{
{7,"_row_ln_kernel","e258a4a50c4a7a6b015be1a98204be1fabe800552bc3eebdd69943190cd7ace1",73392,64,2048,{{0,8},{8,8},{16,8},{24,8},{32,8},{40,4},{44,4},{48,4},{52,4},{56,4},{60,4},{64,4},{72,8},{80,8}}},
{32,"_row_ln_kernel","024eeffa88910fd65a89a092754a1e20784051dea7183404f88fb11219208f1b",73136,64,64,{{0,8},{8,8},{16,8},{24,8},{32,8},{40,4},{44,4},{48,4},{52,4},{56,4},{60,4},{64,4},{72,8},{80,8}}},
{35,"_k_ln_rows","75a97a0d920db46ff0f11d42c2ea375287fec7df3a2ddefe2b97cef37e744c38",117040,256,2048,{{0,8},{8,8},{16,8},{24,8},{32,4},{36,4},{40,4},{48,8},{56,8}}},
{36,"_k_out9","7f9db6139a3559f4274c5c67d665e3d6b3b8f3f0022038210ced444349130e92",73952,128,49152,{{0,8},{8,8},{16,8},{24,8},{32,8},{40,8},{48,4},{56,8},{64,8}}},
    }};
    return extra;
}
inline const ta50::Image& member(unsigned id){
    if(id==59 || id==60 || id==61 || (id>=41 && id<=44))return ta50::image(id);
    if(auto* record=dense_images::lookup(id))return *record;
    for(const auto& v:aligned_images())if(v.index==id)return v;
    for(const auto& v:images())if(v.index==id)return v;
    throw std::invalid_argument("B109 missing image");
}
inline void check_image(const Invocation& op){
    const auto& v=member(op.index);
    if(op.threads!=v.threads || op.smem!=v.shared || op.args.size()!=v.slots.size())
        throw std::invalid_argument("B109 image mismatch");
    for(unsigned i=0;i<op.args.size();++i)
        if(v.slots[i].bytes!=8 && !(v.slots[i].bytes==4 && op.args[i]<=UINT32_MAX))
            throw std::invalid_argument("B109 scalar");
}
}
