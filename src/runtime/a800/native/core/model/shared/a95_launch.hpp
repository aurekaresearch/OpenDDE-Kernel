#include "geometry.hpp"
#pragma once
// Diffusion atom attention only, 5 samples sharing one atom context. The pair
// input has one sample. The query/gate and key/value storage use a 256 pitch.
#include <a88_launch.hpp>
#include <cmath>
namespace a95 {
using a84::Invocation;
using a84::U;
using a88::launch::require;
using a88::launch::disjoint;
constexpr std::array<unsigned,8> sequence{22,22,23,24,25,22,26,25};

inline const std::array<ta50::Image,5>& images(){
    static const std::array<ta50::Image,5> table{{
#include "a95_images.inc"
    }};
    return table;
}
// Roles 22..26 keep their original order. Only role 23 has distinct
// physical entries. A negative signature and a positive one never alias.
inline const ta50::Image& selected(unsigned role) {
    require(role>=22 && role<=26,"atom member");
    const auto& base=images().at(role-22);
    require(base.index==role,"atom order");
    if(role!=23)return base;
    const unsigned id=ode_request::active().atom_image();
    if(id==23)return base;
    static const std::array<ta50::Image,3> extra{{
        {150,"_local_pair_bias_attention_kernel_150","10ad022ceabc8f89d9f03232d89bc92953304df21fa039d7fff76baeb9d494fe",52736,128,7168,images()[1].slots},
        {151,"_local_pair_bias_attention_kernel_151","4beb72cd763bb404aac753dd4f75199ed6425a643a0b12c5d161d0fe2b06adc8",52736,128,7168,images()[1].slots},
        {152,"_local_pair_bias_attention_kernel_152","a659a3dfc8b6c076174c4fc6edbe5538a8bb4aa367da55c856501314024258a6",52736,128,7168,images()[1].slots},
    }};
    const auto& image=extra.at(id-150);
    require(image.index==id,"atom alignment");
    return image;
}
inline unsigned physical_slot(unsigned id){
    const unsigned role=(id>=150 && id<=152)?23:id;
    require(selected(role).index==id,"atom signature mismatch");
    return role-22;
}
inline Invocation plan(unsigned id,U a,U b,U c,U d=0,U e=0,U f=0){
    const U atoms=ode_request::active().atoms,windows=ode_request::active().windows();
    const U rows=5*atoms,x=rows*128;
    const auto& image=selected(id);
    constexpr U eps=std::bit_cast<unsigned>(1e-5f);
    auto finish=[&](unsigned grid,std::vector<U> args){
        args.insert(args.end(),{0,0});
        require(args.size()==image.slots.size(),"atom parameters");
        for(unsigned j=0;j<args.size();++j)
            require(image.slots[j].bytes==8 || (image.slots[j].bytes==4 && args[j]<=UINT32_MAX),"atom width");
        return Invocation{image.index,image.threads,image.shared,{grid,1,1},std::move(args)};
    };
    if(id!=23)require(!e && !f && (id==25 || !d),"extra atom pointer");
    switch(id){
        case 22:
            disjoint({{a,atoms*128*4},{b,512},{c,atoms*128*2}});
            return finish(atoms,{a,b,a,c,eps,128,128});
        case 23:{
            // a Q/G, b K/V, c unexpanded P, d projection, e gain, f output
            disjoint({{a,x*4},{b,x*4},{c,windows*32*128*16*4},{d,4*16*2},{e,16*4},{f,x*2}});
            const U sample=atoms*256;
            return finish(20*windows,{a,b,b+256,c,d,e,f,atoms,windows,eps,std::bit_cast<unsigned>(std::sqrt(32.f)),
                               sample,256,32,sample,256,32,sample,256,32,
                               0,32*128*16,128*16,16,atoms*128,128,32});
        }
        case 24:
            disjoint({{a,x*2},{b,x*4},{c,x*2}});
            return finish((rows+7)/8,{a,b+256,c,x,128,256,128});
        case 25:
            // The gate is broadcast over 5 samples and made contiguous before launch.
            disjoint({{a,x*2},{b,x*2},{c,x*4},{d,x*4}});
            return finish((rows+7)/8,{a,b,c,d,x,128,128,128,128});
        case 26:
            require(!c,"unexpected SwiGLU argument");
            disjoint({{a,x*8},{b,x*4}});
            return finish((rows+3)/4,{a,b,x*2,512,256});
    }
    throw std::invalid_argument("unrecognized atom plan");
}
inline void check(const Invocation& op,unsigned pos){
    const auto role=sequence[pos%8];
    require(pos<25*6*8 && selected(role).index==op.index,"atom sequence");
    const auto& a=op.args;
    require(a.size()==selected(role).slots.size(),"atom count");
    auto expected=[&]{
        switch(role){
            case 22:return plan(22,a[0],a[1],a[3]);
            case 23:return plan(23,a[0],a[1],a[3],a[4],a[5],a[6]);
            case 24:require(a[1]>=256,"atom gate offset");return plan(24,a[0],a[1]-256,a[2]);
            case 25:return plan(25,a[0],a[1],a[2],a[3]);
            default:return plan(26,a[0],a[1],0);
        }
    };
    require(op==expected(),"atom signature");
}
}
