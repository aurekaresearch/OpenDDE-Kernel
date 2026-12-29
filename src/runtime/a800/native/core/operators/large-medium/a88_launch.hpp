#pragma once
// Restrict the six MSA members to the single recorded bridge geometry.
// Host-side ABI and ordering only. The caller supplies and owns live buffers.
#include "a84_pt.hpp"
#include "ta_launch.hpp"
#include <algorithm>
#include <utility>

namespace a88 {
namespace launch {
using a84::Invocation;
using a84::U;
using ta50::Image;
inline constexpr std::array<unsigned,9> sequence{5,6,5,7,8,7,8,9,2};

inline void require(bool ok,const char* s){if(!ok)throw std::invalid_argument(s);}
inline const std::array<Image,6>& images(){
    static const std::array<Image,6> result{{
#include "a88_images.inc"
    }};
    return result;
}
inline const Image& member(unsigned id){
    for(const auto& i:images()) if(i.index==id)return i;
    throw std::invalid_argument("unlisted MSA member");
}
inline void disjoint(std::initializer_list<std::pair<U,U>> regions){
    for(auto it=regions.begin();it!=regions.end();++it){
        auto [lo,bytes]=*it;
        require(lo && lo%16==0 && bytes && lo<=std::numeric_limits<U>::max()-bytes,"MSA range");
        for(auto p=regions.begin();p!=it;++p)
            require(lo+bytes<=p->first || p->first+p->second<=lo,"MSA overlap");
    }
}

inline void validate(const Invocation& op,unsigned ordinal){
    require(ordinal<360 && sequence[ordinal%sequence.size()]==op.index,"MSA command order");
    const auto& meta=member(op.index);
    const auto& a=op.args;
    require(a.size()==meta.slots.size() && op.threads==meta.threads && op.smem==meta.shared,"MSA ABI");
    for(unsigned j=0;j<a.size();++j){
        auto bytes=meta.slots[j].bytes;
        require(bytes==8 || (bytes==4 && a[j]<=UINT32_MAX),"MSA scalar width");
    }
    constexpr U p=10000ull*512*2;
    if(op.index==2){
        disjoint({{a[0],p},{a[1],4096*512*2},{a[2],4*p}});
        require(op.grid==std::array<unsigned,3>{128,20,1} &&
                a[3]==10000 && a[4]==0 && a[5]==0,"MSA PT signature");
    }else if(op.index==8){
        disjoint({{a[0],4*p},{a[3],10000*16*2},{a[4],10000},{a[5],p}});
        require(op.grid==std::array<unsigned,3>{2,16,50} && a[1]==a[0]+1024 &&
                a[2]==a[0]+2048 && a[6]==a[5] && a[7]==100 && a[8]==a[0]+3072,
                "MSA gate offsets");
        constexpr std::array<U,21> tail{
            204800,32,2048,204800,32,2048,204800,32,2048,
            1600,16,100,51200,32,512,0,0,0x3e8293eeu,100,0,0};
        require(std::equal(tail.begin(),tail.end(),a.begin()+9),"MSA gate strides");
    }else{
        const bool m=op.index==5 || op.index==6, flat=op.index==6 || op.index==9;
        const U rows=m?128000:10000, width=m?128:512;
        const U bytes=rows*width*2, affine=(op.index==7?4:2)*width;
        disjoint({{a[0],bytes},{a[1],affine},{a[2],affine},{a[3],bytes}});
        require(op.grid==std::array<unsigned,3>{m?8000u:1250u,1,1} && a[3]==a[4] &&
                a[5]==rows && a[6]==(flat?rows:100) && a[7]==width &&
                a[8]==std::bit_cast<unsigned>(1e-5f) && a[9]==(flat?0:100*width) &&
                a[10]==width && a[11]==width && !a[12] && !a[13],"MSA row signature");
    }
}
} // launch
} // a88
