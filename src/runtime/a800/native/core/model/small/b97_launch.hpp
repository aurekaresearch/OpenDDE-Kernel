#include "geometry.hpp"
#pragma once
// CAP24 confidence only. Distinct from both the main graph and the MSA stack.
#include <a88_launch.hpp>
#include <b83_ta.hpp>
namespace b97 {
using a84::Invocation;
using a84::U;
using a88::launch::require;
inline constexpr std::array<unsigned,8> order{7,8,13,7,8,13,9,2};
inline const ta50::Image& member(unsigned i){
    if(i==13)return b83::descriptor(i).image;
    require(i==7||i==8||i==9||i==2,"B97 image");
    return a88::launch::member(i);
}
inline Invocation projection(U h,U w,U z,U y,bool end){
    const unsigned n=ode_request::active().n;
    U sx=end?512:n*512,sy=end?n*512:512;
    return {13,128,81920,{(n*n+63)/64,2,1},
            {h,w,z,y,n*n,n,512,512,512,512,sx,sy,sx,sy,0,0}};
}
inline void validate(const Invocation& op,unsigned ordinal){
    using namespace a88::launch;
    require(!a88::launch::local_pair(ode_request::active().n) && ordinal<160 && op.index==order[ordinal%8],"B97 order");
    const auto& m=b97::member(op.index);
    const auto& a=op.args;
    require(a.size()==m.slots.size(),"B97 slots");
    const U p=U(ode_request::active().n)*ode_request::active().n*1024;
    if(op.index==13){
        disjoint({{a[0],p},{a[1],524288},{a[2],p},{a[3],p}});
        require(op==projection(a[0],a[1],a[2],a[3],ordinal%8==5),"B97 projection");
    }else if(op.index==7){
        auto orig=op;
        if(ordinal%8==3)std::swap(orig.args[9],orig.args[10]);
        a88::launch::validate(orig,3);
    }else a88::launch::validate(op,op.index==8?4:op.index==9?7:8);
}
}
