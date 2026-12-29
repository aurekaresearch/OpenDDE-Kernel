#pragma once
#include "b109_launch.hpp"
#include "b111_launch.hpp"
namespace b115 {
using a84::U;
using a84::Invocation;
// Pure CPU geometry. No synthetic addresses from these preflights may be submitted.
constexpr U x=1ull<<34,w=2*x,b=3*x,y=4*x,u=5*x,v=6*x;
inline Invocation refiner(const b109::Plan& p,unsigned i){
    using enum b109::Role;
    auto k=p.step(i).role;
    if(k==pack)return p.make(i,k,{x,y});
    if(k==core || k==swi)return p.make(i,k,{x,w,y});
    if(k==out)return p.make(i,k,{x,w,b,y,u,v});
    return p.make(i,k,{x,w,b,y});
}
inline Invocation confidence(const b111::Plan& p,unsigned i){
    unsigned k=p.logical_slot(i);
    if(k==1 || k==5)return p.call(i,{x,w,p.span?x:b,y});
    if(k==3 || k==7)return p.call(i,{x,w,b,y,u,v});
    if(p.lane(i)==1)return p.call(i,{w,v});
    if(p.tiled(i))return p.call(i,{x,v,b,y});
    if(p.tm.guarded_confidence() && (k==9 || k==13))return p.call(i,{x,w,b,y});
    if(p.tm.guarded_confidence() && (k==10 || k==14))return p.call(i,{x,w,y});
    if(k==9 || k==13)return p.call(i,{x,y});
    if(k>=17 && k%2)return p.call(i,{x,w,y});
    return p.call(i,{x,w,b,y});
}
} // b115
