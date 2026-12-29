#ifdef COMPACT22
#include "geometry.hpp"
#endif
#pragma once
// This adapter is deliberately private to the prepared A72 pair loop. No auxiliary TA.
#include "pair_launch.hpp"
#include <bit>
#include <cmath>
#include <cstdlib>
#include <cstdio>
#include <fstream>
#include <limits>
#include <stdexcept>
#include <string_view>
namespace f116 {
using ta50::Step;
using ta50::Argument;
using b48::U;
using Grid=std::array<unsigned,3>;
inline void need(bool x,const char* msg){if(!x)throw std::invalid_argument(msg);}
struct Pair {
    U raw,tile,mat,out;
    unsigned n,nt;
    U scale;
};
inline void disjoint(const Pair& p,U flags){
    const U m=U(p.n)*p.n;
    need(!flags,"strict attention has no retry buffer");
    const U addr[]={p.raw,p.tile,p.mat,p.out};
    const U size[]={32*m,32ull*p.nt*p.nt*4096,4096*m,1024*m};
    for(unsigned i=0;i<4;++i){
        need(addr[i] && addr[i]%16==0 && addr[i]<=std::numeric_limits<U>::max()-size[i],"F116 span");
        for(unsigned j=0;j<i;++j)
            need(addr[i]+size[i]<=addr[j] || addr[j]+size[j]<=addr[i],"F116 overlap");
    }
}
inline Pair decode(const Step& pack,const Step& core,unsigned n,unsigned direction,U flags){
    need(direction<2 && (
#ifdef COMPACT22
            ode_request::compact_span(n)
#else
            n>128
#endif
            ) && n && n<=2147483647u/512/n,"F116 geometry");
    unsigned t=(n+63)/64;
    need(pack.kind==Step::kernel && core.kind==Step::kernel && core.index==61 &&
         pack.index==41u+(n%16==0)+2*(t%16==0) && pack.shape==Grid{t,t,16} && core.shape==Grid{t,n*4,4}
         && pack.name==(direction?"ta.end.biasTile":"ta.start.biasTile")
         && core.name==(direction?"ta.end.attention":"ta.start.attention"),"F116 route");
    const auto& a=pack.args;const auto& b=core.args;
    need(a.size()==6 && b.size()==6,"F116 args");
    auto eq=[](const Argument& arg,Argument::Type type,U val){return arg.type==type && arg.bits==val;};
    for(auto i:{0,1})need(a[i].type==Argument::ptr,"F116 pack pointers");
    for(auto i:{0,1,2})need(b[i].type==Argument::ptr,"F116 core pointers");
    need(eq(a[2],Argument::i32,n) && eq(a[3],Argument::i32,t) &&
         eq(a[4],Argument::ptr,0) && eq(a[5],Argument::ptr,0) &&
         a[1].bits==b[1].bits && eq(b[3],Argument::i32,n) && eq(b[4],Argument::i32,t) &&
         eq(b[5],Argument::f64,std::bit_cast<U>((1.0/std::sqrt(32.0))*1.4426950408889634)),"F116 constants");
    Pair p{a[0].bits,a[1].bits,b[0].bits,b[2].bits,n,t,b[5].bits};
    disjoint(p,flags);
    return p;
}
struct Plan {
    std::array<size_t,2> at{};
    // Called once after configure; no edits to the relocation table or command vector.
    explicit Plan(const pair52::Commands& stream){
        unsigned k=0;
        for(size_t i=0;i<stream.size();++i){
            auto s=std::get_if<Step>(&stream[i].payload);
            if(!s || s->kind!=Step::kernel)continue;
            if(s->index==61)need(k && i==at[k-1]+1,"F116 unpaired direct61");
            if(s->index<41 || s->index>44)continue;
            need(k<2 && i+1<stream.size() && stream[i+1].op==stream[i].op+1,"F116 pair order");
            auto core=std::get_if<Step>(&stream[i+1].payload);
            need(core && core->kind==Step::kernel && core->index==61,"F116 adjacency");
            at[k++]=i;
        }
        need(k==2,"F116 directions");
    }
    Pair get(const pair52::Commands& stream,unsigned n,unsigned d,U flags)const{
        const auto i=at.at(d);
        return decode(std::get<Step>(stream.at(i).payload),std::get<Step>(stream.at(i+1).payload),n,d,flags);
    }
};
}
