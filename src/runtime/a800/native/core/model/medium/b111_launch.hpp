#pragma once
#include <geometry.hpp>
// Residue confidence only. Use A105 TM geometry but the RESIDUAL epilogue;
// B106 head-major and T9 ABIs but project to a residual in storage order.
#include <a105_tm.hpp>
#include <b106.hpp>
namespace b111 {
using a84::Invocation;
using a84::U;
using b66::need;
inline constexpr unsigned per_block=19,per_seed=20*per_block;
struct Plan {
    a105::Shape tm;
    unsigned groups;
    bool span;
    explicit Plan(unsigned n):tm(n),groups((n*tm.pitch+127)/128),
        span(100*groups<=96*n*((n+127)/128)){
        need(n>128 && (n<=512 || ode_request::bridge_pair(n)),"confidence row threshold");
        need(!span || (2*groups>=tm.pitch*tm.pitch/128),"wide signature");
        b106::sequence(n);
    }
    Invocation call(unsigned pos,std::initializer_list<U> operands)const{
        using b106::detail::separate;
        need(pos<per_seed,"confidence overflow");
        unsigned k=pos%per_block,n=tm.n,r=tm.rows;
        const U bytes=U(r)*1024,pad=U(tm.pitch)*tm.pitch*1024;
        const U* a=operands.begin();
        auto len=[&](unsigned size){need(size==operands.size(),"confidence pointer count");};
        if(k<8){
            const unsigned j=k%4;
            len(j==3?6:4);
            auto v=tm.call(j,operands);
            if(j==0)separate({{a[0],bytes},{a[1],2048},{a[2],2048},{a[3],pad}});
            if(j==1){
                if(span){
                    need(a[0]==a[2],"span no-mask pointer");
                    separate({{a[0],pad},{a[1],2048*1024},{a[3],2*pad}});
                    v.index=groups%16?(n%16?4:54):(n%16?58:57);v.smem=65536;v.grid[1]=groups;v.args[6]=groups;
                }else separate({{a[0],pad},{a[1],2048*1024},{a[2],bytes},{a[3],2*pad}});
            }
            if(j==2)separate({{a[0],pad},{a[1],2048},{a[2],2048},{a[3],pad}});
            if(j==3){
                separate({{a[0],pad},{a[1],pad},{a[2],bytes},{a[3],524288},{a[4],524288},{a[5],bytes}});
                v.index=r%16?52:39;
            }
            return v;
        }
        if(k<16){
            bool end=k>=12;
            if(n%2 && k%4==1){len(4);return b106::detail::guarded_core(n,a[0],a[1],a[2],a[3]);}
            if(n%2 && k%4==2){len(3);return b106::detail::apply_gate(n,a[0],a[1],a[2]);}
            if(k%4==1){len(2);return b106::detail::pack(n,a[0],a[1]);}
            len(4);
            if(k%4==0){
                auto v=b106::detail::norm(n,false,a[0],a[1],a[2],a[3]);
                if(end)std::swap(v.args[9],v.args[10]);
                return v;
            }
            if(k%4==2)return b106::detail::gate(n,a[0],a[1],a[2],a[3]);
            separate({{a[0],bytes},{a[1],524288},{a[2],bytes},{a[3],bytes}});
            U s0=end?512:n*512,s1=end?n*512:512;
            return {r%16?111u:n%16?13u:117u,128,81920,{tm.blocks,2,1},
                {a[0],a[1],a[2],a[3],r,n,512,512,512,512,s0,s1,s0,s1,0,0}};
        }
        if(k==17){len(3);return b106::detail::swi(n,a[0],a[1],a[2]);}
        len(4);
        auto v=b106::detail::norm(n,true,a[0],a[1],a[2],a[3]);
        if(k==18){v.index=r%16?19:n%16?32:9;v.args[6]=n;v.args[9]=n*512;}
        return v;
    }
    void check(const Invocation& v,unsigned pos)const{
        const auto& a=v.args;
        unsigned k=pos%per_block;
        need(a.size()>=6,"confidence args");
        auto expect=[&](){
            if(k==3||k==7)return call(pos,{a[0],a[1],a[2],a[3],a[4],a[5]});
            if(tm.n%2 && (k==9||k==13))return call(pos,{a[0],a[3],a[4],a[5]});
            if(tm.n%2 && (k==10||k==14)){
                need(a[1]>=3072,"confidence gate offset");
                return call(pos,{a[0],a[1]-3072,a[2]});
            }
            if(k==9||k==13)return call(pos,{a[0],a[1]});
            if(k==10||k==14)return call(pos,{a[0],a[3],a[4],a[5]});
            if(k==17)return call(pos,{a[0],a[1],a[2]});
            return call(pos,{a[0],a[1],a[2],a[3]});
        };
        need(v==expect(),"confidence member signature");
    }
};
inline void validate(const Invocation& v,unsigned n,unsigned pos){Plan(n).check(v,pos);}
}
