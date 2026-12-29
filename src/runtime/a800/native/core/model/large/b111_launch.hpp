#pragma once
// Large residue confidence only: span TM, uniform G4 TA, T9 PT.
#include "b114_plan.hpp"
#include "geometry.hpp"
namespace b111 {
using a84::Invocation;
using a84::U;
using a104::require;
struct Plan {
    const b114::Geo tm;
    const bool local_tiles;
    const unsigned groups,per_block,per_seed;
    const bool span;
    explicit Plan(unsigned n):tm(n),local_tiles(ode_request::local_confidence_tiles(n)),groups((n*tm.p+127)/128),
        per_block((local_tiles?15:17)+2*b114::ceildiv(tm.m,524288)+
                  (tm.split_confidence()?2+4*(tm.parts()-1):0)),per_seed(20*per_block),span(100*groups<=96*n*((n+127)/128)){
        require(!span || 2*groups>=tm.p*tm.p/128,
                "confidence span or specialization");
        require(U(tm.split_confidence()?tm.slab:n)*n*2048<=UINT32_MAX,"confidence gate extent");
    }
    // Device ordinals count CUBINs only. The local copies replace exactly
    // logical slots 9 and 13; normalizations, R2, projection, PT and APB stay.
    unsigned logical_slot(unsigned pos)const{
        require(pos<per_seed,"confidence ordinal");
        const unsigned k=pos%per_block;
        if(tm.split_confidence() && k>=8){
            const unsigned span=3+2*tm.parts();
            if(k>=8+2*span)return 16+k-(8+2*span);
            const unsigned j=(k-8)%span;
            return 8+4*((k-8)/span)+(!j?0:j+1==span?3:j==1||!(j%2)?1:2);
        }
        return local_tiles?k+unsigned(k>=9)+unsigned(k>=12):k;
    }
    // split_confidence implies n>1024, so 17<=t<=24; t==16 stays unsplit.
    // LN, bias, two calls per original band, O. Last band is R2 + gate.
    unsigned lane(unsigned pos)const{
        require(pos<per_seed,"confidence slot");
        const unsigned k=pos%per_block,d=3+2*tm.parts();
        return tm.split_confidence() && k>=8 && k<8+2*d ? (k-8)%d : 0;
    }
    bool tiled(unsigned pos)const{
        const auto j=lane(pos);
        return j>=2 && j<2*tm.parts()+2*unsigned(tm.wide_aligned());
    }
    unsigned batches(unsigned pos)const{
        if(!tm.split_confidence())return tm.n;
        const unsigned k=logical_slot(pos);
        require(k==9 || k==10 || k==13 || k==14,"confidence band position");
        unsigned j=lane(pos);
        require(j>=2,"not a confidence band");
        return tm.band((j-2)/2).second;
    }
    Invocation call(unsigned pos,std::initializer_list<U> operands)const{
        require(pos<per_seed,"confidence overflow");
        unsigned k=logical_slot(pos),n=tm.n,r=tm.m;
        const U bytes=U(r)*1024,pad=U(tm.p)*tm.p*1024;
        const U* a=operands.begin();
        auto len=[&](unsigned size){require(size==operands.size(),"confidence pointer count");};
        if(k<8){
            const unsigned j=k%4;
            len(j==3?6:4);
            if(j==1 && span){
                require(a[0]==a[2],"span no-mask pointer");
                tm.spans({{a[0],pad},{a[1],2048*1024},{a[3],2*pad}});
                return {groups%16?(n%16?4u:54u):(n%16?58u:57u),128,65536,{16,groups,1},
                        {a[0],a[1],a[2],a[3],n,tm.p/8,groups,0,0}};
            }
            auto v=tm.tm(j,operands);
            if(j==3)v.index=r%16?52:39;
            return v;
        }
        if(k<16){
            const bool end=k>=12;
            const U pitch=tm.t*64,tile=pitch*pitch*32;
            if(lane(pos)==1){len(2);return tm.tiled_pack(a[0],a[1]);}
            if(tiled(pos)){
                len(4);return tm.tiled_core(tm.half_rows(batches(pos),lane(pos)%2),a[0],a[1],a[2],a[3]);
            }
            if(tm.guarded_confidence() && k%4==1){
                len(4);return tm.guarded_core(batches(pos),a[0],a[1],a[2],a[3]);
            }
            if(tm.guarded_confidence() && k%4==2){
                len(3);return tm.guarded_gate(batches(pos),a[0],a[1],a[2]);
            }
            if(k%4==1){
                require(!local_tiles && tm.t%16,"confidence bias image signature");
                len(2);
                tm.spans({{a[0],U(r)*32},{a[1],tile}});
                return {n%16?0u:115u,128,0,{tm.t,tm.t,16},{a[0],a[1],n,tm.t,0,0}};
            }
            len(4);
            if(k%4==0){
                auto v=tm.row(512,false,r,a[0],a[1],a[2],a[3],true);
                if(end)std::swap(v.args[9],v.args[10]);
                return v;
            }
            if(k%4==2){
                tm.spans({{a[0],U(r)*4096},{a[1],tile},{a[2],r},{a[3],bytes}});
                const U q=a[0],stride=U(n)*2048;
                return {n%16?1u:116u,128,57344,{tm.t,2*n,4},
                    {q,q+1024,q+2048,a[1],a[2],a[3],a[3],n,q+3072,
                     stride,32,2048,stride,32,2048,stride,32,2048,pitch*pitch,pitch,n,
                     n*512,32,512,0,0,0x3e8293eeu,n,0,0}};
            }
            tm.spans({{a[0],bytes},{a[1],524288},{a[2],bytes},{a[3],bytes}});
            U s0=end?512:n*512,s1=end?n*512:512;
            return {r%16?111u:n%16?13u:117u,128,81920,{b114::ceildiv(r,64),2,1},
                {a[0],a[1],a[2],a[3],r,n,512,512,512,512,s0,s1,s0,s1,0,0}};
        }
        const bool flat=pos%per_block!=per_block-1;
        const unsigned rows=flat?std::min(524288u,r-((k-16)/2)*524288):r;
        if(flat && k%2){len(3);return tm.swi(rows,a[0],a[1],a[2]);}
        len(4);
        return tm.row(512,flat,rows,a[0],a[1],a[2],a[3]);
    }
    void check(const Invocation& v,unsigned pos)const{
        const auto& a=v.args;
        unsigned k=logical_slot(pos);
        require(a.size()>=6,"confidence args");
        auto expect=[&](){
            if(k==3||k==7)return call(pos,{a[0],a[1],a[2],a[3],a[4],a[5]});
            if(lane(pos)==1)return call(pos,{a[0],a[1]});
            if(tiled(pos))return call(pos,{a[0],a[3],a[4],a[5]});
            if(tm.guarded_confidence() && (k==9||k==13))return call(pos,{a[0],a[3],a[4],a[5]});
            if(tm.guarded_confidence() && (k==10||k==14)){
                require(a[1]>=3072,"guarded gate pointer");
                return call(pos,{a[0],a[1]-3072,a[2]});
            }
            if(k==9||k==13)return call(pos,{a[0],a[1]});
            if(k==10||k==14)return call(pos,{a[0],a[3],a[4],a[5]});
            if(k>=17 && k%2)return call(pos,{a[0],a[1],a[2]});
            return call(pos,{a[0],a[1],a[2],a[3]});
        };
        require(v==expect(),"confidence member signature");
    }
};
inline unsigned per_seed(unsigned n){return Plan(n).per_seed;}
inline void validate(const Invocation& v,unsigned n,unsigned pos){Plan(n).check(v,pos);}
}
