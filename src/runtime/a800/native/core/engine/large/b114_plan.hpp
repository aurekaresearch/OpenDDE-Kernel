#include "geometry.hpp"
#pragma once
// B114: specialized for a preflighted large CAP24 SM80 cycle, one owner/stream.
// A39 ABI. No driver discovery, allocator policy, contended or alternate routes.
#include "a104_rows.hpp"
#include "ta_launch.hpp"
#include <cmath>
namespace b114 {
using a104::require;
using a84::Invocation;
using a84::U;
constexpr unsigned ceildiv(unsigned a,unsigned b){return a/b+unsigned(a%b!=0);}
struct Geo {
    unsigned n,m,p,t,chunk,slab;
    explicit Geo(unsigned tokens):n(tokens){
        require(n>0 && ode_request::residue_capacity(n) && U(n)*n*4096>(2ull<<30),"outside large full-replay domain");
        m=n*n; p=ceildiv(n,16)*16; t=ceildiv(n,64);
        chunk=n<=948?512:(n<=1341?256:128); // stock config thresholds
        slab=std::min(unsigned((2ull<<30)/(U(n)*4096)),n/4)/64*64;
        // Paired confidence tiles need at least 64 rows in each outer band.
        // Use a smaller aligned divisor only when the original tail is too short.
        if(wide_aligned() && slab && n%slab && n%slab<64){
            for(unsigned b=slab-64;b>=64;b-=64)
                if(n%b==0 || n%b>=64){ slab=b; break; }
        }
        require(slab && slab<n && U(slab)*n*4096<=(2ull<<30) && U(t)*t*4096*32<=(256ull<<20)
                && U(p)*p*512<=INT32_MAX && U(2)*chunk*n*n<=INT32_MAX,
                "large index overflow");
        if(n%4)require(U(slab)*n*2048<=INT32_MAX && slab>=32,
                        "auxiliary nonaligned geometry");
        // B49 omits pitch/8 from specialization (bit 5). Tile count is specialized.
        require(ceildiv(n,128)%16!=0,"missing projection specialization");
        for(unsigned limit:{262144u,524288u})
            require(m%limit==0 || m%limit>1,"PT singleton needs a distinct scalar signature");
    }
    // Count device invocations independently of Schedule::commands. Below
    // 65536 rows the alignment LN goes through ATen, outside this list.
    void verify_count(unsigned depth, size_t actual)const{
        require(depth>=1 && depth<=1280,"alignment depth");
        const unsigned flat=n*depth;
        const unsigned transition=flat/262144 + (flat%262144>=65536);
        const unsigned rows=1 + 2*(flat>=65536) + transition;
        const unsigned templates=11 + 2*ceildiv(m,262144);
        const unsigned triangle=10 + 2*(guarded()?1+unsigned(tiled_msa())+2*ceildiv(n,slab):2+ceildiv(n,slab));
        const unsigned pair_transition=2*ceildiv(m,524288);
        require(actual==templates+4*(rows+triangle+pair_transition),
                "incomplete large auxiliary plan");
    }
    template<class F> void slices(unsigned total,unsigned span,F&& f)const{
        for(unsigned i=0;i<total;i+=span)f(i,std::min(span,total-i));
    }
    void spans(std::initializer_list<std::pair<U,U>> list)const{
        for(auto q=list.begin();q!=list.end();++q){
            auto [a,len]=*q;
            require(a && a%16==0 && len && a<=UINT64_MAX-len,"invalid operand");
            for(auto x=list.begin();x!=q;++x)
                require(x->first+x->second<=a || a+len<=x->first,"aliased operand");
        }
    }
    Invocation row(unsigned c,bool flat,unsigned r,U x,U w,U b,U y,bool ta=false)const{
        require((c==64 || c==512) && (!ta || (c==512 && !flat)) && r>1 &&
                (flat ? r<=(c==64?262144:524288) : r==m),"invalid normalization");
        const unsigned n2=flat?r:n,bm=c==64?16:8;
        require(!flat || r==(c==64?262144u:524288u) || r==m%(c==64?262144u:524288u),
                "normalization slice");
        const unsigned id=r%16?(c==64?105u:ta?18u:19u):c==64?(n2%16?33:34):ta?(n2%16?7:51):(n2%16?32:9);
        const U width=U(c)*(ta?4:2);
        spans({{x,U(r)*c*2},{w,width},{b,width},{y,U(r)*c*2}});
        return {id,64,ta?2048u:c==64?128u:64u,{ceildiv(r,bm),1,1},
                {x,w,b,y,y,r,n2,c,std::bit_cast<unsigned>(1.e-5f),flat?0:n*c,c,c,0,0}};
    }
    // Odd NUM_BATCH needs a predicate for the second row in the last R2 pair.
    // Packed layout for this branch is Q,K,V,G (not direct61 head-block KVQG).
    bool guarded()const{return n%2!=0;}
    // The old aligned family keeps its existing full gate. New negative ROW
    // inputs must never rely on a full-plane signed QKVG element offset.
    bool wide_aligned()const{return !(n%4) && U(m)*2048>UINT32_MAX;}
    bool split_confidence()const{return (n%4 && U(m)*2048>INT32_MAX) || wide_aligned();}
    bool guarded_confidence()const{return guarded() || split_confidence();}
    unsigned parts()const{return ceildiv(n,slab);}
    std::pair<unsigned,unsigned> band(unsigned i)const{
        require(i<parts(),"auxiliary band ordinal");
        unsigned first=i*slab,count=std::min(slab,n-first);
        if(n%slab==1){
            // One batch would be constexpr. Borrow 16 real outer rows to
            // preserve mask alignment for any n, never pad or repeat a query.
            if(i+2==parts())count-=16;
            if(i+1==parts()){first-=16;count+=16;}
        }
        require(first%16==0 && count>1 && count<=slab && first+count<=n,"auxiliary band");
        return {first,count};
    }
    template<class F>void bands(F&& f)const{
        for(unsigned i=0;i<parts();++i){auto [first,count]=band(i);f(first,count);}
    }
    U guarded_span(unsigned batch)const{
        const bool full=batch==n && !split_confidence();
        bool valid=full;
        if(!full)for(unsigned i=0;i<parts();++i)valid=valid || batch==band(i).second;
        require(guarded_confidence() && batch>1 && valid &&
                U(batch)*n*2048<=INT32_MAX,"guarded extent");
        return U(batch)*n;
    }
    // #0 requires a non-aligned page count. Keep the old plan at t%16==0.
    bool tiled_msa()const{return guarded() && t%16;}
    // Already-projected Q,K,V,G, all-ones only. Keep the final slab on
    // predicated R2. No changes to GEMM extent, K, page or operand precision.
    Invocation tiled_pack(U bias,U tile)const{
        require(guarded_confidence() && t%16,"bias tile attributes");
        spans({{bias,U(m)*32},{tile,U(t)*t*4096*32}});
        return {n%16?0u:115u,128,0,{t,t,16},{bias,tile,n,t,0,0}};
    }
    // #116 requires a 16-aligned count. #1 consumes an even but
    // non-16-aligned count. Split along independent batches only.
    unsigned half_rows(unsigned rows,unsigned part)const{
        if(wide_aligned()){
            require(rows>=64 && rows%4==0 && part<2,"even band");
            unsigned left=rows/32*16;
            if(n%16){
                left+=2;
                if((rows-left)%16==0)left+=2;
            }
            return part?rows-left:left;
        }
        require(rows>=32 && !(rows%16) && part<2,"complete slab");
        return part?rows/2+2:rows/2-2;
    }
    Invocation tiled_core(unsigned rows,U q,U tiled,U mask,U out)const{
        require(guarded_confidence() && t%16 && rows>1 && bool(rows%16)==bool(n%16) && !(rows%2)
             && rows<=slab && U(rows)*n*2048<=INT32_MAX,"G4 complete pairs");
        const U pitch=t*64,count=U(rows)*n,stride=U(n)*2048;
        // Only first 64 implicit true bytes are read. Never for a user mask.
        spans({{q,count*4096},{tiled,pitch*pitch*32},{mask,64},{out,count*1024}});
        return {n%16?1u:116u,128,57344,{t,2*rows,4},
                {q,q+1024,q+2048,tiled,mask,out,out,n,q+3072,
                 stride,32,2048,stride,32,2048,stride,32,2048,pitch*pitch,pitch,n,
                 n*512,32,512,0,0,0x3e8293eeu,rows,0,0}};
    }
    template<class F> void paired(unsigned first,unsigned rows,U q,U tiled,U mask,U out,F emit)const{
        require(first%slab==0 && (first/slab+1<parts() || wide_aligned()) &&
                band(first/slab)==std::pair<unsigned,unsigned>{first,rows},"nonfinal band");
        const U count=guarded_span(rows);
        spans({{q,count*4096},{tiled,U(t)*t*4096*32},{mask,count},{out,count*1024}});
        const U offset=U(half_rows(rows,0))*n;
        // #1 is specialized for a non-16-multiple n_rows and complete
        // pairs. A full slab needs two disjoint even subranges, not padding.
        emit(tiled_core(half_rows(rows,0),q,tiled,mask,out));
        emit(tiled_core(half_rows(rows,1),q+offset*4096,tiled,mask,out+offset*1024));
    }
    Invocation guarded_core(unsigned batch,U q,U bias,U mask,U raw)const{
        const U count=guarded_span(batch),s=U(n)*2048;
        spans({{q,count*4096},{bias,U(m)*32},{mask,count},{raw,count*1024}});
        return {batch%16?110u:109u,128,49152,{t,16,ceildiv(batch,2)},
                {q,q+1024,q+2048,bias,mask,raw,raw,n,s,32,2048,s,32,2048,s,32,2048,
                 m,n,n,n*512,32,512,0,0,0x3e8293eeu,batch,0,0}};
    }
    Invocation guarded_gate(unsigned batch,U raw,U q,U dst)const{
        const U count=guarded_span(batch);
        spans({{raw,count*1024},{q,count*4096},{dst,count*1024}});
        return {12,128,0,{ceildiv(unsigned(count),2),1,1},
                {raw,q+3072,dst,count*512,512,2048,512,0,0}};
    }

    Invocation pack(U bias,U tiled)const{
        require(!guarded(),"direct pack on guarded path");
        spans({{bias,U(m)*32},{tiled,U(t)*t*4096*32}});
        return {41u+unsigned(n%16==0)+2*unsigned(t%16==0),128,16384,{t,t,16},{bias,tiled,n,t,0,0}};
    }
    Invocation gate(unsigned first,U mat,U tile,U out)const{
        require(!guarded() && first<n && first%slab==0,"wrong KVQG start");
        const unsigned r=std::min(slab,n-first);
        spans({{mat,U(r)*n*4096},{tile,U(t)*t*4096*32},{out,U(r)*n*1024}});
        const double scale=(1.0/std::sqrt(32.0))*1.4426950408889634;
        // Static shared memory belongs to ELF; set launch dynamic bytes to zero.
        return {61,128,0,{t,4*r,4},{mat,tile,out,n,t,std::bit_cast<U>(scale)}};
    }
    Invocation swi(unsigned r,U x,U ab,U h)const{
        require(r>1 && r<=524288 && (r==524288 || r==m%524288),"PT rows");
        spans({{x,U(r)*1024},{ab,4096*1024},{h,U(r)*4096}});
        return {r%16?53u:2u,128,65536,{128,ceildiv(r,512),1},{x,ab,h,r,0,0}};
    }
    Invocation tm(unsigned step,std::initializer_list<U> addresses)const{
        require(step<4 && addresses.size()==(step==3?6u:4u),"TM arity");
        Invocation op{0,0,0,{1,1,1},addresses};
        const U a=U(p)*p*1024,e=U(m)*1024;
        const auto& v=op.args;
        constexpr unsigned eps=std::bit_cast<unsigned>(1.e-5f);
        const unsigned blocks=ceildiv(m,64),kt=ceildiv(n,128);
        switch(step){
        case 0:
            spans({{v[0],e},{v[1],2048},{v[2],2048},{v[3],a}});
            return {m%16?14u:35u,256,2048,{blocks,1,1},{v[0],v[1],v[2],v[3],m,512,eps,0,0}};
        case 1:
            spans({{v[0],a},{v[1],2048*1024},{v[2],e},{v[3],2*a}});
            return {n%16?15u:56u,128,32768,{16,n*kt,1},{v[0],v[1],v[2],v[3],n,p/8,kt,0,0}};
        case 2:
            spans({{v[0],a},{v[1],2048},{v[2],2048},{v[3],a}});
            return {t%16?(n%16?16u:55u):(n%16?59u:60u),256,32768,{n*t,1,1},
                    {v[0],v[1],v[2],v[3],n,p,512,t,eps,0,0}};
        default:
            spans({{v[0],a},{v[1],a},{v[2],e},{v[3],512*1024},{v[4],512*1024},{v[5],e}});
            return {m%16?17u:36u,128,49152,{4,blocks,1},{v[0],v[1],v[2],v[3],v[4],v[5],m,0,0}};
        }
    }
};
} // b114
