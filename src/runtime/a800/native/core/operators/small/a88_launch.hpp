#include "geometry.hpp"
#pragma once
// Small MSA: C128 row signatures depend on the actual sampled extent.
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
    if(id==104){
        // The common unaligned rows/unaligned N2 image (also used by A104).
        static const Image tail{104,"_row_ln_kernel","154982f5f413412fba309f2f5655fe982046623f390738a07a07582aa370cdd0",40752,64,256,{{0,8},{8,8},{16,8},{24,8},{32,8},{40,4},{44,4},{48,4},{52,4},{56,4},{60,4},{64,4},{72,8},{80,8}}};
        return tail;
    }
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

// Small SM80 only. Use exact stock operations locally wherever the
// shipped pair ABI (especially #8 and #13) cannot represent these sizes.
inline bool local_pair(unsigned n){
    require(ode_request::compact_span(n),"compact residue width");
    return n<=64 || n%4!=0 || n%16==0;
}
struct Sample {
    const unsigned n,depth,rows;
    Sample(unsigned tokens,unsigned count):n(tokens),depth(count),rows(n*depth){
        (void)local_pair(n);
        require(n>4 && depth>=1 && depth<=1280,"small sampled extent");
    }
    bool local()const{return rows<65536;}
    bool tail()const{return !local() && rows%16!=0;}
    unsigned launches()const{return (local()?0u:12u)+(local_pair(n)?0u:24u);}
    unsigned image(unsigned role)const {
        require(role==5 || role==6,"compact row role");
        return tail()?104u:(n%16==0?6u:role);
    }
};

inline void validate(const Invocation& op,unsigned ordinal,const Sample* sample=nullptr){
    const unsigned role=sequence[ordinal%sequence.size()];
    const bool msa=role==5 || role==6;
    // Only B97 reuses the C512 part without a sample. No C128 launch can.
    require(ordinal<360 && (!sample || sample->n==unsigned(ode_request::active().n)) &&
            (!msa || (sample && !sample->local())),"MSA command domain");
    require(msa || !local_pair(ode_request::active().n),"unsupported small pair image");
    require(op.index==(msa?sample->image(role):role),"MSA command order");
    const auto& meta=member(op.index);
    const auto& a=op.args;
    require(a.size()==meta.slots.size() && op.threads==meta.threads && op.smem==meta.shared,"MSA ABI");
    for(unsigned j=0;j<a.size();++j){
        auto bytes=meta.slots[j].bytes;
        require(bytes==8 || (bytes==4 && a[j]<=UINT32_MAX),"MSA scalar width");
    }
    const unsigned n=ode_request::active().n, m2=n*n;
    const U p=U(m2)*1024;
    if(op.index==2){
        disjoint({{a[0],p},{a[1],4096*512*2},{a[2],4*p}});
        require(op.grid==std::array<unsigned,3>{128,(m2+511)/512,1} &&
                a[3]==m2 && a[4]==0 && a[5]==0,"MSA PT signature");
    }else if(op.index==8){
        disjoint({{a[0],4*p},{a[3],m2*16*2},{a[4],m2},{a[5],p}});
        require(op.grid==std::array<unsigned,3>{(n+63)/64,16,n/2} && a[1]==a[0]+1024 &&
                a[2]==a[0]+2048 && a[6]==a[5] && a[7]==n && a[8]==a[0]+3072,
                "MSA gate offsets");
        const std::array<U,21> tail{
            n*2048,32,2048,n*2048,32,2048,n*2048,32,2048,
            n*16,16,n,n*512,32,512,0,0,0x3e8293eeu,n,0,0};
        require(std::equal(tail.begin(),tail.end(),a.begin()+9),"MSA gate strides");
    }else{
        const bool flat=role==6 || role==9;
        const U rows=msa?sample->rows:m2, width=msa?128:512, bm=msa?16:8;
        const U bytes=rows*width*2, affine=(op.index==7?4:2)*width;
        disjoint({{a[0],bytes},{a[1],affine},{a[2],affine},{a[3],bytes}});
        require(op.grid==std::array<unsigned,3>{unsigned((rows+bm-1)/bm),1,1} && a[3]==a[4] &&
                a[5]==rows && a[6]==(flat?rows:n) && a[7]==width &&
                a[8]==std::bit_cast<unsigned>(1e-5f) && a[9]==(flat?0:n*width) &&
                a[10]==width && a[11]==width && !a[12] && !a[13],"MSA row signature");
    }
}
// Count only successful image submissions as launches. Include the three
// optional ATen normalizations per block in the same ordered logical stream.
struct Progress {
    const Sample sample;
    unsigned commands=0,aten=0,local_pairs=0;
    explicit Progress(unsigned n,unsigned depth):sample(n,depth){}
    void check(const Invocation& op)const{validate(op,commands+aten+6*local_pairs,&sample);}
    void check_local(unsigned role)const{
        unsigned i=commands+aten+6*local_pairs;
        require(sample.local() && i<360 && (role==5 || role==6) &&
                sequence[i%sequence.size()]==role,"MSA local row order");
    }
    void check_pair()const{
        const unsigned ordinal=commands+aten+6*local_pairs;
        require(local_pair(sample.n) && ordinal<360 && ordinal%9==3,"MSA pair order");
    }
    bool complete(unsigned passes)const{
        return passes<=10 && commands==passes*sample.launches() && aten==passes*(sample.local()?12u:0u)
            && local_pairs==passes*(local_pair(sample.n)?4u:0u);
    }
};
} // launch
} // a88
