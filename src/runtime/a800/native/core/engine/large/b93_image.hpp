#pragma once
#include <a84_pt.hpp>
#include <string_view>
// CAP24 SM80 recipes #21, #40 and aligned #120. W references: ops/row_layer_norm.py, p1_jit_recipes.py.
namespace b93 {
using a84::U;
using a84::Invocation;
struct Image { unsigned id,bytes,threads,smem; const char* name; const char* sha; std::string_view types; };
inline constexpr Image bank[]={
 {21,63536,64,512,"_row_ln_kernel","10a708c9409e3c51f33f1f7e1fddcea3c892a5bd5ebdf517b162584c5e78b8bb","pppppiiifiiipp"},
 {40,72368,64,64,"_row_ln_kernel","6d3e1dd95c0b3df09c56881ecd8f99b4d6468a52905dc21df84fa6407115ba9a","pppppiiifiiipp"},
 {120,71472,64,64,"_row_ln_kernel","4ac6123bb3f6bb4453aa8396fe1d11a484629b80ddb535d237e142d325c90069","pppppiiifiiipp"}
};
inline constexpr U min_rows=65536;
inline U tile_rows(U n){
    if(!n || n>4096)throw std::invalid_argument("B93 pair extent");
    if(n*n*2048<=(U(1)<<30))return n;
    return ((U(256)<<20)/(n*2048))/8*8;
}
inline Invocation row_call(U x,U w,U out,U rows,U n2,bool pair){
    const U c=pair?512:256;
    // Preserve the exact JIT divisibility class (including the negative attrs).
    if(rows<min_rows || rows>U(INT32_MAX)/c ||
       (pair ? (n2<=1 || n2>4096 || rows%n2 || !(n2%16)) :
               (rows!=n2 || rows%4096 || rows>262144)))
        throw std::invalid_argument("B93 signature");
    const U plane=rows*c*2;
    std::array<U,3> p{x,w,out},sz{plane,c*2,plane};
    for(unsigned i=0;i<3;++i) {
        if(!p[i] || p[i]%16 || p[i]>UINT64_MAX-sz[i])
            throw std::invalid_argument("B93 row range");
        for(unsigned j=0;j<i;++j)
            if(p[i]<p[j]+sz[j] && p[j]<p[i]+sz[i])
                throw std::invalid_argument("B93 row alias");
    }
    const U bm=pair?8:16;
    return {pair?(rows%16?40u:120u):21u,64,pair?64u:512u,{unsigned((rows+bm-1)/bm),1,1},
            {x,w,out,out,out,rows,n2,c,std::bit_cast<unsigned>(1.e-5f),pair?n2*c:0,c,c,0,0}};
}
inline Invocation plan(U x,U w,U out,U rows){return row_call(x,w,out,rows,rows,false);}
inline void verify(const Invocation& op){
    const auto& a=op.args;
    if(a.size()!=14 || op!=row_call(a[0],a[1],a[3],a[5],a[6],(op.index==40 || op.index==120)))
        throw std::invalid_argument("B93 row ABI");
}
}
