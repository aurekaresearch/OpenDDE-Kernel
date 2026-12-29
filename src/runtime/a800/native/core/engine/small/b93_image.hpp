#include "geometry.hpp"
#pragma once
#include <a84_pt.hpp>
#include <string_view>
// CAP24 SM80 recipe #21. W references: ops/row_layer_norm.py, p1_jit_recipes.py.
namespace b93 {
using a84::U;
using a84::Invocation;
struct Image { unsigned id,bytes,threads,smem; const char* name; const char* sha; std::string_view types; };
inline constexpr Image bank[]={
 {21,63536,64,512,"_row_ln_kernel","10a708c9409e3c51f33f1f7e1fddcea3c892a5bd5ebdf517b162584c5e78b8bb","pppppiiifiiipp"}
};
inline Invocation plan(U x,U w,U out) {
    const unsigned rows=ode_request::active().windows()*4096;
    const U plane=U(rows)*256*2;
    std::array<U,3> p{x,w,out},sz{plane,512,plane};
    for(unsigned i=0;i<3;++i) {
        if(!p[i] || p[i]%16 || p[i]>UINT64_MAX-sz[i])
            throw std::invalid_argument("B93 row range");
        for(unsigned j=0;j<i;++j)
            if(p[i]<p[j]+sz[j] && p[j]<p[i]+sz[i])
                throw std::invalid_argument("B93 row alias");
    }
    return {21,64,512,{rows/16,1,1},
            {x,w,out,out,out,rows,rows,256,std::bit_cast<unsigned>(1.e-5f),0,256,256,0,0}};
}
inline void verify(const Invocation& op){
    if(op.args.size()!=14 || op!=plan(op.args[0],op.args[1],op.args[3]))
        throw std::invalid_argument("B93 row ABI");
}
}
