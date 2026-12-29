#pragma once
// Project-owned normalization calls for the alignment stack only.
// The flattening boundary matters for both GEMM shapes and Triton signatures.
#include "a84_pt.hpp"
#include <algorithm>
namespace a104 {
using a84::U;
using a84::Invocation;
inline void require(bool ok,const char* why){if(!ok)throw std::invalid_argument(why);}
enum class Step { Alignment,Pair,Transition,Outer };
struct Row {
    Step step;
    unsigned first,rows,n2,c;
    bool flat()const{return step==Step::Transition;}
    unsigned image()const{
        if(rows<(1u<<16) && !(step==Step::Pair && n2>128 && n2<256 && rows==n2*n2))return 0; // direct ATen normalization
        if(c==128){
            if(rows%16)return 104;
            return n2%16?5:6;
        }
        if(n2%16==0)return 9;
        return rows%16?19:32;
    }
    unsigned grid()const{const unsigned bm=c==128?16:8;return (rows+bm-1)/bm;}
    unsigned shared()const{return c==128?256:64;}
    Invocation invoke(U x,U weight,U bias,U y)const{
        require(image() && rows && n2 && rows%n2==0 && (c==128 || c==512),"row launch domain");
        require(flat() ? (rows==n2 && c==128) : first==0,"row rank");
        U size=U(rows)*c*2;
        std::array<U,4> ptr{x,weight,bias,y},len{size,c*2,c*2,size};
        for(size_t i=0;i<ptr.size();++i){
            require(ptr[i] && !(ptr[i]%16) && ptr[i]<=UINT64_MAX-len[i],"row pointer");
            for(size_t j=0;j<i;++j)require(ptr[i]+len[i]<=ptr[j] || ptr[j]+len[j]<=ptr[i],"overlap");
        }
        return {image(),64,shared(),{grid(),1,1},{x,weight,bias,y,y,rows,n2,c,
            std::bit_cast<unsigned>(1e-5f),flat()?0:n2*c,c,c,0,0}};
    }
};
inline std::vector<Row> plan(unsigned n,unsigned depth){
    require(n>=2 && n<=2147483647u/512/n && depth>=1 && depth<=1280,"alignment dimensions");
    unsigned m=n*depth;
    std::vector<Row> ops{{Step::Alignment,0,m,n,128},{Step::Pair,0,n*n,n,512}};
    constexpr unsigned cap=262144;
    for(unsigned first=0;first<m;first+=cap){
        auto rows=std::min(cap,m-first);
        ops.push_back({Step::Transition,first,rows,rows,128});
    }
    ops.push_back({Step::Outer,0,m,n,128});
    return ops;
}
} // namespace a104
