#include "geometry.hpp"
#pragma once
// CAP24 SM80, 7770 rows (5 x 1554). Zero-based image IDs. Static dimensions
// are not arguments. Two hidden scratch slots are null for every image.
#include <a84_pt.hpp>
#include <string_view>
namespace b94 {
using a84::U;
using a84::Invocation;
struct Image {unsigned id,bytes,threads,smem; const char* name; const char* sha; std::string_view types;};
inline constexpr Image bank[]={
    {27,12224,128,16,"_layernorm_cast_kernel","7a360cafc2bdcd5cfb58d241a298bb949ea2ac32d800ed0ac6bc98a8e32b4f38","ppppfiipp"},
    {28,20288,128,16,"_adaln_kernel","e81047209cdd0a86c8728161ca925c0247c5271b8807892de5b546f558e311b1","pppfiiipp"},
    {29,11496,128,0,"_gated_kernel","d3d1270af4746cdf3f6085a2136648be20986256c96b84e2bc9076b77381502a","pppiiiipp"},
    {30,16864,128,4096,"_gate_residual_kernel","312458af6af7c844601121cb402c3c1a29ee3e17aef9d3bf619925de07a1fff5","ppppiiiiipp"},
    {31,11752,128,0,"_swiglu_kernel","97a9d915c3c2ade68b3a99a8ea4fab7fc6c618a0bfb742b53f7a6c32c646a73c","ppiiipp"},
};
inline Invocation plan(unsigned id,U x,U y,U out,U residual=0){
    const U n=5*ode_request::active().m, c=768, h=1536, e=n*c, eps=std::bit_cast<unsigned>(1e-5f);
    using V=std::vector<U>;
    V a,bytes;
    unsigned grid=unsigned(n);
    switch(id){
    case 27: a={x,y,x,out,eps,512,512};bytes={n*512*4,512*4,n*512*2};break;
    case 28: a={x,y,out,eps,c,h,c};bytes={e*4,e*4,e*2};break;
    case 29: grid=unsigned((e+1023)/1024);a={x,y,out,e,c,4*c,c};bytes={e*2,((n-1)*4*c+c)*2,e*2};break;
    case 30: grid=unsigned((e+1023)/1024);a={x,y,residual,out,e,h,c,c,c};bytes={((n-1)*h+c)*2,e*2,e*4,e*4};break;
    case 31: grid=unsigned((n*h+1023)/1024);a={x,out,n*h,2*h,h};bytes={e*8,0,e*4};break;
    default:throw std::invalid_argument("B94 member");
    }
    const U ptr[]={x,y,out,residual};
    if((id!=30 && residual) || (id==31 && y))throw std::invalid_argument("B94 extra pointer");
    for(unsigned i=0;i<bytes.size();++i)if(bytes[i]){
        if(!ptr[i] || ptr[i]%16 || ptr[i]>UINT64_MAX-bytes[i])
            throw std::invalid_argument("B94 row range");
        for(unsigned j=0;j<i;++j)
            if(bytes[j] && ptr[i]<ptr[j]+bytes[j] && ptr[j]<ptr[i]+bytes[i])
                throw std::invalid_argument("B94 operand overlap");
    }
    const auto& image=bank[id-27];
    a.insert(a.end(),{0,0});
    return {id,image.threads,image.smem,{grid,1,1},std::move(a)};
}
inline void verify(const Invocation& op){
    auto i=op.index;const auto& a=op.args;
    if(i<27 || i>31 || a.size()!=bank[i-27].types.size() ||
       op!=plan(i,a[0],i==31?0:a[1],a[(i==27||i==30)?3:i==31?1:2],i==30?a[2]:0))
        throw std::invalid_argument("B94 ABI");
}
}
