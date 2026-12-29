#include "geometry.hpp"
#pragma once
// Select only the refiner members matching the physical extent. No direct61,
// residual fusion, T9, or per-target precomputed values.
#include "a88_launch.hpp"
namespace a92 {
using a84::Invocation;
using a84::U;
using a88::launch::require;
using a88::launch::disjoint;

constexpr U eps=std::bit_cast<unsigned>(1e-5f);
constexpr std::array<unsigned,16> order{14,15,16,17,14,15,16,17,18,11,12,18,11,12,19,20};
inline const std::array<ta50::Image,9>& images(){
    static const std::array<ta50::Image,9> all{{
#include "a92_images.inc"
    }};
    return all;
}
// Same five verified image records as the large worker. Keep this
// worker independent of the large scheduling and model modules.
inline const auto& axis_images(){
    static const std::array<ta50::Image,5> axis{{
{51,"_row_ln_kernel","010cf17931ca9303b803f494de78fd09f5deb976f6477937ddde0ac4b38a6763",65328,64,2048,{{0,8},{8,8},{16,8},{24,8},{32,8},{40,4},{44,4},{48,4},{52,4},{56,4},{60,4},{64,4},{72,8},{80,8}}},
{55,"_k_ln_cols_T","c334becf64f6401d6fad82e6ca601da82aff1959ee4bd184bab2bf0d661f35c0",108080,256,32768,{{0,8},{8,8},{16,8},{24,8},{32,4},{36,4},{40,4},{44,4},{48,4},{56,8},{64,8}}},
{56,"_k_proj14","f858010c6f8ca03cdf09ccf995ecb082ff113f60dfe2a62bce28ba25c7312195",82912,128,32768,{{0,8},{8,8},{16,8},{24,8},{32,4},{36,4},{40,4},{48,8},{56,8}}},
{115,"p1_bias64_bf16","aa19b4d03236c180b93ec5b4ed3b5d9961d454a60fabb9c488e81f220408a83f",8808,128,0,{{0,8},{8,8},{16,4},{20,4},{24,8},{32,8}}},
{116,"triattn_gated_R2_private_v1_uniform_g4_lane_tile64_pairs","2f507ca03b3982c7bbee6845cb47f121eaf5bc2b25b809dd651e1342892a421d",127280,128,57344,{{0,8},{8,8},{16,8},{24,8},{32,8},{40,8},{48,8},{56,4},{64,8},{72,4},{76,4},{80,4},{84,4},{88,4},{92,4},{96,4},{100,4},{104,4},{108,4},{112,4},{116,4},{120,4},{124,4},{128,4},{132,4},{136,4},{140,4},{144,4},{152,8},{160,8}}},
    }};
    return axis;
}
inline bool axis_aligned(){return ode_request::active().m%16==0;}
// Row-count alignment alone does not specify how to address the second axis.
// IDs 7 and 9 already belong to the same worker's MSA object bank.
inline unsigned physical(unsigned logical){
    const auto m=ode_request::active().m;
    require(m>4 && m<=256,"small refiner geometry");
    if(axis_aligned()){
        switch(logical){
        case 15:return 56; case 16:return 55; case 18:return 51;
        case 11:return 115; case 12:return 116;
        }
    }
    if(m%4==0){
        switch(logical){
        case 14:return 35; case 17:return 36; case 18:return 7;
        case 19:return 9; case 20:return 10;
        }
    }
    return logical;
}
inline const std::array<ta50::Image,3>& aligned_images(){
    static const std::array<ta50::Image,3> extra{{
{10,"_swiglu_projection_kernel","7b9fb7725fa343bd3d3d64a5e810630dba7ada099212ffd4fbef5f0cfcda9006",108896,256,98304,{{0,8},{8,8},{16,8},{24,4},{28,4},{32,4},{36,4},{40,4},{48,8},{56,8}}},
{35,"_k_ln_rows","75a97a0d920db46ff0f11d42c2ea375287fec7df3a2ddefe2b97cef37e744c38",117040,256,2048,{{0,8},{8,8},{16,8},{24,8},{32,4},{36,4},{40,4},{48,8},{56,8}}},
{36,"_k_out9","7f9db6139a3559f4274c5c67d665e3d6b3b8f3f0022038210ced444349130e92",73952,128,49152,{{0,8},{8,8},{16,8},{24,8},{32,8},{40,8},{48,4},{56,8},{64,8}}},
    }};
    return extra;
}
inline const ta50::Image& member(unsigned id){
    for(const auto& m:axis_images())if(m.index==id)return m;
    if(id==7 || id==9)return a88::launch::member(id);
    for(const auto& m:aligned_images())if(m.index==id)return m;
    for(const auto& m:images()) if(m.index==id)return m;
    throw std::invalid_argument("refiner image");
}
inline Invocation build(unsigned id,std::initializer_list<U> ptrs){
    const unsigned n=ode_request::active().m,rows=n*n,pitch=(n+15)/16*16;
    const U plane=U(rows)*1024,padded=U(pitch)*pitch*1024;
    const unsigned mt=(n+63)/64;
    std::vector<U> a(ptrs);
    auto check=[&](std::initializer_list<U> sizes){
        require(sizes.size()==a.size(),"refiner pointer count");
        unsigned i=0;
        for(U bytes:sizes){
            auto p=a[i];
            require(p && !(p%16) && p<=UINT64_MAX-bytes,"refiner alignment/range");
            for(unsigned j=0;j<i;++j)
                disjoint({{p,bytes},{a[j],sizes.begin()[j]}});
            ++i;
        }
    };
    const auto& m=member(physical(id));
    auto emit=[&](unsigned x,unsigned y,unsigned z,std::initializer_list<U> values){
        a.insert(a.end(),values);
        a.insert(a.end(),{0,0}); // Triton scratch and profile scratch
        require(a.size()==m.slots.size(),"refiner slots");
        for(unsigned j=0;j<a.size();++j) require(m.slots[j].bytes==8 ||
              (m.slots[j].bytes==4 && a[j]<=UINT32_MAX),"refiner width");
        return Invocation{physical(id),m.threads,m.shared,{x,y,z},std::move(a)};
    };
    if(axis_aligned()){
        // Positive axis, negative tile-count signature. First pack the
        // head-major bias. The next launch consumes Q,K,V and the gate.
        const unsigned pitch64=mt*64;
        const U tiles=U(pitch64)*pitch64*32;
        require(mt%16 && n%2==0,"paired attention signature");
        if(id==11){
            check({U(rows)*32,tiles});
            return emit(mt,mt,16,{n,mt});
        }
        if(id==12){
            check({4*plane,tiles,rows,plane});
            const U q=a[0],out=a[3],stride=n*2048;
            a={q,q+1024,q+2048,a[1],a[2],out,out,n,q+3072};
            return emit(mt,2*n,4,{stride,32,2048,stride,32,2048,stride,32,2048,
                pitch64*pitch64,pitch64,n,n*512,32,512,0,0,0x3e8293eeu,n});
        }
    }
    switch(id){
        case 14:
            check({plane,2048,2048,padded});
            return emit((rows+63)/64,1,1,{rows,512,eps});
        case 15:{
            check({padded,2048*1024,plane,2*padded}); // z as unused mask
            // NKT is a runtime i32, not a specialized or omitted slot.
            // Keep the value and grid in agreement on one- and two-tile rows.
            const unsigned tiles=(n+127)/128;
            return emit(16,n*tiles,1,{n,pitch/8,tiles});
        }
        case 16:
            check({padded,2048,2048,padded});
            return emit(n*mt,1,1,{n,pitch,512,mt,eps});
        case 17:
            check({padded,padded,plane,512*1024,512*1024,plane});
            return emit(4,(rows+63)/64,1,{rows});
        case 18: case 19:{
            const U width=id==18?2048:1024;
            check({plane,width,width,plane});
            const U out=a[3];
            return emit((rows+7)/8,1,1,{out,rows,id==18?n:rows,512,eps,id==18?n*512:0,512,512});
        }
        case 11:{
            check({4*plane,rows*32,rows,plane});
            auto packed=a[0],bias=a[1],mask=a[2],out=a[3];
            a={packed,packed+1024,packed+2048,bias,mask,out,out};
            return emit(mt,16,(n+1)/2,{n,n*2048,32,2048,n*2048,32,2048,n*2048,32,2048,
                 n*16,16,n,n*512,32,512,0,0,0x3e8293eeu,n});
        }
        case 12:
            check({plane,4*plane,plane});
            a[1]+=3072;
            return emit((rows+1)/2,1,1,{rows*512,512,2048,512});
        case 20:
            check({plane,2048*1024,2*plane});
            return emit((rows+127)/128,8,1,{rows,512,512,512,1024});
        default: throw std::invalid_argument("unexpected refiner member");
    }
}
inline void validate(const Invocation& op,unsigned ordinal){
    require(ordinal<64 && physical(order[ordinal%16])==op.index,"refiner order");
    auto& a=op.args;
    require(a.size()==member(op.index).slots.size(),"refiner args");
    auto expected=[&](){
        if(op.index==115)return build(11,{a[0],a[1]});
        if(op.index==116)return build(12,{a[0],a[3],a[4],a[5]});
        switch(order[ordinal%16]){
            case 11:return build(11,{a[0],a[3],a[4],a[5]});
            case 12:require(a[1]>=3072,"gate pointer");return build(12,{a[0],a[1]-3072,a[2]});
            case 17:return build(17,{a[0],a[1],a[2],a[3],a[4],a[5]});
            case 20:return build(20,{a[0],a[1],a[2]});
            default:return build(order[ordinal%16],{a[0],a[1],a[2],a[3]});
        }
    };
    require(op==expected(),"refiner signature");
}
}
