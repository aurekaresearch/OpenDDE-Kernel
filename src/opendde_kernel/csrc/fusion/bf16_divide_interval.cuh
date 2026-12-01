// SPDX-License-Identifier: Apache-2.0
#pragma once
#include <cuda_bf16.h>
#include <stdint.h>

// Experimental certified narrowing, not approximate division. Build with
// --ftz=false and without fast-math. See research/pv_wmma/DIVISION_INTERVAL.md.
namespace lifernel {
struct ReciprocalInterval {float lower,upper; bool valid;};
struct Bf16Division {uint16_t bits; bool certified;};

__device__ __forceinline__ ReciprocalInterval reciprocal_interval(float y) {
  if(y>=1.f && y<=2048.f)return {__frcp_rd(y),__frcp_ru(y),true};
  return {0.f,0.f,false};
}

__device__ __forceinline__ Bf16Division divide_bf16_interval(
    float x,float y,ReciprocalInterval reciprocal) {
  if(reciprocal.valid && x>=0.f && x<=1.f) {
    const auto lo=__bfloat16_as_ushort(__float2bfloat16_rn(__fmul_rd(x,reciprocal.lower)));
    const auto hi=__bfloat16_as_ushort(__float2bfloat16_rn(__fmul_ru(x,reciprocal.upper)));
    if(lo==hi)return {lo,true};
  }
  return {__bfloat16_as_ushort(__float2bfloat16_rn(__fdiv_rn(x,y))),false};
}
}
