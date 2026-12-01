// SPDX-License-Identifier: Apache-2.0
#pragma once
#include <cuda_bf16.h>
#include <stdint.h>

// Research only. No fast-math, FTZ disabled. The 16-float-code margin follows
// the error bound in research/pv_wmma/DIVISION_GUARD.md, not sampled ULP error.
namespace lifernel {
struct RnReciprocal {float value; bool valid;};
struct GuardedDivision {uint16_t bits; bool certified;};

__device__ __forceinline__ RnReciprocal rn_reciprocal(float y) {
  if(y>=1.f && y<=2048.f)return {__frcp_rn(y),true};
  return {0.f,false};
}

__device__ __forceinline__ GuardedDivision divide_bf16_guarded(
    float x,float y,RnReciprocal reciprocal) {
  if(reciprocal.valid && x>=0.f && x<=1.f) {
    const float quotient=__fmul_rn(x,reciprocal.value);
    // Unsigned subtraction also accepts codes below the guarded interval.
    const uint32_t distance=(__float_as_uint(quotient)&0xffffu)-(0x8000u-16u);
    if(distance>32u)
      return {__bfloat16_as_ushort(__float2bfloat16_rn(quotient)),true};
  }
  return {__bfloat16_as_ushort(__float2bfloat16_rn(__fdiv_rn(x,y))),false};
}
}
