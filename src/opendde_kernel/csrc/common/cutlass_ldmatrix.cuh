// Adapted from NVIDIA CUTLASS v3.8.0, commit
// afa1772203677c5118fcd82537a9c8fefbcc7008,
// include/cutlass/arch/memory_sm75.h, ldsm<layout::ColumnMajor, 2> and
// ldsm<layout::RowMajor, 4>.
// Changes: standalone CUDA types/namespace, native shared pointer conversion,
// explicit SM75 guard. No CUTLASS GEMM scheduler or cuEq kernel incorporated.
// Copyright (c) 2017 - 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: BSD-3-Clause
//
// Redistribution and use in source and binary forms, with or without
// modification, are permitted provided that the following conditions are met:
// 1. Redistributions of source code must retain the above copyright notice,
//    this list of conditions and the following disclaimer.
// 2. Redistributions in binary form must reproduce the above copyright notice,
//    this list of conditions and the following disclaimer in the documentation
//    and/or other materials provided with the distribution.
// 3. Neither the name of the copyright holder nor the names of its contributors
//    may be used to endorse or promote products derived from this software
//    without specific prior written permission.
// THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
// AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
// IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE
// ARE DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE
// LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR
// CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF
// SUBSTITUTE GOODS OR SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS
// INTERRUPTION) HOWEVER CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN
// CONTRACT, STRICT LIABILITY, OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE)
// ARISING IN ANY WAY OUT OF THE USE OF THIS SOFTWARE, EVEN IF ADVISED OF THE
// POSSIBILITY OF SUCH DAMAGE.
#pragma once
#include <cuda_runtime.h>

namespace lifernel::detail {
__device__ __forceinline__ uint4 load_matrix_x4(const void* ptr) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 750
  unsigned addr = static_cast<unsigned>(__cvta_generic_to_shared(ptr));
  int x, y, z, w;
  asm volatile("ldmatrix.sync.aligned.x4.m8n8.shared.b16 {%0, %1, %2, %3}, [%4];"
      : "=r"(x), "=r"(y), "=r"(z), "=r"(w) : "r"(addr));
  return make_uint4(static_cast<unsigned>(x), static_cast<unsigned>(y),
                    static_cast<unsigned>(z), static_cast<unsigned>(w));
#else
  asm volatile("trap;");
  return make_uint4(0, 0, 0, 0);
#endif
}
// Warp collective: callers must provide 16-byte-aligned shared row addresses;
// the first 16 lanes address the rows of two 8x8 matrices. CTA publication and
// lifetime remain the caller's responsibility, exactly as in CUTLASS ldsm.
__device__ __forceinline__ uint2 load_matrix_x2_trans(const void* ptr) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 750
  unsigned addr = static_cast<unsigned>(__cvta_generic_to_shared(ptr));
  int x, y;
  asm volatile("ldmatrix.sync.aligned.x2.trans.m8n8.shared.b16 {%0, %1}, [%2];"
      : "=r"(x), "=r"(y) : "r"(addr));
  return make_uint2(static_cast<unsigned>(x), static_cast<unsigned>(y));
#else
  asm volatile("trap;");
  return make_uint2(0, 0);
#endif
}
}  // namespace lifernel::detail
