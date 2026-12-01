// SPDX-License-Identifier: Apache-2.0
// Experimental BF16 score+bias+softmax+PV. No default adapter dispatch.
// Torch warp reduction and independently validated PV accumulation families.
#include <ATen/ATen.h>
#include <ATen/cuda/CUDAContext.h>
#include <ATen/native/cuda/PersistentSoftmax.cuh>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <cuda_bf16.h>
#include <algorithm>
#include <cmath>
#include <limits>
#include <type_traits>

// Research builds can test more row-parallel warps without changing the
// per-row reduction order. The normal AOT build retains four warps.
#ifndef LIFERNEL_SOFTMAX_PV_WARPS
#define LIFERNEL_SOFTMAX_PV_WARPS 4
#endif
#ifndef LIFERNEL_SOFTMAX_PV_MIN_BLOCKS
#define LIFERNEL_SOFTMAX_PV_MIN_BLOCKS (16/LIFERNEL_SOFTMAX_PV_WARPS)
#endif
#ifndef LIFERNEL_SOFTMAX_PV_REMATERIALIZE
#define LIFERNEL_SOFTMAX_PV_REMATERIALIZE 0
#endif
#ifndef LIFERNEL_SOFTMAX_PV_QK
#define LIFERNEL_SOFTMAX_PV_QK 0
#endif
#ifndef LIFERNEL_SOFTMAX_PV_INTERVAL_DIVIDE
#define LIFERNEL_SOFTMAX_PV_INTERVAL_DIVIDE 0
#endif
#ifndef LIFERNEL_SOFTMAX_PV_GUARDED_DIVIDE
#define LIFERNEL_SOFTMAX_PV_GUARDED_DIVIDE 0
#endif
#ifndef LIFERNEL_SOFTMAX_PV_PRELOAD_Q
#define LIFERNEL_SOFTMAX_PV_PRELOAD_Q 0
#endif
#ifndef LIFERNEL_SOFTMAX_PV_STAGE_V
#define LIFERNEL_SOFTMAX_PV_STAGE_V 0
#endif
#ifndef LIFERNEL_SOFTMAX_PV_STAGE_V_ROWS
#define LIFERNEL_SOFTMAX_PV_STAGE_V_ROWS 32
#endif
#ifndef LIFERNEL_SOFTMAX_PV_ASYNC_STAGE_V
#define LIFERNEL_SOFTMAX_PV_ASYNC_STAGE_V 0
#endif
#ifndef LIFERNEL_SOFTMAX_PV_MATRIX_LOAD_V
#define LIFERNEL_SOFTMAX_PV_MATRIX_LOAD_V 0
#endif
#ifndef LIFERNEL_SOFTMAX_PV_MATRIX_LOAD_P
#define LIFERNEL_SOFTMAX_PV_MATRIX_LOAD_P 0
#endif
#ifndef LIFERNEL_SOFTMAX_PV_STAGE_FRAGMENT_PIPELINE
#define LIFERNEL_SOFTMAX_PV_STAGE_FRAGMENT_PIPELINE 0
#endif
#ifndef LIFERNEL_SOFTMAX_PV_LATE_P_LAYOUT
#define LIFERNEL_SOFTMAX_PV_LATE_P_LAYOUT 0
#endif
static_assert(!LIFERNEL_SOFTMAX_PV_MATRIX_LOAD_P || LIFERNEL_SOFTMAX_PV_MATRIX_LOAD_V,
              "matrix probability loads require the staged matrix-V candidate");
#if LIFERNEL_SOFTMAX_PV_MATRIX_LOAD_V
#include "../common/cutlass_ldmatrix.cuh"
#endif
static_assert(!LIFERNEL_SOFTMAX_PV_ASYNC_STAGE_V || LIFERNEL_SOFTMAX_PV_STAGE_V,
              "async V copying requires the explicit staging experiment");
static_assert(LIFERNEL_SOFTMAX_PV_STAGE_V_ROWS==32 || LIFERNEL_SOFTMAX_PV_STAGE_V_ROWS==64
              || LIFERNEL_SOFTMAX_PV_STAGE_V_ROWS==128
              || LIFERNEL_SOFTMAX_PV_STAGE_V_ROWS==256,"bounded V staging rows");
#ifndef LIFERNEL_SOFTMAX_PV_QK_BIAS
#define LIFERNEL_SOFTMAX_PV_QK_BIAS 0
#endif
#ifndef LIFERNEL_SOFTMAX_PV_QK_PAIRED_BIAS
#define LIFERNEL_SOFTMAX_PV_QK_PAIRED_BIAS 0
#endif
#ifndef LIFERNEL_SOFTMAX_PV_QK_EPILOGUE_UNROLL
#define LIFERNEL_SOFTMAX_PV_QK_EPILOGUE_UNROLL 0
#endif
#ifndef LIFERNEL_SOFTMAX_PV_ROW_PAIR
#define LIFERNEL_SOFTMAX_PV_ROW_PAIR 0
#endif
static_assert(!LIFERNEL_SOFTMAX_PV_LATE_P_LAYOUT ||
              (LIFERNEL_SOFTMAX_PV_MATRIX_LOAD_P && !LIFERNEL_SOFTMAX_PV_ROW_PAIR),
              "late probability layout requires matrix P and single-row normalization");
#ifndef LIFERNEL_SOFTMAX_PV_TILE_M
#define LIFERNEL_SOFTMAX_PV_TILE_M 16
#endif
#ifndef LIFERNEL_SOFTMAX_PV_SPLIT_QK_ROWS
#define LIFERNEL_SOFTMAX_PV_SPLIT_QK_ROWS 0
#endif
#ifndef LIFERNEL_SOFTMAX_PV_BATCH_TILE
#define LIFERNEL_SOFTMAX_PV_BATCH_TILE 1
#endif
#ifndef LIFERNEL_SOFTMAX_PV_PACKED_QK_LOAD
#define LIFERNEL_SOFTMAX_PV_PACKED_QK_LOAD 0
#endif
#ifndef LIFERNEL_SOFTMAX_PV_PAIRED_BIAS
#define LIFERNEL_SOFTMAX_PV_PAIRED_BIAS 0
#endif
#ifndef LIFERNEL_SOFTMAX_PV_BIAS_LOOP_UNROLL
#define LIFERNEL_SOFTMAX_PV_BIAS_LOOP_UNROLL 0
#endif
#ifndef LIFERNEL_SOFTMAX_PV_PV_PREFETCH
#define LIFERNEL_SOFTMAX_PV_PV_PREFETCH 1
#endif
#ifndef LIFERNEL_SOFTMAX_PV_PEEL_RESIDUE
#define LIFERNEL_SOFTMAX_PV_PEEL_RESIDUE 0
#endif
#ifndef LIFERNEL_SOFTMAX_PV_MMA16
#define LIFERNEL_SOFTMAX_PV_MMA16 0
#endif
static_assert(!LIFERNEL_SOFTMAX_PV_MATRIX_LOAD_V ||
              (LIFERNEL_SOFTMAX_PV_STAGE_V && LIFERNEL_SOFTMAX_PV_MMA16),
              "matrix V loads require shared staging and MMA16");
static_assert(!LIFERNEL_SOFTMAX_PV_STAGE_FRAGMENT_PIPELINE ||
              (LIFERNEL_SOFTMAX_PV_STAGE_V_ROWS==64 && LIFERNEL_SOFTMAX_PV_MATRIX_LOAD_V),
              "fragment pipeline uses staged matrix-V in complete K64 blocks");
#ifndef LIFERNEL_SOFTMAX_PV_QK_MMA16
#define LIFERNEL_SOFTMAX_PV_QK_MMA16 0
#endif
#ifndef LIFERNEL_SOFTMAX_PV_PREFETCH_K
#define LIFERNEL_SOFTMAX_PV_PREFETCH_K 0
#endif
#ifndef LIFERNEL_SOFTMAX_PV_WARP_STAGE_K
#define LIFERNEL_SOFTMAX_PV_WARP_STAGE_K 0
#endif
#ifndef LIFERNEL_SOFTMAX_PV_WARP_STAGE_V
#define LIFERNEL_SOFTMAX_PV_WARP_STAGE_V 0
#endif
static_assert(!LIFERNEL_SOFTMAX_PV_WARP_STAGE_V ||
              (LIFERNEL_SOFTMAX_PV_TILE_M==16 && LIFERNEL_SOFTMAX_PV_WARPS==8
               && LIFERNEL_SOFTMAX_PV_STAGE_V && LIFERNEL_SOFTMAX_PV_STAGE_V_ROWS==64
               && LIFERNEL_SOFTMAX_PV_ASYNC_STAGE_V && LIFERNEL_SOFTMAX_PV_MATRIX_LOAD_V
               && LIFERNEL_SOFTMAX_PV_STAGE_FRAGMENT_PIPELINE && LIFERNEL_SOFTMAX_PV_MMA16),
              "warp V ownership isolates the original 16-query K64 PV pipeline");
static_assert(!LIFERNEL_SOFTMAX_PV_WARP_STAGE_K ||
              (LIFERNEL_SOFTMAX_PV_QK && LIFERNEL_SOFTMAX_PV_PRELOAD_Q
               && LIFERNEL_SOFTMAX_PV_PREFETCH_K && LIFERNEL_SOFTMAX_PV_PACKED_QK_LOAD
               && LIFERNEL_SOFTMAX_PV_WARPS==8 && LIFERNEL_SOFTMAX_PV_TILE_M==16
               && LIFERNEL_SOFTMAX_PV_STAGE_V && LIFERNEL_SOFTMAX_PV_STAGE_V_ROWS==64
               && LIFERNEL_SOFTMAX_PV_ASYNC_STAGE_V && LIFERNEL_SOFTMAX_PV_MATRIX_LOAD_V
               && !LIFERNEL_SOFTMAX_PV_QK_MMA16 && !LIFERNEL_SOFTMAX_PV_SPLIT_QK_ROWS),
              "warp K staging reuses the K64 double V arena with original QK MMA8");
#ifndef LIFERNEL_SOFTMAX_PV_PACKED_LAYOUT
#define LIFERNEL_SOFTMAX_PV_PACKED_LAYOUT 0
#endif
#ifndef LIFERNEL_SOFTMAX_PV_QUERY_REUSE
#define LIFERNEL_SOFTMAX_PV_QUERY_REUSE 0
#endif
#ifndef LIFERNEL_SOFTMAX_PV_PAIR_STAGE_V
#define LIFERNEL_SOFTMAX_PV_PAIR_STAGE_V 0
#endif
#ifndef LIFERNEL_SOFTMAX_PV_QUERY_SHARED_Q
#define LIFERNEL_SOFTMAX_PV_QUERY_SHARED_Q 0
#endif
static_assert(!LIFERNEL_SOFTMAX_PV_QUERY_SHARED_Q || LIFERNEL_SOFTMAX_PV_PAIR_STAGE_V,
              "shared Q reuses the paired-query V arena before its PV lifetime");
static_assert(!LIFERNEL_SOFTMAX_PV_PAIR_STAGE_V ||
              (LIFERNEL_SOFTMAX_PV_QUERY_REUSE && LIFERNEL_SOFTMAX_PV_TILE_M==32
               && LIFERNEL_SOFTMAX_PV_WARPS==16 && !LIFERNEL_SOFTMAX_PV_WARP_STAGE_V
               && LIFERNEL_SOFTMAX_PV_STAGE_V && LIFERNEL_SOFTMAX_PV_STAGE_V_ROWS==64
               && LIFERNEL_SOFTMAX_PV_ASYNC_STAGE_V && LIFERNEL_SOFTMAX_PV_MATRIX_LOAD_V
               && LIFERNEL_SOFTMAX_PV_STAGE_FRAGMENT_PIPELINE && LIFERNEL_SOFTMAX_PV_MMA16),
              "paired V ownership requires two query tiles and the K64 fragment pipeline");
static_assert(!LIFERNEL_SOFTMAX_PV_QUERY_REUSE ||
              (LIFERNEL_SOFTMAX_PV_TILE_M==32
               && (LIFERNEL_SOFTMAX_PV_WARPS==8 || LIFERNEL_SOFTMAX_PV_WARPS==16)
               && LIFERNEL_SOFTMAX_PV_QK && LIFERNEL_SOFTMAX_PV_PRELOAD_Q
               && LIFERNEL_SOFTMAX_PV_PACKED_QK_LOAD && LIFERNEL_SOFTMAX_PV_PREFETCH_K
               && LIFERNEL_SOFTMAX_PV_STAGE_V && LIFERNEL_SOFTMAX_PV_MMA16
               && LIFERNEL_SOFTMAX_PV_QK_BIAS && !LIFERNEL_SOFTMAX_PV_QK_MMA16
               && !LIFERNEL_SOFTMAX_PV_SPLIT_QK_ROWS && !LIFERNEL_SOFTMAX_PV_ROW_PAIR),
              "query reuse is the independent two-query-tile D32 pipeline");
static_assert(!LIFERNEL_SOFTMAX_PV_PREFETCH_K ||
              (LIFERNEL_SOFTMAX_PV_QK && LIFERNEL_SOFTMAX_PV_PRELOAD_Q
               && LIFERNEL_SOFTMAX_PV_PACKED_QK_LOAD
               && (LIFERNEL_SOFTMAX_PV_TILE_M==16 || LIFERNEL_SOFTMAX_PV_QUERY_REUSE)),
              "K register pipeline requires the packed D32/16-row research path");
#ifndef LIFERNEL_SOFTMAX_PV_CACHE_EXP
#define LIFERNEL_SOFTMAX_PV_CACHE_EXP 0
#endif
#ifndef LIFERNEL_SOFTMAX_PV_CACHE_LOGITS
#define LIFERNEL_SOFTMAX_PV_CACHE_LOGITS 0
#endif
#ifndef LIFERNEL_SOFTMAX_PV_NORMALIZE_UNROLL
#define LIFERNEL_SOFTMAX_PV_NORMALIZE_UNROLL 0
#endif
#ifndef LIFERNEL_SOFTMAX_PV_NORMALIZE_INTERIOR
#define LIFERNEL_SOFTMAX_PV_NORMALIZE_INTERIOR 0
#endif
static_assert(!LIFERNEL_SOFTMAX_PV_NORMALIZE_INTERIOR ||
              (LIFERNEL_SOFTMAX_PV_REMATERIALIZE && !LIFERNEL_SOFTMAX_PV_CACHE_EXP
               && !LIFERNEL_SOFTMAX_PV_CACHE_LOGITS && !LIFERNEL_SOFTMAX_PV_ROW_PAIR
               && !LIFERNEL_SOFTMAX_PV_MATRIX_LOAD_P && !LIFERNEL_SOFTMAX_PV_LATE_P_LAYOUT
               && !LIFERNEL_SOFTMAX_PV_INTERVAL_DIVIDE && !LIFERNEL_SOFTMAX_PV_GUARDED_DIVIDE
               && !LIFERNEL_SOFTMAX_PV_NORMALIZE_UNROLL),
              "interior normalization uses canonical rematerialized rows and original RN division");
static_assert(LIFERNEL_SOFTMAX_PV_NORMALIZE_UNROLL==0 || LIFERNEL_SOFTMAX_PV_NORMALIZE_UNROLL==1
              || LIFERNEL_SOFTMAX_PV_NORMALIZE_UNROLL==2 || LIFERNEL_SOFTMAX_PV_NORMALIZE_UNROLL==4,
              "bounded normalization loop expansion");
static_assert(!LIFERNEL_SOFTMAX_PV_NORMALIZE_UNROLL ||
              (LIFERNEL_SOFTMAX_PV_REMATERIALIZE && !LIFERNEL_SOFTMAX_PV_ROW_PAIR
               && !LIFERNEL_SOFTMAX_PV_CACHE_EXP && !LIFERNEL_SOFTMAX_PV_CACHE_LOGITS),
              "bounded normalization isolates shared-rematerialized rows without register arrays");
static_assert(!LIFERNEL_SOFTMAX_PV_CACHE_LOGITS ||
              (LIFERNEL_SOFTMAX_PV_REMATERIALIZE && !LIFERNEL_SOFTMAX_PV_ROW_PAIR
               && !LIFERNEL_SOFTMAX_PV_CACHE_EXP && LIFERNEL_SOFTMAX_PV_BIAS_LOOP_UNROLL==0),
              "packed logits need fully unrolled single-row rematerialization, without exp cache");
static_assert(!LIFERNEL_SOFTMAX_PV_CACHE_EXP ||
              (LIFERNEL_SOFTMAX_PV_REMATERIALIZE && !LIFERNEL_SOFTMAX_PV_ROW_PAIR),
              "exp cache isolates the regular rematerialized row path");
static_assert(!LIFERNEL_SOFTMAX_PV_QK_MMA16 ||
              (LIFERNEL_SOFTMAX_PV_QK && LIFERNEL_SOFTMAX_PV_PRELOAD_Q),
              "wide QK requires the D32 preloaded query path");
static_assert(!LIFERNEL_SOFTMAX_PV_MMA16 || LIFERNEL_SOFTMAX_PV_PEEL_RESIDUE
              || LIFERNEL_SOFTMAX_PV_STAGE_V,
              "wide MMA uses explicit accumulation regions");
static_assert(!LIFERNEL_SOFTMAX_PV_PEEL_RESIDUE ||
              (LIFERNEL_SOFTMAX_PV_PV_PREFETCH==1 && !LIFERNEL_SOFTMAX_PV_STAGE_V),
              "residue peeling is an isolated PV experiment");
static_assert(LIFERNEL_SOFTMAX_PV_PV_PREFETCH==1 || LIFERNEL_SOFTMAX_PV_PV_PREFETCH==2
              || LIFERNEL_SOFTMAX_PV_PV_PREFETCH==4 || LIFERNEL_SOFTMAX_PV_PV_PREFETCH==8,
              "bounded register-only V lookahead");
static_assert(LIFERNEL_SOFTMAX_PV_PV_PREFETCH==1 || !LIFERNEL_SOFTMAX_PV_STAGE_V,
              "register lookahead and shared V staging are separate experiments");
static_assert(LIFERNEL_SOFTMAX_PV_BIAS_LOOP_UNROLL==0 || LIFERNEL_SOFTMAX_PV_PAIRED_BIAS,
              "bias-loop control applies only to paired bias");
static_assert(LIFERNEL_SOFTMAX_PV_BIAS_LOOP_UNROLL==0 || LIFERNEL_SOFTMAX_PV_BIAS_LOOP_UNROLL==1
              || LIFERNEL_SOFTMAX_PV_BIAS_LOOP_UNROLL==2 || LIFERNEL_SOFTMAX_PV_BIAS_LOOP_UNROLL==4,
              "supported bias-loop expansion factors");
static_assert(!LIFERNEL_SOFTMAX_PV_PAIRED_BIAS ||
              (LIFERNEL_SOFTMAX_PV_QK && LIFERNEL_SOFTMAX_PV_REMATERIALIZE
               && !LIFERNEL_SOFTMAX_PV_ROW_PAIR && !LIFERNEL_SOFTMAX_PV_QK_BIAS),
              "paired bias requires the regular rematerialized QK softmax path");
static_assert(!LIFERNEL_SOFTMAX_PV_QK_PAIRED_BIAS ||
              (LIFERNEL_SOFTMAX_PV_QK && LIFERNEL_SOFTMAX_PV_QK_BIAS
               && (LIFERNEL_SOFTMAX_PV_TILE_M==16 || LIFERNEL_SOFTMAX_PV_QUERY_REUSE)
               && !LIFERNEL_SOFTMAX_PV_ROW_PAIR),
              "paired QK epilogue uses the independent 16-row QK-bias path");
static_assert(LIFERNEL_SOFTMAX_PV_QK_EPILOGUE_UNROLL==0 ||
              (LIFERNEL_SOFTMAX_PV_QK_EPILOGUE_UNROLL==1 && LIFERNEL_SOFTMAX_PV_QK_PAIRED_BIAS),
              "epilogue scheduling experiment requires paired QK");
static_assert(!LIFERNEL_SOFTMAX_PV_PACKED_QK_LOAD ||
              (LIFERNEL_SOFTMAX_PV_QK && LIFERNEL_SOFTMAX_PV_PRELOAD_Q),
              "paired loads require the D32 preloaded QK experiment");
static_assert(LIFERNEL_SOFTMAX_PV_BATCH_TILE>=1 && LIFERNEL_SOFTMAX_PV_BATCH_TILE<=256,
              "bounded research batch swizzle");
#if LIFERNEL_SOFTMAX_PV_INTERVAL_DIVIDE
#include "bf16_divide_interval.cuh"
#endif
#if LIFERNEL_SOFTMAX_PV_GUARDED_DIVIDE
#include "bf16_divide_guard.cuh"
#endif
static_assert(!(LIFERNEL_SOFTMAX_PV_INTERVAL_DIVIDE && LIFERNEL_SOFTMAX_PV_GUARDED_DIVIDE),
              "choose one certified division experiment");
static_assert(LIFERNEL_SOFTMAX_PV_WARPS==4 || LIFERNEL_SOFTMAX_PV_WARPS==8
              || LIFERNEL_SOFTMAX_PV_WARPS==16,"supported experimental warp counts");
static_assert(!LIFERNEL_SOFTMAX_PV_STAGE_V || LIFERNEL_SOFTMAX_PV_QK,
              "V staging requires the D32 QK experimental entry");
static_assert(!LIFERNEL_SOFTMAX_PV_QK_BIAS || LIFERNEL_SOFTMAX_PV_QK,
              "QK bias epilogue requires the QK experimental entry");
static_assert(!LIFERNEL_SOFTMAX_PV_ROW_PAIR ||
              (LIFERNEL_SOFTMAX_PV_QK && LIFERNEL_SOFTMAX_PV_REMATERIALIZE
               && LIFERNEL_SOFTMAX_PV_WARPS<=8),
              "row-pair experiment requires QK, rematerialization and <=8 warps");
static_assert(LIFERNEL_SOFTMAX_PV_TILE_M==16 ||
              (LIFERNEL_SOFTMAX_PV_TILE_M==8 && LIFERNEL_SOFTMAX_PV_QK
               && LIFERNEL_SOFTMAX_PV_PRELOAD_Q && LIFERNEL_SOFTMAX_PV_MMA16
               && !LIFERNEL_SOFTMAX_PV_QK_MMA16 && !LIFERNEL_SOFTMAX_PV_STAGE_V
               && !LIFERNEL_SOFTMAX_PV_ROW_PAIR && !LIFERNEL_SOFTMAX_PV_QK_BIAS) ||
              (LIFERNEL_SOFTMAX_PV_TILE_M==32 && LIFERNEL_SOFTMAX_PV_QK
               && (!LIFERNEL_SOFTMAX_PV_STAGE_V || LIFERNEL_SOFTMAX_PV_QUERY_REUSE)),
              "32-row research tiles require QK and no V staging");
static_assert(!LIFERNEL_SOFTMAX_PV_SPLIT_QK_ROWS ||
              (LIFERNEL_SOFTMAX_PV_TILE_M==32 && LIFERNEL_SOFTMAX_PV_WARPS>=8),
              "split QK rows require a 32-row tile and >=8 warps");

namespace {
struct Layout {
  int64_t mask[4], bias[4], value[4];
  int heads, queries, keys, dim;
#if LIFERNEL_SOFTMAX_PV_BATCH_TILE>1
  int batch;
#endif
  // Default preserves the original non-QK and AOT numerical contract.
  int pv_residue_tile=32;
#if LIFERNEL_SOFTMAX_PV_QK
  int64_t query[4],key[4];
  const uint16_t* key_ptr;
  int qk_dim;
#if LIFERNEL_SOFTMAX_PV_PACKED_QK_LOAD
  bool query_pair_load, key_pair_load;
#endif
#endif
};

#if LIFERNEL_SOFTMAX_PV_QK && LIFERNEL_SOFTMAX_PV_PACKED_LAYOUT
bool packed_layout_eligible(const Layout& l) {
  // Storage contract only: rectangular query/KV lengths remain dynamic.
  return l.qk_dim==32 && l.dim==32
    && l.query[3]==1 && l.query[2]==32 && l.query[1]==int64_t(l.queries)*32
    && l.query[0]==int64_t(l.heads)*l.queries*32
    && l.key[2]==1 && l.key[3]==32 && l.key[1]==int64_t(l.keys)*32
    && l.key[0]==int64_t(l.heads)*l.keys*32
    && l.value[3]==1 && l.value[2]==32 && l.value[1]==int64_t(l.keys)*32
    && l.value[0]==int64_t(l.heads)*l.keys*32
    && l.bias[0]==0 && l.bias[1]==int64_t(l.queries)*l.keys
    && l.bias[2]==l.keys && l.bias[3]==1
    && l.mask[1]==0 && l.mask[2]==0
    && l.query_pair_load && l.key_pair_load;
}
#endif

__device__ uint32_t pack(uint16_t a,uint16_t b) {
  return uint32_t(a) | (uint32_t(b)<<16);
}

__device__ __forceinline__ int pv_residue_extent(int keys,int tile) {
  // Entry points restrict tile to 32/128, both powers of two. Avoid runtime
  // integer division when introducing metadata-selected stage boundaries.
  const int tail=keys & (tile-1);
  return tail ? tail : tile;
}

template<int Strategy>
__device__ __forceinline__ int pv_slice_base(int it,int first_steps,int residue,int keys) {
  if constexpr(Strategy==3) {
    // Sliced32 family with the physical last, partial 64-wide tile visited
    // first. Then resume at K=0; do not rotate data or regroup dot products.
    const int full_end=(keys/64)*64,tail_steps=(keys-full_end+7)/8;
    return it<tail_steps ? full_end+it*8 : (it-tail_steps)*8;
  }
  return it<first_steps ? it*8 : residue+(it-first_steps)*8;
}

template<int Strategy>
__device__ __forceinline__ int pv_slice_bound(int it,int first_steps,int residue,int keys) {
  if constexpr(Strategy==3) {
    const int full_end=(keys/64)*64,tail_steps=(keys-full_end+7)/8;
    return it<tail_steps ? keys : full_end;
  }
  return it<first_steps ? residue : keys;
}

__device__ __forceinline__ int probability_column(int k,int residue) {
#if LIFERNEL_SOFTMAX_PV_MATRIX_LOAD_P
  // Place the serial full-tile region after the aligned residual prefix.
  // stays at zero. ceil(K/32)*32+8 existing storage suffices: no extra tensor.
  return residue && k>=residue ? k+((residue+31)/32)*32-residue : k;
#else
  return k;
#endif
}

#if LIFERNEL_SOFTMAX_PV_PEEL_RESIDUE || (LIFERNEL_SOFTMAX_PV_STAGE_V && LIFERNEL_SOFTMAX_PV_MMA16)
template<bool Full,int Width=8,bool Transposed=false,bool MatrixValue=false>
__device__ __forceinline__ void pv_ordered_slice(
    const uint16_t* probabilities,const uint16_t* value,float* s,
    int stride,int row_offset,int group,int pair,int col,int base,int bound,
    int64_t value_base,const Layout& l,int p_residue=0) {
  static_assert(Width==8 || Width==16,"documented BF16 MMA widths");
  uint16_t aa[Width/2],bb[Width/4];
  const bool matrix_probability=LIFERNEL_SOFTMAX_PV_MATRIX_LOAD_P
      && MatrixValue && !Transposed && Width==16 && base+16<=bound;
  if(!matrix_probability) {
  #pragma unroll
  for(int i=0;i<Width/2;++i) {
    const int row=row_offset+group+((i%4)/2)*8,k=base+pair+i%2+(i/4)*8;
    if constexpr(Transposed) {
      const int c=col+group+((i%4)/2)*8;
      aa[i]=((Full || k<bound) && c<l.dim) ? value[value_base+k*l.value[2]+c*l.value[3]] : 0;
    } else aa[i]=(Full || k<bound)
      ? probabilities[row*stride+probability_column(k,p_residue)] : 0;
  }
  }
  if constexpr(!MatrixValue) {
  #pragma unroll
  for(int i=0;i<Width/4;++i) {
    const int k=base+pair+i%2+(i/2)*8,c=col+group;
    if constexpr(Transposed)
      bb[i]=(Full || k<bound) ? probabilities[(row_offset+group)*stride+k] : 0;
    else bb[i]=((Full || k<bound) && c<l.dim)
      ? value[value_base+k*l.value[2]+c*l.value[3]] : 0;
  }
  }
  unsigned a0=0,a1=0,a2=0,a3=0;
  if(matrix_probability) {
#if LIFERNEL_SOFTMAX_PV_MATRIX_LOAD_P
    const int lane=threadIdx.x%32;
    const auto fragment=lifernel::detail::load_matrix_x4(probabilities
        +(row_offset+lane%16)*stride+probability_column(base,p_residue)+(lane/16)*8);
    a0=fragment.x;a1=fragment.y;a2=fragment.z;a3=fragment.w;
#endif
  } else {
    a0=pack(aa[0],aa[1]);a1=pack(aa[2],aa[3]);
    if constexpr(Width==16) {a2=pack(aa[4],aa[5]);a3=pack(aa[6],aa[7]);}
  }
  unsigned b0=0;
  if constexpr(!MatrixValue)b0=pack(bb[0],bb[1]);
  if constexpr(Width==16) {
    // Public PTX ISA m16n8k16: the second K8 fragment occupies A2/A3/B1.
    unsigned b1=0;
    if constexpr(MatrixValue) {
#if LIFERNEL_SOFTMAX_PV_MATRIX_LOAD_V
      static_assert(!Transposed,"matrix V uses staged row-major K,D");
      // Stage offsets cancel global K origin, including an odd residue prefix.
      // Rows beyond bound are already zero-filled by copy_v_stage. Every warp
      // addresses two 8x8 tiles inside its current slot; P layout is independent.
      const int lane=threadIdx.x%32;
      const auto fragment=lifernel::detail::load_matrix_x2_trans(
          value+value_base+(base+lane%16)*l.value[2]+col);
      b0=fragment.x;b1=fragment.y;
#endif
    } else b1=pack(bb[2],bb[3]);
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                 "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                 : "+f"(s[0]),"+f"(s[1]),"+f"(s[2]),"+f"(s[3])
                 : "r"(a0),"r"(a1),"r"(a2),"r"(a3),"r"(b0),"r"(b1));
  } else {
  asm volatile("mma.sync.aligned.m16n8k8.row.col.f32.bf16.bf16.f32 "
               "{%0,%1,%2,%3}, {%4,%5}, {%6}, {%0,%1,%2,%3};"
               : "+f"(s[0]),"+f"(s[1]),"+f"(s[2]),"+f"(s[3])
               : "r"(a0),"r"(a1),"r"(b0));
  }
}
#if LIFERNEL_SOFTMAX_PV_MMA16
template<int Strategy,bool Full>
__device__ __forceinline__ void pv_wide_region(
    const uint16_t* probabilities,const uint16_t* value,float sums[2][4],
    int stride,int row_offset,int group,int pair,int col,int begin,int end,
    int64_t value_base,const Layout& l) {
  // Sliced regions start at a multiple of 64; serial residue regions need no
  // such alignment. Never merge across an accumulator or residue boundary.
  for(int base=begin;base<end;base+=16) {
    float* s=sums[Strategy==1 || Strategy==3 ? (base/32)%2 : 0];
    if(Full || base+8<end)
      pv_ordered_slice<Full,16,LIFERNEL_SOFTMAX_PV_TILE_M==8>(probabilities,value,s,stride,row_offset,
        group,pair,col,base,end,value_base,l);
    else
      pv_ordered_slice<false,8,LIFERNEL_SOFTMAX_PV_TILE_M==8>(probabilities,value,s,stride,row_offset,
        group,pair,col,base,end,value_base,l);
  }
}
#endif
#endif

#if LIFERNEL_SOFTMAX_PV_PAIRED_BIAS || LIFERNEL_STREAM_PAIRED_BIAS || LIFERNEL_SOFTMAX_PV_QK_PAIRED_BIAS
__device__ __forceinline__ __nv_bfloat162 ordered_pair_bias(
    __nv_bfloat162 score,__nv_bfloat162 mask,__nv_bfloat162 bias) {
  return __hadd2(__hadd2(score,mask),bias);
}
#endif

#if LIFERNEL_STREAM_PAIRED_BIAS || LIFERNEL_SOFTMAX_PV_QK_PAIRED_BIAS
// One epilogue shared by our single-QK and three-pass research kernels.
// Scalar reads allow odd storage offsets and arbitrary broadcast strides.
__device__ __forceinline__ uint32_t rounded_qk_bias_pair(
    float a0,float a1,const at::BFloat16* mask,const __nv_bfloat16* bias,
    Layout l,int b,int h,int q,int k,int bound) {
  uint16_t m[2]={},bb[2]={},result[2];
  #pragma unroll
  for(int j=0;j<2;++j)if(q<l.queries && k+j<bound) {
    m[j]=reinterpret_cast<const uint16_t*>(mask)[b*l.mask[0]+h*l.mask[1]+q*l.mask[2]+(k+j)*l.mask[3]];
    bb[j]=reinterpret_cast<const uint16_t*>(bias)[b*l.bias[0]+h*l.bias[1]+q*l.bias[2]+(k+j)*l.bias[3]];
  }
  const auto rounded=ordered_pair_bias(__floats2bfloat162_rn(a0,a1),
      __halves2bfloat162(__ushort_as_bfloat16(m[0]),__ushort_as_bfloat16(m[1])),
      __halves2bfloat162(__ushort_as_bfloat16(bb[0]),__ushort_as_bfloat16(bb[1])));
  result[0]=__bfloat16_as_ushort(__low2bfloat16(rounded));
  result[1]=__bfloat16_as_ushort(__high2bfloat16(rounded));
  #pragma unroll
  for(int j=0;j<2;++j)if(q>=l.queries || k+j>=bound)
    result[j]=__bfloat16_as_ushort(__float2bfloat16_rn(-std::numeric_limits<float>::infinity()));
  return pack(result[0],result[1]);
}
#endif

#if LIFERNEL_SOFTMAX_PV_PACKED_QK_LOAD
// Load exactly the same two BF16 bit patterns; never alter MMA operands or
// roundings. Host stride/alignment checks certify every accessed pair. Views
// with odd offsets/strides retain the scalar path, including all valid tails.
__device__ __forceinline__ uint32_t load_pair(
    const uint16_t* p,int64_t stride,bool aligned_pair) {
  if(aligned_pair)return *reinterpret_cast<const uint32_t*>(p);
  return pack(p[0],p[stride]);
}
#endif

#if LIFERNEL_SOFTMAX_PV_STAGE_FRAGMENT_PIPELINE
template<int Strategy,int ValueStride=40>
__device__ __forceinline__ void pv_complete_stage(
    const uint16_t* probabilities,const uint16_t* value,float sums[2][4],
    int stride,int row_offset,int group,int pair,int col,int base,int p_residue) {
  // All 64 keys are valid. The shared V slot already has row stride 40.
  // Arithmetic order and accumulator selection are the original four K16s.
  uint32_t a[4][4],b[4][2];
#if !LIFERNEL_SOFTMAX_PV_MATRIX_LOAD_P
  const uint16_t* p0=probabilities+(row_offset+group)*stride+base+pair;
  const uint16_t* p1=p0+8*stride;
#endif
  const int lane=threadIdx.x%32;
  #pragma unroll
  for(int j=0;j<4;++j) {
#if LIFERNEL_SOFTMAX_PV_MATRIX_LOAD_P
    // Same m16k16 register mapping as pv_ordered_slice. Physical alignment is
    // provided by the existing residual-prefix layout, not by changing K order.
    const auto p=lifernel::detail::load_matrix_x4(probabilities
        +(row_offset+lane%16)*stride+probability_column(base+j*16,p_residue)+(lane/16)*8);
    a[j][0]=p.x;a[j][1]=p.y;a[j][2]=p.z;a[j][3]=p.w;
#else
    a[j][0]=pack(p0[j*16],p0[j*16+1]);
    a[j][1]=pack(p1[j*16],p1[j*16+1]);
    a[j][2]=pack(p0[j*16+8],p0[j*16+9]);
    a[j][3]=pack(p1[j*16+8],p1[j*16+9]);
#endif
    const auto fragment=lifernel::detail::load_matrix_x2_trans(value+(j*16+lane%16)*ValueStride+col);
    b[j][0]=fragment.x;b[j][1]=fragment.y;
  }
  #pragma unroll
  for(int j=0;j<4;++j) {
    float* s=sums[Strategy==1 || Strategy==3 ? ((base+j*16)/32)%2 : 0];
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                 "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                 : "+f"(s[0]),"+f"(s[1]),"+f"(s[2]),"+f"(s[3])
                 : "r"(a[j][0]),"r"(a[j][1]),"r"(a[j][2]),"r"(a[j][3]),
                   "r"(b[j][0]),"r"(b[j][1]));
  }
}
#endif

#if LIFERNEL_SOFTMAX_PV_STAGE_V
template<int Rows>
__device__ __forceinline__ void copy_v_stage(
    uint16_t* dst,const uint16_t* src,int base,int end,int64_t offset,
    int64_t row_stride,int64_t col_stride) {
#if LIFERNEL_SOFTMAX_PV_ASYNC_STAGE_V && __CUDA_ARCH__>=800
  // Public PTX cp.async semantics, independently implemented. Only storage
  // moves asynchronously; arithmetic and reduction ordering are untouched.
  const bool aligned=col_stride==1 && !(row_stride&7)
    && !(reinterpret_cast<uintptr_t>(src+offset)&15);
  if(aligned) {
    for(int i=threadIdx.x;i<Rows*4;i+=blockDim.x) {
      const int row=i/4,col=(i%4)*8;
      const bool valid=base+row<end;
      const auto* from=src+offset+(valid ? (base+row)*row_stride+col : 0);
      const auto to=static_cast<uint32_t>(__cvta_generic_to_shared(dst+row*40+col));
      if(valid)
        asm volatile("cp.async.ca.shared.global [%0], [%1], 16;" :: "r"(to),"l"(from):"memory");
      else
        asm volatile("cp.async.ca.shared.global [%0], [%1], 16, 0;" :: "r"(to),"l"(from):"memory");
    }
  } else
#endif
  {
    // Noncontiguous/unaligned views preserve their logical elements. No
    // rounded-up global read, implicit contiguous copy or extra GPU tensor.
    for(int i=threadIdx.x;i<Rows*32;i+=blockDim.x) {
      const int row=i/32,col=i%32;
      dst[row*40+col]=base+row<end ? src[offset+(base+row)*row_stride+col*col_stride] : 0;
    }
  }
#if LIFERNEL_SOFTMAX_PV_ASYNC_STAGE_V && __CUDA_ARCH__>=800
  asm volatile("cp.async.commit_group;" ::: "memory");
#endif
}
#endif

#if LIFERNEL_SOFTMAX_PV_WARP_STAGE_V || LIFERNEL_SOFTMAX_PV_PAIR_STAGE_V
// One full warp produces a D8 strip. Publication/reuse is either warp-local
// or shared with exactly one other query-tile warp (see sync_v_consumers).
__device__ __forceinline__ void copy_v_warp(
    uint16_t* dst,const uint16_t* src,int base,int end,int64_t offset,
    int64_t row_stride,int64_t col_stride) {
  const int lane=threadIdx.x%32;
#if __CUDA_ARCH__>=800
  const bool aligned=col_stride==1 && !(row_stride&7)
    && !(reinterpret_cast<uintptr_t>(src+offset)&15);
  if(aligned) {
    #pragma unroll
    for(int row=lane;row<64;row+=32) {
      const bool valid=base+row<end;
      const auto* from=src+offset+(valid ? (base+row)*row_stride : 0);
      const auto to=static_cast<uint32_t>(__cvta_generic_to_shared(dst+row*8));
      if(valid)
        asm volatile("cp.async.ca.shared.global [%0], [%1], 16;" :: "r"(to),"l"(from):"memory");
      else
        asm volatile("cp.async.ca.shared.global [%0], [%1], 16, 0;" :: "r"(to),"l"(from):"memory");
    }
  } else
#endif
  {
    for(int i=lane;i<64*8;i+=32) {
      const int row=i/8,col=i%8;
      dst[i]=base+row<end ? src[offset+(base+row)*row_stride+col*col_stride] : 0;
    }
  }
#if __CUDA_ARCH__>=800
  asm volatile("cp.async.commit_group;" ::: "memory");
#endif
}
__device__ __forceinline__ void sync_v_consumers() {
#if LIFERNEL_SOFTMAX_PV_PAIR_STAGE_V
  // Non-aligned barrier: only warp c and c+4 participate, all 64 lanes.
  // Resource zero belongs to the existing CTA-wide barriers.
  const int id=1+(threadIdx.x/32)%4;
  asm volatile("barrier.sync %0, 64;" :: "r"(id) : "memory");
#else
  __syncwarp();
#endif
}
#endif

#if LIFERNEL_SOFTMAX_PV_WARP_STAGE_K
// Each warp owns two disjoint K8x40 slots. Publication is warp-local; the
// existing QK-end CTA barrier separates this lifetime from staged V.
__device__ __forceinline__ void copy_k_warp(
    uint16_t* dst,const uint16_t* src,int base,int end,int64_t offset,
    int64_t row_stride,int64_t col_stride) {
  const int lane=threadIdx.x%32;
#if __CUDA_ARCH__>=800
  const bool aligned=col_stride==1 && !(row_stride&7)
    && !(reinterpret_cast<uintptr_t>(src+offset)&15);
  if(aligned) {
    const int row=lane/4,col=(lane%4)*8;
    const bool valid=base+row<end;
    const auto* from=src+offset+(valid ? (base+row)*row_stride+col : 0);
    const auto to=static_cast<uint32_t>(__cvta_generic_to_shared(dst+row*40+col));
    if(valid)
      asm volatile("cp.async.ca.shared.global [%0], [%1], 16;" :: "r"(to),"l"(from):"memory");
    else
      asm volatile("cp.async.ca.shared.global [%0], [%1], 16, 0;" :: "r"(to),"l"(from):"memory");
  } else
#endif
  {
    #pragma unroll
    for(int row=0;row<8;++row)
      dst[row*40+lane]=base+row<end ? src[offset+(base+row)*row_stride+lane*col_stride] : 0;
  }
#if __CUDA_ARCH__>=800
  asm volatile("cp.async.commit_group;" ::: "memory");
#endif
}
#endif

template<typename Mask,int LogK,int Strategy,bool Profile=false,bool Packed=false>
__global__ __launch_bounds__(32*LIFERNEL_SOFTMAX_PV_WARPS, LIFERNEL_SOFTMAX_PV_MIN_BLOCKS) void softmax_pv_kernel(
    const __nv_bfloat16* __restrict__ scores,
    const Mask* __restrict__ mask,const __nv_bfloat16* __restrict__ bias,
    const uint16_t* __restrict__ value,uint16_t* __restrict__ output,Layout l,
    int64_t* __restrict__ cycles,float* __restrict__ lse) {
#if LIFERNEL_SOFTMAX_PV_QK && LIFERNEL_SOFTMAX_PV_PACKED_LAYOUT
  if constexpr(Packed) {
    // Compile-time stride facts eliminate generic address products/branches.
    // No repacking or arithmetic transformations happen in this path.
    l.query[3]=1;l.query[2]=32;l.query[1]=int64_t(l.queries)*32;
    l.query[0]=int64_t(l.heads)*l.queries*32;
    l.key[2]=1;l.key[3]=32;l.key[1]=int64_t(l.keys)*32;
    l.key[0]=int64_t(l.heads)*l.keys*32;
    l.value[3]=1;l.value[2]=32;l.value[1]=int64_t(l.keys)*32;
    l.value[0]=int64_t(l.heads)*l.keys*32;
    l.bias[0]=0;l.bias[1]=int64_t(l.queries)*l.keys;l.bias[2]=l.keys;l.bias[3]=1;
    l.mask[1]=0;l.mask[2]=0;l.query_pair_load=true;l.key_pair_load=true;
  }
#endif
  constexpr int TileM=LIFERNEL_SOFTMAX_PV_TILE_M, Warps=LIFERNEL_SOFTMAX_PV_WARPS, Iterations=(1<<LogK)/32;
  const int lane=threadIdx.x%32, warp=threadIdx.x/32;
#if LIFERNEL_SOFTMAX_PV_BATCH_TILE>1
  // Reorder independent CTAs, not arithmetic within any row. Adjacent blocks
  // share the same (head, query tile) bias across a small cohort of batches.
  // This trades some K/V locality for bias L2 reuse without a new workspace.
  const int batch_lanes=l.batch<LIFERNEL_SOFTMAX_PV_BATCH_TILE ? l.batch : LIFERNEL_SOFTMAX_PV_BATCH_TILE;
  const int query_tiles=(l.queries+TileM-1)/TileM;
  const int unit=blockIdx.x/batch_lanes;
  const int query_tile=unit%query_tiles;
  const int h=(unit/query_tiles)%l.heads;
  const int b=(unit/(query_tiles*l.heads))*batch_lanes+blockIdx.x%batch_lanes;
  if(b>=l.batch)return; // whole CTA; no barrier has been entered
  const int bh=b*l.heads+h,q0=query_tile*TileM;
  const int64_t clock_offset=7*(int64_t(bh)*query_tiles+query_tile);
#else
  const int bh=blockIdx.y,b=bh/l.heads,h=bh%l.heads;
  const int q0=blockIdx.x*TileM;
  const int64_t clock_offset=7*(int64_t(blockIdx.y)*gridDim.x+blockIdx.x);
#endif
  unsigned long long phase_ticks[3]={0,0,0};
  if constexpr(Profile) {
    if(threadIdx.x==0)cycles[clock_offset]=clock64();
    __syncthreads();
  }
#if LIFERNEL_SOFTMAX_PV_ASYNC_STAGE_V || LIFERNEL_SOFTMAX_PV_MATRIX_LOAD_V
  extern __shared__ __align__(16) uint16_t probabilities[];
#else
  extern __shared__ uint16_t probabilities[];
#endif
  // Eight BF16 elements of skew avoid all rows mapping to identical SM banks.
  const int stride=((l.keys+31)/32)*32+8;
  const int p_residue=Strategy==2 ? pv_residue_extent(l.keys,l.pv_residue_tile) : 0;
  const int input_p_residue=LIFERNEL_SOFTMAX_PV_LATE_P_LAYOUT ? 0 : p_residue;
#if LIFERNEL_SOFTMAX_PV_QK
  // QK first occupies the same shared storage later reused for probabilities.
  // Four MMA8 operations for the validated D32 path, followed by BF16 rounding.
  const int qgroup=lane/4,qpair=2*(lane%4);
  const int64_t qb=b*l.query[0]+h*l.query[1],kb=b*l.key[0]+h*l.key[1];
  const uint16_t* query=reinterpret_cast<const uint16_t*>(scores);
#if LIFERNEL_SOFTMAX_PV_QUERY_REUSE
  // One K fragment stream feeds two independent 16-row query tiles. The
  // per-output D32 dot product still executes the same four MMA8 operations.
#if LIFERNEL_SOFTMAX_PV_QUERY_SHARED_Q
  uint16_t* const staged_query=probabilities+TileM*stride;
  for(int i=threadIdx.x;i<32*32;i+=blockDim.x) {
    const int row=i/32,d=i%32;
    staged_query[row*40+d]=q0+row<l.queries
      ? query[qb+(q0+row)*l.query[2]+d*l.query[3]] : 0;
  }
  __syncthreads();
#else
  uint32_t query_fragments[2][4][2];
  #pragma unroll
  for(int qt=0;qt<2;++qt) {
    #pragma unroll
    for(int step=0;step<4;++step) {
      #pragma unroll
      for(int half=0;half<2;++half) {
        const int row=q0+qt*16+qgroup+half*8,d=step*8+qpair;
        query_fragments[qt][step][half]=row<l.queries
          ? load_pair(query+qb+row*l.query[2]+d*l.query[3],l.query[3],l.query_pair_load) : 0;
      }
    }
  }
#endif
  uint32_t next_key[4];
  #pragma unroll
  for(int step=0;step<4;++step) {
    const int c=warp*8+qgroup,d=step*8+qpair;
    next_key[step]=c<l.keys
      ? load_pair(l.key_ptr+kb+d*l.key[2]+c*l.key[3],l.key[2],l.key_pair_load) : 0;
  }
  for(int col=warp*8;col<l.keys;col+=Warps*8) {
    uint32_t current_key[4];
    #pragma unroll
    for(int step=0;step<4;++step) {
      current_key[step]=next_key[step];
      const int c=col+Warps*8+qgroup,d=step*8+qpair;
      next_key[step]=c<l.keys
        ? load_pair(l.key_ptr+kb+d*l.key[2]+c*l.key[3],l.key[2],l.key_pair_load) : 0;
    }
    float acc[2][4]={{0.f,0.f,0.f,0.f},{0.f,0.f,0.f,0.f}};
    #pragma unroll
    for(int step=0;step<4;++step) {
      const auto k=current_key[step];
      #pragma unroll
      for(int qt=0;qt<2;++qt) {
#if LIFERNEL_SOFTMAX_PV_QUERY_SHARED_Q
        uint32_t a0,a1;
        const auto addr=static_cast<uint32_t>(__cvta_generic_to_shared(
            staged_query+(qt*16+qgroup)*40+step*8+qpair));
        // Volatile local loads keep this candidate's Q live set bounded;
        // exact BF16 bits, no conversion or changed MMA grouping.
        asm volatile("ld.shared.b32 %0, [%1];" : "=r"(a0) : "r"(addr) : "memory");
        asm volatile("ld.shared.b32 %0, [%1];" : "=r"(a1) : "r"(addr+8*40*2) : "memory");
#else
        const auto a0=query_fragments[qt][step][0],a1=query_fragments[qt][step][1];
#endif
        asm volatile("mma.sync.aligned.m16n8k8.row.col.f32.bf16.bf16.f32 "
                     "{%0,%1,%2,%3}, {%4,%5}, {%6}, {%0,%1,%2,%3};"
                     : "+f"(acc[qt][0]),"+f"(acc[qt][1]),"+f"(acc[qt][2]),"+f"(acc[qt][3])
                     : "r"(a0),"r"(a1),"r"(k));
      }
    }
    #pragma unroll
    for(int qt=0;qt<2;++qt) {
#if LIFERNEL_SOFTMAX_PV_QK_PAIRED_BIAS
      if constexpr(std::is_same<Mask,at::BFloat16>::value) {
        #pragma unroll
        for(int half=0;half<2;++half) {
          const int row=qt*16+qgroup+half*8,c=col+qpair;
          const auto bits=rounded_qk_bias_pair(acc[qt][half*2],acc[qt][half*2+1],mask,bias,
                                               l,b,h,q0+row,c,l.keys);
          if(c<l.keys)probabilities[row*stride+probability_column(c,input_p_residue)]=uint16_t(bits);
          if(c+1<l.keys)probabilities[row*stride+probability_column(c+1,input_p_residue)]=uint16_t(bits>>16);
        }
      } else
#endif
      {
        #pragma unroll
        for(int i=0;i<4;++i) {
          const int row=qt*16+qgroup+(i/2)*8,c=col+qpair+i%2,q=q0+row;
          if(c<l.keys) {
            auto rounded=__float2bfloat16_rn(acc[qt][i]);
            if(q<l.queries) {
              rounded=__float2bfloat16_rn(__bfloat162float(rounded)
                +float(mask[b*l.mask[0]+h*l.mask[1]+q*l.mask[2]+c*l.mask[3]]));
              rounded=__float2bfloat16_rn(__bfloat162float(rounded)
                +__bfloat162float(bias[b*l.bias[0]+h*l.bias[1]+q*l.bias[2]+c*l.bias[3]]));
            }
            probabilities[row*stride+probability_column(c,input_p_residue)]=__bfloat16_as_ushort(rounded);
          }
        }
      }
    }
  }
#elif LIFERNEL_SOFTMAX_PV_TILE_M==8
  // Compute K @ Q^T with the same D32 accumulation, then transpose only the
  // stored result. A m16n8 tile now represents 16 keys and 8 query rows.
  uint32_t q_fragments[4];
  #pragma unroll
  for(int step=0;step<4;++step) {
    const int row=q0+qgroup,d=step*8+qpair;
#if LIFERNEL_SOFTMAX_PV_PACKED_QK_LOAD
    q_fragments[step]=row<l.queries
      ? load_pair(query+qb+row*l.query[2]+d*l.query[3],l.query[3],l.query_pair_load) : 0;
#else
    q_fragments[step]=row<l.queries
      ? pack(query[qb+row*l.query[2]+d*l.query[3]],query[qb+row*l.query[2]+(d+1)*l.query[3]]) : 0;
#endif
  }
  for(int key0=warp*16;key0<l.keys;key0+=Warps*16) {
    float acc[4]={0.f,0.f,0.f,0.f};
    #pragma unroll
    for(int step=0;step<4;++step) {
      uint32_t a[2];
      #pragma unroll
      for(int half=0;half<2;++half) {
        const int k=key0+qgroup+half*8,d=step*8+qpair;
#if LIFERNEL_SOFTMAX_PV_PACKED_QK_LOAD
        a[half]=k<l.keys
          ? load_pair(l.key_ptr+kb+d*l.key[2]+k*l.key[3],l.key[2],l.key_pair_load) : 0;
#else
        a[half]=k<l.keys
          ? pack(l.key_ptr[kb+d*l.key[2]+k*l.key[3]],l.key_ptr[kb+(d+1)*l.key[2]+k*l.key[3]]) : 0;
#endif
      }
      asm volatile("mma.sync.aligned.m16n8k8.row.col.f32.bf16.bf16.f32 "
                   "{%0,%1,%2,%3}, {%4,%5}, {%6}, {%0,%1,%2,%3};"
                   : "+f"(acc[0]),"+f"(acc[1]),"+f"(acc[2]),"+f"(acc[3])
                   : "r"(a[0]),"r"(a[1]),"r"(q_fragments[step]));
    }
    #pragma unroll
    for(int i=0;i<4;++i) {
      const int k=key0+qgroup+(i/2)*8,r=qpair+i%2;
      if(k<l.keys)probabilities[r*stride+probability_column(k,input_p_residue)]=__bfloat16_as_ushort(__float2bfloat16_rn(acc[i]));
    }
  }
#else
  // Keep the arithmetic MMA tile at 16 rows, regardless of CTA row count.
  // Reuse fragment storage between row tiles rather than doubling registers.
#if LIFERNEL_SOFTMAX_PV_SPLIT_QK_ROWS
  constexpr int QKWarps=Warps/(TileM/16);
  const int qtile=(warp/QKWarps)*16;
  {
#else
  #pragma unroll 1
  for(int qtile=0;qtile<TileM;qtile+=16) {
#endif
#if LIFERNEL_SOFTMAX_PV_PRELOAD_Q
  // The experimental QK entry validates D32. Reuse the identical Q fragments
  // across all key tiles instead of issuing their global loads in every tile.
  uint32_t query_fragments[4][2];
  #pragma unroll
  for(int step=0;step<4;++step) {
#if LIFERNEL_SOFTMAX_PV_PACKED_QK_LOAD
    #pragma unroll
    for(int half=0;half<2;++half) {
      const int row=q0+qtile+qgroup+half*8,d=step*8+qpair;
      query_fragments[step][half]=row<l.queries
        ? load_pair(query+qb+row*l.query[2]+d*l.query[3],l.query[3],l.query_pair_load) : 0;
    }
#else
    uint16_t aa[4];
    #pragma unroll
    for(int i=0;i<4;++i) {
      int row=q0+qtile+qgroup+(i/2)*8,d=step*8+qpair+i%2;
      aa[i]=row<l.queries ? query[qb+row*l.query[2]+d*l.query[3]] : 0;
    }
    query_fragments[step][0]=pack(aa[0],aa[1]);
    query_fragments[step][1]=pack(aa[2],aa[3]);
#endif
  }
#endif
#if LIFERNEL_SOFTMAX_PV_SPLIT_QK_ROWS
  const int col_start=(warp%QKWarps)*8,col_step=QKWarps*8;
#else
  const int col_start=warp*8,col_step=Warps*8;
#endif
#if LIFERNEL_SOFTMAX_PV_WARP_STAGE_K
  uint16_t* kslots=probabilities+TileM*stride+warp*2*8*40;
  if(col_start<l.keys)
    copy_k_warp(kslots,l.key_ptr,col_start,l.keys,kb,l.key[3],l.key[2]);
#elif LIFERNEL_SOFTMAX_PV_PREFETCH_K
  // Independent register pipeline: load the next key tile before issuing the
  // current tile's MMA chain. No arithmetic, rounding or ownership changes.
  uint32_t next_key[4];
  #pragma unroll
  for(int step=0;step<4;++step) {
    const int c=col_start+qgroup,d=step*8+qpair;
    next_key[step]=c<l.keys
      ? load_pair(l.key_ptr+kb+d*l.key[2]+c*l.key[3],l.key[2],l.key_pair_load) : 0;
  }
#endif
  for(int col=col_start;col<l.keys;col+=col_step) {
#if LIFERNEL_SOFTMAX_PV_WARP_STAGE_K
    const int slot=((col-col_start)/col_step)%2;
#if __CUDA_ARCH__>=800
    asm volatile("cp.async.wait_group 0;" ::: "memory");
#endif
    __syncwarp();
    if(col+col_step<l.keys)
      copy_k_warp(kslots+(1-slot)*8*40,l.key_ptr,col+col_step,l.keys,kb,l.key[3],l.key[2]);
    const auto fragment=lifernel::detail::load_matrix_x4(
        kslots+slot*8*40+(lane%8)*40+(lane/8)*8);
    const uint32_t current_key[4]={fragment.x,fragment.y,fragment.z,fragment.w};
#elif LIFERNEL_SOFTMAX_PV_PREFETCH_K
    uint32_t current_key[4];
    #pragma unroll
    for(int step=0;step<4;++step) {
      current_key[step]=next_key[step];
      const int c=col+col_step+qgroup,d=step*8+qpair;
      next_key[step]=c<l.keys
        ? load_pair(l.key_ptr+kb+d*l.key[2]+c*l.key[3],l.key[2],l.key_pair_load) : 0;
    }
#endif
    float acc[4]={0.f,0.f,0.f,0.f};
#if LIFERNEL_SOFTMAX_PV_PRELOAD_Q
    #pragma unroll
    for(int base=0;base<32;base+=(LIFERNEL_SOFTMAX_PV_QK_MMA16 ? 16 : 8)) {
      uint16_t bb[2];
      auto a0=query_fragments[base/8][0],a1=query_fragments[base/8][1];
#else
    for(int base=0;base<l.qk_dim;base+=8) {
      uint16_t aa[4],bb[2];
      #pragma unroll
      for(int i=0;i<4;++i) {
        int row=q0+qtile+qgroup+(i/2)*8,d=base+qpair+i%2;
        aa[i]=row<l.queries && d<l.qk_dim ? query[qb+row*l.query[2]+d*l.query[3]] : 0;
      }
      auto a0=pack(aa[0],aa[1]),a1=pack(aa[2],aa[3]);
#endif
#if LIFERNEL_SOFTMAX_PV_PREFETCH_K
      const auto b0=current_key[base/8];
#elif LIFERNEL_SOFTMAX_PV_PACKED_QK_LOAD
      const int c=col+qgroup,d=base+qpair;
      const auto b0=c<l.keys
        ? load_pair(l.key_ptr+kb+d*l.key[2]+c*l.key[3],l.key[2],l.key_pair_load) : 0;
#else
      #pragma unroll
      for(int i=0;i<2;++i) {
        int c=col+qgroup,d=base+qpair+i;
        bb[i]=c<l.keys && d<l.qk_dim ? l.key_ptr[kb+d*l.key[2]+c*l.key[3]] : 0;
      }
      auto b0=pack(bb[0],bb[1]);
#endif
#if LIFERNEL_SOFTMAX_PV_QK_MMA16
      const auto a2=query_fragments[base/8+1][0],a3=query_fragments[base/8+1][1];
      const int next_c=col+qgroup,next_d=base+8+qpair;
#if LIFERNEL_SOFTMAX_PV_PREFETCH_K
      const auto b1=current_key[base/8+1];
#elif LIFERNEL_SOFTMAX_PV_PACKED_QK_LOAD
      const auto b1=next_c<l.keys
        ? load_pair(l.key_ptr+kb+next_d*l.key[2]+next_c*l.key[3],l.key[2],l.key_pair_load) : 0;
#else
      const auto b1=next_c<l.keys
        ? pack(l.key_ptr[kb+next_d*l.key[2]+next_c*l.key[3]],
               l.key_ptr[kb+(next_d+1)*l.key[2]+next_c*l.key[3]]) : 0;
#endif
      asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                   "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                   : "+f"(acc[0]),"+f"(acc[1]),"+f"(acc[2]),"+f"(acc[3])
                   : "r"(a0),"r"(a1),"r"(a2),"r"(a3),"r"(b0),"r"(b1));
#else
      asm volatile("mma.sync.aligned.m16n8k8.row.col.f32.bf16.bf16.f32 "
                   "{%0,%1,%2,%3}, {%4,%5}, {%6}, {%0,%1,%2,%3};"
                   : "+f"(acc[0]),"+f"(acc[1]),"+f"(acc[2]),"+f"(acc[3])
                   : "r"(a0),"r"(a1),"r"(b0));
#endif
    }
#if LIFERNEL_SOFTMAX_PV_QK_PAIRED_BIAS
    if constexpr(std::is_same<Mask,at::BFloat16>::value) {
      #if LIFERNEL_SOFTMAX_PV_QK_EPILOGUE_UNROLL==1
      #pragma unroll 1
      #else
      #pragma unroll
      #endif
      for(int half=0;half<2;++half) {
        const int row=qtile+qgroup+half*8,c=col+qpair;
        const auto bits=rounded_qk_bias_pair(acc[half*2],acc[half*2+1],mask,bias,
                                             l,b,h,q0+row,c,l.keys);
        // Probability layout may rotate the residual prefix. Never assume
        // adjacent logical columns are contiguous in that physical layout.
        if(c<l.keys)probabilities[row*stride+probability_column(c,input_p_residue)]=uint16_t(bits);
        if(c+1<l.keys)probabilities[row*stride+probability_column(c+1,input_p_residue)]=uint16_t(bits>>16);
      }
    } else
#endif
    {
    #pragma unroll
    for(int i=0;i<4;++i) {
      int row=qtile+qgroup+(i/2)*8,c=col+qpair+i%2;
      if(c<l.keys) {
        auto rounded=__float2bfloat16_rn(acc[i]);
#if LIFERNEL_SOFTMAX_PV_QK_BIAS
        // Preserve three distinct BF16 roundings: QK, mask add, bias add.
        // Only move elementwise work; the subsequent max/sum order is fixed.
        const int q=q0+row;
        if(q<l.queries) {
          const auto mo=b*l.mask[0]+h*l.mask[1]+q*l.mask[2]+c*l.mask[3];
          const auto bo=b*l.bias[0]+h*l.bias[1]+q*l.bias[2]+c*l.bias[3];
          rounded=__float2bfloat16_rn(__bfloat162float(rounded)+float(mask[mo]));
          rounded=__float2bfloat16_rn(__bfloat162float(rounded)+__bfloat162float(bias[bo]));
        }
#endif
        probabilities[row*stride+probability_column(c,input_p_residue)]=__bfloat16_as_ushort(rounded);
      }
    }
    }
  }
  }
#endif // 8-query transposed QK versus ordinary QK
  __syncthreads();
#endif
  if constexpr(Profile) {
    if(threadIdx.x==0)cycles[clock_offset+6]=clock64();
  }
#if LIFERNEL_SOFTMAX_PV_ROW_PAIR
  // Interleave two INDEPENDENT rows to expose instruction-level parallelism.
  // Each row retains the original lane assignment, serial i order, warp
  // reduction tree, exp and BF16 rounding. No cross-row reductions occur.
  for(int base=warp;base<TileM;base+=2*Warps) {
    unsigned long long phase_start=0;
    if constexpr(Profile)phase_start=clock64();
    float maximum[2]={-std::numeric_limits<float>::infinity(),
                       -std::numeric_limits<float>::infinity()};
    int64_t mask_base[2],bias_base[2];
    #pragma unroll
    for(int j=0;j<2;++j) {
      const int q=q0+base+j*Warps;
      mask_base[j]=b*l.mask[0]+h*l.mask[1]+q*l.mask[2];
      bias_base[j]=b*l.bias[0]+h*l.bias[1]+q*l.bias[2];
    }
    #pragma unroll
    for(int i=0;i<Iterations;++i) {
      const int k=lane+i*32;
      #pragma unroll
      for(int j=0;j<2;++j) {
        const int r=base+j*Warps,q=q0+r;
        float x=-std::numeric_limits<float>::infinity();
        if(q<l.queries && k<l.keys) {
          float score=__bfloat162float(__ushort_as_bfloat16(probabilities[r*stride+probability_column(k,input_p_residue)]));
#if LIFERNEL_SOFTMAX_PV_QK_BIAS
          x=score;
#else
          auto first=__float2bfloat16_rn(score+float(mask[mask_base[j]+k*l.mask[3]]));
          auto second=__float2bfloat16_rn(__bfloat162float(first)
              +__bfloat162float(bias[bias_base[j]+k*l.bias[3]]));
          x=__bfloat162float(second);
#endif
        }
        if(k<l.keys && !LIFERNEL_SOFTMAX_PV_QK_BIAS)
          probabilities[r*stride+probability_column(k,input_p_residue)]=__bfloat16_as_ushort(__float2bfloat16_rn(x));
        maximum[j]=maximum[j]>x ? maximum[j] : x;
      }
    }
    warp_reduce<float,2,32,Max>(maximum);
    if constexpr(Profile) {
      auto now=clock64();phase_ticks[0]+=now-phase_start;phase_start=now;
    }
    float sum[2]={0.f,0.f};
    #pragma unroll
    for(int i=0;i<Iterations;++i) {
      const int k=lane+i*32;
      #pragma unroll
      for(int j=0;j<2;++j) {
        const int r=base+j*Warps;
        float x=k<l.keys ? __bfloat162float(__ushort_as_bfloat16(probabilities[r*stride+probability_column(k,input_p_residue)]))
                        : -std::numeric_limits<float>::infinity();
        sum[j]+=std::exp(x-maximum[j]);
      }
    }
    warp_reduce<float,2,32,Add>(sum);
    if(lse && lane==0) {
      #pragma unroll
      for(int j=0;j<2;++j) {
        const int q=q0+base+j*Warps;
        if(q<l.queries)
          lse[(int64_t(bh)*l.queries)+q]=__fadd_rn(maximum[j],logf(sum[j]));
      }
    }
#if LIFERNEL_SOFTMAX_PV_INTERVAL_DIVIDE
    const lifernel::ReciprocalInterval reciprocal[2]={
        lifernel::reciprocal_interval(sum[0]),lifernel::reciprocal_interval(sum[1])};
#elif LIFERNEL_SOFTMAX_PV_GUARDED_DIVIDE
    const lifernel::RnReciprocal reciprocal[2]={
        lifernel::rn_reciprocal(sum[0]),lifernel::rn_reciprocal(sum[1])};
#endif
    if constexpr(Profile) {
      auto now=clock64();phase_ticks[1]+=now-phase_start;phase_start=now;
    }
    #pragma unroll
    for(int i=0;i<Iterations;++i) {
      const int k=lane+i*32;
      if(k<l.keys) {
        #pragma unroll
        for(int j=0;j<2;++j) {
          const int r=base+j*Warps,q=q0+r;
          float x=__bfloat162float(__ushort_as_bfloat16(probabilities[r*stride+probability_column(k,input_p_residue)]));
          float numerator=std::exp(x-maximum[j]);
          probabilities[r*stride+probability_column(k,input_p_residue)]=q<l.queries
#if LIFERNEL_SOFTMAX_PV_INTERVAL_DIVIDE
            ? lifernel::divide_bf16_interval(numerator,sum[j],reciprocal[j]).bits : 0;
#elif LIFERNEL_SOFTMAX_PV_GUARDED_DIVIDE
            ? lifernel::divide_bf16_guarded(numerator,sum[j],reciprocal[j]).bits : 0;
#else
            ? __bfloat16_as_ushort(__float2bfloat16_rn(numerator/sum[j])) : 0;
#endif
        }
      }
    }
    if constexpr(Profile)phase_ticks[2]+=clock64()-phase_start;
  }
#else
  for(int r=warp;r<TileM;r+=Warps) {
    unsigned long long phase_start=0;
    if constexpr(Profile) phase_start=clock64();
    int q=q0+r;
#if !LIFERNEL_SOFTMAX_PV_REMATERIALIZE || LIFERNEL_SOFTMAX_PV_CACHE_EXP
    float values[Iterations];
#endif
#if LIFERNEL_SOFTMAX_PV_CACHE_LOGITS
    // Two already-rounded logits per register, not a FP32 exp cache. Each
    // index is compile-time after unrolling; no additional shared/global array.
    uint32_t logit_bits[(Iterations+1)/2];
#endif
    const int64_t mask_base=b*l.mask[0]+h*l.mask[1]+q*l.mask[2];
    const int64_t bias_base=b*l.bias[0]+h*l.bias[1]+q*l.bias[2];
    float maximum[1]={-std::numeric_limits<float>::infinity()};
#if LIFERNEL_SOFTMAX_PV_PAIRED_BIAS
    if constexpr(std::is_same<Mask,at::BFloat16>::value && Iterations>=2) {
      // Pair successive iterations of the SAME lane, not adjacent lanes.
      // Each element still rounds after mask add and again after bias add.
      // Max visits i then i+1, preserving the original per-lane order/tree.
#if LIFERNEL_SOFTMAX_PV_BIAS_LOOP_UNROLL==0
      #pragma unroll
#elif LIFERNEL_SOFTMAX_PV_BIAS_LOOP_UNROLL==1
      // Bound the load live range; full unrolling can lose a resident CTA
      // despite fewer arithmetic instructions. No numerical order changes.
      #pragma unroll 1
#elif LIFERNEL_SOFTMAX_PV_BIAS_LOOP_UNROLL==2
      #pragma unroll 2
#else
      #pragma unroll 4
#endif
      for(int i=0;i<Iterations;i+=2) {
        uint16_t score_bits[2]={0,0},mask_bits[2]={0,0},bias_bits[2]={0,0};
        #pragma unroll
        for(int j=0;j<2;++j) {
          const int k=lane+(i+j)*32;
          if(q<l.queries && k<l.keys) {
            score_bits[j]=probabilities[r*stride+probability_column(k,input_p_residue)];
            mask_bits[j]=reinterpret_cast<const uint16_t*>(mask)[mask_base+k*l.mask[3]];
            bias_bits[j]=reinterpret_cast<const uint16_t*>(bias)[bias_base+k*l.bias[3]];
          }
        }
        const auto s=__halves2bfloat162(__ushort_as_bfloat16(score_bits[0]),__ushort_as_bfloat16(score_bits[1]));
        const auto m=__halves2bfloat162(__ushort_as_bfloat16(mask_bits[0]),__ushort_as_bfloat16(mask_bits[1]));
        const auto b2=__halves2bfloat162(__ushort_as_bfloat16(bias_bits[0]),__ushort_as_bfloat16(bias_bits[1]));
        const auto rounded=ordered_pair_bias(s,m,b2);
        const auto as_float=__bfloat1622float2(rounded);
        const float xs[2]={as_float.x,as_float.y};
        #pragma unroll
        for(int j=0;j<2;++j) {
          const int k=lane+(i+j)*32;
          const float x=q<l.queries && k<l.keys ? xs[j] : -std::numeric_limits<float>::infinity();
#if LIFERNEL_SOFTMAX_PV_CACHE_LOGITS
          const auto bits=__bfloat16_as_ushort(__float2bfloat16_rn(x));
          if(j==0)logit_bits[i/2]=bits;
          else logit_bits[i/2]|=uint32_t(bits)<<16;
#else
          if(k<l.keys)probabilities[r*stride+probability_column(k,input_p_residue)]=__bfloat16_as_ushort(__float2bfloat16_rn(x));
#endif
          maximum[0]=maximum[0]>x ? maximum[0] : x;
        }
      }
    } else
#endif
    {
    #pragma unroll
    for(int i=0;i<Iterations;++i) {
      int k=lane+i*32;
      float x=-std::numeric_limits<float>::infinity();
      if(q<l.queries && k<l.keys) {
#if LIFERNEL_SOFTMAX_PV_QK
        float score=__bfloat162float(__ushort_as_bfloat16(probabilities[r*stride+probability_column(k,input_p_residue)]));
#else
        float score=__bfloat162float(scores[(int64_t(bh)*l.queries+q)*l.keys+k]);
#endif
#if LIFERNEL_SOFTMAX_PV_QK_BIAS
        x=score;
#else
        auto first=__float2bfloat16_rn(score
                                     +float(mask[mask_base+k*l.mask[3]]));
        auto second=__float2bfloat16_rn(__bfloat162float(first)+__bfloat162float(bias[bias_base+k*l.bias[3]]));
        x=__bfloat162float(second);
#endif
      }
#if LIFERNEL_SOFTMAX_PV_REMATERIALIZE
#if LIFERNEL_SOFTMAX_PV_CACHE_LOGITS
      const auto bits=__bfloat16_as_ushort(__float2bfloat16_rn(x));
      if(i%2==0)logit_bits[i/2]=bits;
      else logit_bits[i/2]|=uint32_t(bits)<<16;
#else
      // In the epilogue variant the rounded bias result is already here.
      if(k<l.keys && !LIFERNEL_SOFTMAX_PV_QK_BIAS)
        probabilities[r*stride+probability_column(k,input_p_residue)]=__bfloat16_as_ushort(__float2bfloat16_rn(x));
#endif
#else
      values[i]=x;
#endif
      maximum[0]=maximum[0]>x ? maximum[0] : x;
    }
    }
    warp_reduce<float,1,32,Max>(maximum);
    if constexpr(Profile) {
      auto now=clock64(); phase_ticks[0]+=now-phase_start; phase_start=now;
    }
    float sum[1]={0.f};
    #pragma unroll
    for(int i=0;i<Iterations;++i) {
#if LIFERNEL_SOFTMAX_PV_REMATERIALIZE
      int k=lane+i*32;
#if LIFERNEL_SOFTMAX_PV_CACHE_LOGITS
      float x=k<l.keys ? __bfloat162float(__ushort_as_bfloat16(
          static_cast<uint16_t>(logit_bits[i/2]>>(16*(i%2)))))
                      : -std::numeric_limits<float>::infinity();
#else
      float x=k<l.keys ? __bfloat162float(__ushort_as_bfloat16(probabilities[r*stride+probability_column(k,input_p_residue)]))
                      : -std::numeric_limits<float>::infinity();
#endif
#if LIFERNEL_SOFTMAX_PV_CACHE_EXP
      // Keep the exact FP32 exp result until normalization. Unlike retaining
      // all logits, this array is not live during the bias/max phase.
      values[i]=std::exp(x-maximum[0]);
      sum[0]+=values[i];
#else
      sum[0]+=std::exp(x-maximum[0]);
#endif
#else
      values[i]=std::exp(values[i]-maximum[0]);
      sum[0]+=values[i];
#endif
    }
    warp_reduce<float,1,32,Add>(sum);
    if(lse && lane==0 && q<l.queries)
      lse[(int64_t(bh)*l.queries)+q]=__fadd_rn(maximum[0],logf(sum[0]));
#if LIFERNEL_SOFTMAX_PV_INTERVAL_DIVIDE
    const auto reciprocal=lifernel::reciprocal_interval(sum[0]);
#elif LIFERNEL_SOFTMAX_PV_GUARDED_DIVIDE
    const auto reciprocal=lifernel::rn_reciprocal(sum[0]);
#endif
    if constexpr(Profile) {
      auto now=clock64(); phase_ticks[1]+=now-phase_start; phase_start=now;
    }
#if LIFERNEL_SOFTMAX_PV_NORMALIZE_INTERIOR
    // A row is warp-uniform. Only its final key fragment can be partial.
    // Max/sum above are untouched; each output retains exp -> FP32 RN -> BF16 RN.
    if(q<l.queries) {
      const int full=l.keys/32;
      #pragma unroll 4
      for(int i=0;i<full;++i) {
        const int k=lane+i*32;
        const float x=__bfloat162float(__ushort_as_bfloat16(probabilities[r*stride+k]));
        const float numerator=std::exp(x-maximum[0]);
        probabilities[r*stride+k]=__bfloat16_as_ushort(__float2bfloat16_rn(numerator/sum[0]));
      }
      if(lane<l.keys%32) {
        const int k=lane+full*32;
        const float x=__bfloat162float(__ushort_as_bfloat16(probabilities[r*stride+k]));
        const float numerator=std::exp(x-maximum[0]);
        probabilities[r*stride+k]=__bfloat16_as_ushort(__float2bfloat16_rn(numerator/sum[0]));
      }
    } else {
      for(int k=lane;k<l.keys;k+=32)probabilities[r*stride+k]=0;
    }
#else
#if LIFERNEL_SOFTMAX_PV_NORMALIZE_UNROLL==0
    #pragma unroll
#elif LIFERNEL_SOFTMAX_PV_NORMALIZE_UNROLL==1
    #pragma unroll 1
#elif LIFERNEL_SOFTMAX_PV_NORMALIZE_UNROLL==2
    #pragma unroll 2
#else
    #pragma unroll 4
#endif
    for(int step=0;step<Iterations;++step) {
      // Normalized outputs are independent; only this final write walks
      // backwards. Max/sum reductions above retain their exact original order.
      constexpr bool Late=LIFERNEL_SOFTMAX_PV_LATE_P_LAYOUT && Strategy==2;
      const int i=Late ? Iterations-1-step : step;
      int k=lane+i*32;
      float numerator=0.f;
      if(k<l.keys) {
#if LIFERNEL_SOFTMAX_PV_REMATERIALIZE && !LIFERNEL_SOFTMAX_PV_CACHE_EXP
#if LIFERNEL_SOFTMAX_PV_CACHE_LOGITS
        float x=__bfloat162float(__ushort_as_bfloat16(
            static_cast<uint16_t>(logit_bits[i/2]>>(16*(i%2)))));
#else
        float x=__bfloat162float(__ushort_as_bfloat16(probabilities[r*stride+probability_column(k,input_p_residue)]));
#endif
        numerator=std::exp(x-maximum[0]);
#else
        numerator=values[i];
#endif
      }
      // The positive in-place shift can overwrite another lane's current
      // source. Finish every lane's read first, including out-of-range lanes.
      if constexpr(Late)__syncwarp();
      if(k<l.keys) {
        probabilities[r*stride+probability_column(k,p_residue)]=q<l.queries
#if LIFERNEL_SOFTMAX_PV_INTERVAL_DIVIDE
          ? lifernel::divide_bf16_interval(numerator,sum[0],reciprocal).bits : 0;
#elif LIFERNEL_SOFTMAX_PV_GUARDED_DIVIDE
          ? lifernel::divide_bf16_guarded(numerator,sum[0],reciprocal).bits : 0;
#else
          ? __bfloat16_as_ushort(__float2bfloat16_rn(numerator/sum[0])) : 0;
#endif
      }
    }
    #endif // LIFERNEL_SOFTMAX_PV_NORMALIZE_INTERIOR
    if constexpr(Profile) phase_ticks[2]+=clock64()-phase_start;
  }
#endif
  __syncthreads();

  if constexpr(Profile) {
    if(threadIdx.x==0)cycles[clock_offset+1]=clock64();
    __syncthreads();
  }

  const int group=lane/4,pair=2*(lane%4);
  const int64_t value_base=b*l.value[0]+h*l.value[1];
  const int residue=Strategy==2 ? pv_residue_extent(l.keys,l.pv_residue_tile) : 0;
#if LIFERNEL_SOFTMAX_PV_WARP_STAGE_V || LIFERNEL_SOFTMAX_PV_PAIR_STAGE_V
  if(warp<4*(TileM/16)) {
    const int col=(warp%4)*8,row_offset=(warp/4)*16;
    uint16_t* const stages=probabilities+TileM*stride+(warp%4)*2*64*8;
    float sums[2][4]={{0.f,0.f,0.f,0.f},{0.f,0.f,0.f,0.f}};
    Layout staged_layout=l;
    staged_layout.value[2]=8;staged_layout.value[3]=1;
    const int full_end=(l.keys/64)*64;
    for(int region=0;region<2;++region) {
      const int begin=region==0 ? (Strategy==3 ? full_end : 0) : (Strategy==2 ? residue : 0);
      const int end=region==0 ? (Strategy==2 ? residue : (Strategy==3 ? l.keys : 0))
                              : (Strategy==3 ? full_end : l.keys);
      if(begin>=end)continue;
      if(warp<4)
        copy_v_warp(stages,value,begin,end,value_base+col*l.value[3],l.value[2],l.value[3]);
      for(int chunk_base=begin;chunk_base<end;chunk_base+=64) {
        const int slot=((chunk_base-begin)/64)%2;
        uint16_t* staged_value=stages+slot*64*8;
        const int remaining=end-chunk_base,length=remaining<64 ? remaining : 64;
#if __CUDA_ARCH__>=800
        asm volatile("cp.async.wait_group 0;" ::: "memory");
#endif
        sync_v_consumers();
        if(warp<4 && chunk_base+64<end)
          copy_v_warp(stages+(1-slot)*64*8,value,chunk_base+64,end,
                      value_base+col*l.value[3],l.value[2],l.value[3]);
        if(length==64) {
          pv_complete_stage<Strategy,8>(probabilities,staged_value,sums,stride,row_offset,
                                        group,pair,0,chunk_base,p_residue);
        } else {
          for(int off=0;off<length;off+=16) {
            const int base=chunk_base+off,bound=chunk_base+length;
            float* s=sums[Strategy==1 || Strategy==3 ? (base/32)%2 : 0];
            if(off+8<length)
              pv_ordered_slice<false,16,false,true>(probabilities,staged_value,s,stride,row_offset,
                  group,pair,0,base,bound,-int64_t(chunk_base)*8,staged_layout,p_residue);
            else
              pv_ordered_slice<false,8>(probabilities,staged_value,s,stride,row_offset,
                  group,pair,0,base,bound,-int64_t(chunk_base)*8,staged_layout,p_residue);
          }
        }
        // Every consumer has finished before a producer may recycle this slot.
        sync_v_consumers();
      }
    }
    #pragma unroll
    for(int i=0;i<4;++i) {
      const int q=q0+row_offset+group+(i/2)*8,c=col+pair+i%2;
      const float x=Strategy==1 || Strategy==3 ? __fadd_rn(sums[0][i],sums[1][i]) : sums[0][i];
      if(q<l.queries)output[(int64_t(bh)*l.queries+q)*32+c]=__bfloat16_as_ushort(__float2bfloat16_rn(x));
    }
  }
#elif LIFERNEL_SOFTMAX_PV_STAGE_V
  // Cooperatively move larger V spans to amortize CTA barriers. Staging
  // boundaries NEVER cross or reorder the reference accumulation regions.
  uint16_t* staged_value=probabilities+TileM*stride;
  float sums[2][4]={{0.f,0.f,0.f,0.f},{0.f,0.f,0.f,0.f}};
  constexpr int StageRows=LIFERNEL_SOFTMAX_PV_STAGE_V_ROWS;
  Layout staged_layout=l;
  staged_layout.value[2]=40;staged_layout.value[3]=1;
  const int full_end=(l.keys/64)*64;
  for(int region=0;region<2;++region) {
    const int begin=region==0 ? (Strategy==3 ? full_end : 0) : (Strategy==2 ? residue : 0);
    const int end=region==0 ? (Strategy==2 ? residue : (Strategy==3 ? l.keys : 0))
                            : (Strategy==3 ? full_end : l.keys);
#if LIFERNEL_SOFTMAX_PV_ASYNC_STAGE_V
    if(begin>=end)continue;
    uint16_t* const stages=probabilities+TileM*stride;
    copy_v_stage<StageRows>(stages,value,begin,end,value_base,l.value[2],l.value[3]);
#endif
  for(int chunk_base=begin;chunk_base<end;chunk_base+=StageRows) {
    const int remaining=end-chunk_base,length=remaining<StageRows ? remaining : StageRows;
#if LIFERNEL_SOFTMAX_PV_ASYNC_STAGE_V
    const int slot=((chunk_base-begin)/StageRows)%2;
    staged_value=stages+slot*StageRows*40;
#if __CUDA_ARCH__>=800
    asm volatile("cp.async.wait_group 0;" ::: "memory");
#endif
    // Every producer waits for its own copies; the CTA barrier publishes all
    // producers' writes to the PV warps before they consume this slot.
    __syncthreads();
    if(chunk_base+StageRows<end)
      copy_v_stage<StageRows>(stages+(1-slot)*StageRows*40,value,
          chunk_base+StageRows,end,value_base,l.value[2],l.value[3]);
#else
    copy_v_stage<StageRows>(staged_value,value,chunk_base,end,value_base,l.value[2],l.value[3]);
    __syncthreads();
#endif
    if(warp<(TileM/16)*4) {
      const int col=(warp%4)*8,row_offset=(warp/4)*16;
#if LIFERNEL_SOFTMAX_PV_MMA16
#if LIFERNEL_SOFTMAX_PV_STAGE_FRAGMENT_PIPELINE
      if(length==64) {
        pv_complete_stage<Strategy>(probabilities,staged_value,sums,stride,row_offset,
                                    group,pair,col,chunk_base,p_residue);
      } else
#endif
      {
      for(int off=0;off<length;off+=16) {
        const int base=chunk_base+off,bound=chunk_base+length;
        float* s=sums[Strategy==1 || Strategy==3 ? (base/32)%2 : 0];
        // Subtracting the stage origin affects addresses only; probabilities
        // retain global K indexing and the reference family retains its order.
        if(off+8<length)
          pv_ordered_slice<false,16,false,LIFERNEL_SOFTMAX_PV_MATRIX_LOAD_V>(probabilities,staged_value,s,stride,row_offset,group,pair,col,
              base,bound,-int64_t(chunk_base)*40,staged_layout,p_residue);
        else
          pv_ordered_slice<false,8>(probabilities,staged_value,s,stride,row_offset,group,pair,col,
              base,bound,-int64_t(chunk_base)*40,staged_layout,p_residue);
      }
      }
#else
      for(int off=0;off<length;off+=8) {
        uint16_t aa[4],bb[2];
        #pragma unroll
        for(int i=0;i<4;++i) {
          int row=row_offset+group+(i/2)*8,k=off+pair+i%2;
          aa[i]=k<length ? probabilities[row*stride+chunk_base+k] : 0;
        }
        #pragma unroll
        for(int i=0;i<2;++i)bb[i]=staged_value[(off+pair+i)*40+col+group];
        auto a0=pack(aa[0],aa[1]),a1=pack(aa[2],aa[3]),b0=pack(bb[0],bb[1]);
        float* s=sums[Strategy==1 || Strategy==3 ? ((chunk_base+off)/32)%2 : 0];
        asm volatile("mma.sync.aligned.m16n8k8.row.col.f32.bf16.bf16.f32 "
                     "{%0,%1,%2,%3}, {%4,%5}, {%6}, {%0,%1,%2,%3};"
                     : "+f"(s[0]),"+f"(s[1]),"+f"(s[2]),"+f"(s[3])
                     : "r"(a0),"r"(a1),"r"(b0));
      }
#endif
    }
    __syncthreads();
  }
  }
  if(warp<(TileM/16)*4) {
    #pragma unroll
    for(int i=0;i<4;++i) {
      int q=q0+(warp/4)*16+group+(i/2)*8,c=(warp%4)*8+pair+i%2;
      float x=Strategy==1 || Strategy==3 ? __fadd_rn(sums[0][i],sums[1][i]) : sums[0][i];
      if(q<l.queries)output[(int64_t(bh)*l.queries+q)*32+c]=__bfloat16_as_ushort(__float2bfloat16_rn(x));
    }
  }
#else
  const int first_steps=(residue+7)/8;
  const int steps=first_steps+(l.keys-residue+7)/8;
#if LIFERNEL_SOFTMAX_PV_TILE_M==8
  for(int col=warp*16;col<l.dim;col+=Warps*16) {
    constexpr int row_offset=0;
#elif LIFERNEL_SOFTMAX_PV_TILE_M==32
  // Assign otherwise-idle PV warps to the second independent 16-row tile.
  const int column_tiles=(l.dim+7)/8;
  for(int job=warp;job<(TileM/16)*column_tiles;job+=Warps) {
    const int col=(job%column_tiles)*8,row_offset=(job/column_tiles)*16;
#else
  for(int col=warp*8;col<l.dim;col+=Warps*8) {
    constexpr int row_offset=0;
#endif
    float sums[2][4]={{0.f,0.f,0.f,0.f},{0.f,0.f,0.f,0.f}};
#if LIFERNEL_SOFTMAX_PV_MMA16
    if constexpr(Strategy==2) {
      pv_wide_region<Strategy,false>(probabilities,value,sums,stride,row_offset,
        group,pair,col,0,residue,value_base,l);
      pv_wide_region<Strategy,true>(probabilities,value,sums,stride,row_offset,
        group,pair,col,residue,l.keys,value_base,l);
    } else if constexpr(Strategy==3) {
      const int full_end=(l.keys/64)*64;
      pv_wide_region<Strategy,false>(probabilities,value,sums,stride,row_offset,
        group,pair,col,full_end,l.keys,value_base,l);
      pv_wide_region<Strategy,true>(probabilities,value,sums,stride,row_offset,
        group,pair,col,0,full_end,value_base,l);
    } else {
      pv_wide_region<Strategy,false>(probabilities,value,sums,stride,row_offset,
        group,pair,col,0,l.keys,value_base,l);
    }
#else
#if LIFERNEL_SOFTMAX_PV_PEEL_RESIDUE
    if constexpr(Strategy==2) {
      // Preserve the original residue-first slices, including zero padding
      // inside the final partial slice. The remaining K span is divisible by
      // 32, so every subsequent eight-element slice is full. No regrouping
      // of MMA operations or accumulator updates is performed.
      for(int base=0;base<residue;base+=8)
        pv_ordered_slice<false>(probabilities,value,sums[0],stride,row_offset,
          group,pair,col,base,residue,value_base,l);
      for(int base=residue;base<l.keys;base+=8)
        pv_ordered_slice<true>(probabilities,value,sums[0],stride,row_offset,
          group,pair,col,base,l.keys,value_base,l);
    } else if constexpr(Strategy==3) {
      // The numerical family fixes last-tail-first order. Separating its two
      // loops removes tail tests/address remapping from every full K slice.
      const int full_end=(l.keys/64)*64;
      for(int base=full_end;base<l.keys;base+=8)
        pv_ordered_slice<false>(probabilities,value,sums[(base/32)%2],stride,row_offset,
          group,pair,col,base,l.keys,value_base,l);
      for(int base=0;base<full_end;base+=8)
        pv_ordered_slice<true>(probabilities,value,sums[(base/32)%2],stride,row_offset,
          group,pair,col,base,full_end,value_base,l);
    } else {
#endif
#if LIFERNEL_SOFTMAX_PV_PV_PREFETCH>1
    // Issue independent global V fragment loads together, before the serial
    // MMA dependency chain consumes them. Only timing of reads changes; all
    // residue-first K slices and accumulator updates retain their order.
    for(int group_it=0;group_it<steps;group_it+=LIFERNEL_SOFTMAX_PV_PV_PREFETCH) {
      uint32_t value_fragments[LIFERNEL_SOFTMAX_PV_PV_PREFETCH];
      #pragma unroll
      for(int j=0;j<LIFERNEL_SOFTMAX_PV_PV_PREFETCH;++j) {
        const int it=group_it+j;
        const int base=pv_slice_base<Strategy>(it,first_steps,residue,l.keys);
        const int bound=pv_slice_bound<Strategy>(it,first_steps,residue,l.keys);
        uint16_t bb[2];
        #pragma unroll
        for(int i=0;i<2;++i) {
          const int k=base+pair+i,c=col+group;
          bb[i]=(it<steps && k<bound && c<l.dim)
            ? value[value_base+k*l.value[2]+c*l.value[3]] : 0;
        }
        value_fragments[j]=pack(bb[0],bb[1]);
      }
      #pragma unroll
      for(int j=0;j<LIFERNEL_SOFTMAX_PV_PV_PREFETCH;++j) {
        const int it=group_it+j;
        if(it>=steps)break;
#else
    for(int it=0;it<steps;++it) {
#endif
      const int base=pv_slice_base<Strategy>(it,first_steps,residue,l.keys);
      const int bound=pv_slice_bound<Strategy>(it,first_steps,residue,l.keys);
      uint16_t aa[4],bb[2];
      #pragma unroll
      for(int i=0;i<4;++i) {
        int r=row_offset+group+(i/2)*8,k=base+pair+i%2;
        aa[i]=k<bound ? probabilities[r*stride+probability_column(k,p_residue)] : 0;
      }
#if LIFERNEL_SOFTMAX_PV_PV_PREFETCH>1
      const auto a0=pack(aa[0],aa[1]),a1=pack(aa[2],aa[3]),b0=value_fragments[j];
#else
      #pragma unroll
      for(int i=0;i<2;++i) {
        int k=base+pair+i,c=col+group;
        bb[i]=(k<bound && c<l.dim) ? value[value_base+k*l.value[2]+c*l.value[3]] : 0;
      }
      auto a0=pack(aa[0],aa[1]),a1=pack(aa[2],aa[3]),b0=pack(bb[0],bb[1]);
#endif
      float* s=sums[Strategy==1 || Strategy==3 ? (base/32)%2 : 0];
      asm volatile("mma.sync.aligned.m16n8k8.row.col.f32.bf16.bf16.f32 "
                   "{%0,%1,%2,%3}, {%4,%5}, {%6}, {%0,%1,%2,%3};"
                   : "+f"(s[0]),"+f"(s[1]),"+f"(s[2]),"+f"(s[3])
                   : "r"(a0),"r"(a1),"r"(b0));
    }
#if LIFERNEL_SOFTMAX_PV_PV_PREFETCH>1
    }
#endif
#if LIFERNEL_SOFTMAX_PV_PEEL_RESIDUE
    }
#endif
#endif // LIFERNEL_SOFTMAX_PV_MMA16
    #pragma unroll
    for(int i=0;i<4;++i) {
#if LIFERNEL_SOFTMAX_PV_TILE_M==8
      int q=q0+pair+i%2,c=col+group+(i/2)*8;
#else
      int q=q0+row_offset+group+(i/2)*8,c=col+pair+i%2;
#endif
      float x=Strategy==1 || Strategy==3 ? __fadd_rn(sums[0][i],sums[1][i]) : sums[0][i];
      if(q<l.queries && c<l.dim)
        output[(int64_t(bh)*l.queries+q)*l.dim+c]=__bfloat16_as_ushort(__float2bfloat16_rn(x));
    }
  }
#endif
  if constexpr(Profile) {
    __syncthreads();
    if(threadIdx.x==0)cycles[clock_offset+2]=clock64();
    if(threadIdx.x==0) {
      for(int i=0;i<3;++i)cycles[clock_offset+3+i]=phase_ticks[i];
    }
  }
}

template<typename Mask,int LogK,int Strategy,bool Profile=false>
void launch(const at::Tensor& s,const at::Tensor& a,const at::Tensor& b,
            const at::Tensor& v,at::Tensor& out,Layout l,int64_t* cycles=nullptr,
            float* lse=nullptr) {
#if LIFERNEL_SOFTMAX_PV_PACKED_QK_LOAD
  l.query_pair_load=l.query[3]==1 && !(l.query[0]&1) && !(l.query[1]&1)
    && !(l.query[2]&1) && !(reinterpret_cast<uintptr_t>(s.data_ptr())&3);
  l.key_pair_load=l.key[2]==1 && !(l.key[0]&1) && !(l.key[1]&1)
    && !(l.key[3]&1) && !(reinterpret_cast<uintptr_t>(l.key_ptr)&3);
#endif
  const int shared=(LIFERNEL_SOFTMAX_PV_TILE_M*(((l.keys+31)/32)*32+8)
                    + (LIFERNEL_SOFTMAX_PV_STAGE_V ? LIFERNEL_SOFTMAX_PV_STAGE_V_ROWS*40
                       *(LIFERNEL_SOFTMAX_PV_ASYNC_STAGE_V ? 2 : 1) : 0))*int(sizeof(uint16_t));
  auto kernel=softmax_pv_kernel<Mask,LogK,Strategy,Profile,false>;
#if LIFERNEL_SOFTMAX_PV_QK && LIFERNEL_SOFTMAX_PV_PACKED_LAYOUT
  if(packed_layout_eligible(l))kernel=softmax_pv_kernel<Mask,LogK,Strategy,Profile,true>;
#endif
  if(shared>48*1024)
    C10_CUDA_CHECK(cudaFuncSetAttribute(kernel,
      cudaFuncAttributeMaxDynamicSharedMemorySize,shared));
  dim3 grid((l.queries+LIFERNEL_SOFTMAX_PV_TILE_M-1)/LIFERNEL_SOFTMAX_PV_TILE_M,s.size(0)*s.size(1));
#if LIFERNEL_SOFTMAX_PV_BATCH_TILE>1
  l.batch=s.size(0);
  const int lanes=std::min(l.batch,LIFERNEL_SOFTMAX_PV_BATCH_TILE);
  const int64_t blocks=int64_t((l.batch+lanes-1)/lanes)*lanes*l.heads*grid.x;
  TORCH_CHECK(blocks<=2147483647,"research swizzle exceeds grid limit");
  grid=dim3(static_cast<unsigned int>(blocks));
#endif
  kernel<<<grid,32*LIFERNEL_SOFTMAX_PV_WARPS,shared,at::cuda::getCurrentCUDAStream()>>>(
    reinterpret_cast<const __nv_bfloat16*>(s.data_ptr()),a.data_ptr<Mask>(),
    reinterpret_cast<const __nv_bfloat16*>(b.data_ptr()),reinterpret_cast<const uint16_t*>(v.data_ptr()),
    reinterpret_cast<uint16_t*>(out.data_ptr()),l,cycles,lse);
}

template<typename Mask,int Strategy,bool Profile=false>
void dispatch(const at::Tensor& s,const at::Tensor& a,const at::Tensor& b,
              const at::Tensor& v,at::Tensor& out,Layout l,int64_t* cycles=nullptr,
              float* lse=nullptr) {
  int log=5;
  while((1<<log)<l.keys)++log;
  #define CASE(L) case L: launch<Mask,L,Strategy,Profile>(s,a,b,v,out,l,cycles,lse); break
  switch(log) { CASE(5); CASE(6); CASE(7); CASE(8); CASE(9); CASE(10); CASE(11); }
  #undef CASE
}
}

#if !LIFERNEL_SOFTMAX_PV_QK
at::Tensor lifernel_softmax_pv_bf16_cuda(const at::Tensor& scores,const at::Tensor& mask,
                                      const at::Tensor& bias,const at::Tensor& value,int64_t strategy) {
  TORCH_CHECK(!scores.requires_grad() && !mask.requires_grad() && !bias.requires_grad() && !value.requires_grad(),
              "experimental forward only: backward is not implemented");
  TORCH_CHECK(scores.is_cuda() && mask.device()==scores.device() && bias.device()==scores.device()
              && value.device()==scores.device(),"one CUDA device required");
  TORCH_CHECK(scores.dim()==4 && scores.is_contiguous() && value.dim()==4,"score B,H,Q,K and value B,H,K,D required");
  TORCH_CHECK(scores.scalar_type()==at::kBFloat16 && bias.scalar_type()==at::kBFloat16 && value.scalar_type()==at::kBFloat16
              && (mask.scalar_type()==at::kFloat || mask.scalar_type()==at::kBFloat16),"BF16 scores/bias/value and FP32/BF16 mask required");
  TORCH_CHECK(value.size(0)==scores.size(0) && value.size(1)==scores.size(1) && value.size(2)==scores.size(3),"value shape mismatch");
  TORCH_CHECK(scores.size(0)>0 && scores.size(1)>0 && scores.size(0)*scores.size(1)<=65535
              && scores.size(2)>0 && scores.size(2)<=16384 && scores.size(3)>=32 && scores.size(3)<=2048
              && value.size(3)>0 && value.size(3)<=64,"outside experimental shape range");
  TORCH_CHECK(strategy>=0 && strategy<=3,"explicit strategy: serial=0, sliced32=1, residue32=2, sliced32_last_tail_first=3");
#if LIFERNEL_SOFTMAX_PV_STAGE_V
  TORCH_CHECK(strategy!=3,"last-tail-first is not implemented for shared-V staging");
#endif
  TORCH_CHECK(mask.dim()<=4 && bias.dim()<=4,"bias rank exceeds scores");
  Layout l{};
  l.heads=scores.size(1);l.queries=scores.size(2);l.keys=scores.size(3);l.dim=value.size(3);
  for(int i=0;i<4;++i) {
    l.value[i]=value.stride(i);
    for(int which=0;which<2;++which) {
      const auto& t=which ? bias : mask;
      int j=i-(4-t.dim());
      TORCH_CHECK(j<0 || t.size(j)==1 || t.size(j)==scores.size(i),"bias is not broadcastable");
      (which ? l.bias[i] : l.mask[i])=j<0 || t.size(j)==1 ? 0 : t.stride(j);
    }
  }
  c10::cuda::CUDAGuard guard(scores.device());
  auto out=at::empty({scores.size(0),scores.size(1),scores.size(2),value.size(3)},scores.options());
  #define RUN(S) if(mask.scalar_type()==at::kFloat) dispatch<float,S>(scores,mask,bias,value,out,l); else dispatch<at::BFloat16,S>(scores,mask,bias,value,out,l)
  switch(strategy) {case 0: RUN(0);break;case 1: RUN(1);break;case 2: RUN(2);break;case 3: RUN(3);break;}
  #undef RUN
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return out;
}
#endif
