// Host-side launch of the sm_80 triangle-attention forward (triattn_sm80.cuh): grid order, shared-memory opt-in, the hot pass and the
// unconditional SAFE (fix-list) pass.  Torch-free: plain CUDA runtime; errors are returned as cudaError_t.
//
//   Args a = ...;                       // pointers, element strides, B/N/H/S, staged bias, mask tables (or nullptr), fix buffer, lse (or nullptr), c1, dbg
//   cudaError_t e = triattn_sm80::launch<triattn_sm80::Hot<32, /*general=*/true, /*lse=*/false>>(a, stream, &stage_name);
//
// The caller owns: the staged bias (stage_bias_kernel), the mask tables (mask_or_kernel + mask_rows_kernel) when a mask is given, an
// int32 fix buffer of fix_elems<T>(a) entries whose [FIX_TILES] census it keeps across calls, and the output / lse buffers.
#pragma once
#include "triattn_sm80.cuh"
#include <algorithm>

namespace triattn_sm80 {

// Default (large-S) geometry per head dim: WR x QG warps, each owning 32 queries of RW consecutive pair rows (R = WR*RW rows per CTA,
// BM = 32*QG queries), ST ring slots of one 32-key half tile each ({bias box BM x 32 fp32 | K x R | V x R}), filled ST-2 halves ahead:
//   D=32: 2 x 4 warps x 2 rows (R=4, 128 q), 3 slots x 32 KB = 96 KB;   D=16: 2 x 4 warps x 1 row (R=2, 128 q), 4 slots x 20 KB = 80 KB, two CTAs
//   per SM (16 warps at <= 128 registers; serves transposed views at S > SMAX16 -- measured against the two-row form);
//   D=64: 1 x 4 warps x 1 row (R=1, 128 q), 3 slots x 24 KB = 72 KB, TWO CTAs per SM -- used only for transposed (long position stride)
//         operands at S > TS_SMAX64; everything else runs GeoS<64> below (2 x 2 warps, R=2 x 64 q, also two 4-warp CTAs per SM: measured
//         8-10 % faster than one 8-warp CTA of either tile shape at every N on A100-SXM4-80GB; see the maintainers' notes).
// Override at build time with -DTS_WR<D>= / -DTS_RW<D>= / -DTS_QG<D>= / -DTS_ST<D>= / -DTS_MINB<D>= (development A/B only).
// SM120 (RTX PRO Blackwell, cc 12.0) geometry: 99 KiB of opt-in shared memory per block and 100 KiB per SM, so every tile must stay
// below 99 KiB and two CTAs co-reside only below ~48 KiB.  The D=32 tiles keep the A100 large-S shape (2 x 4 warps x 2 rows, 3 slots,
// 96.4 KiB: eight warps per SM).  Measured on the RTX PRO 5000 at N = S = 1211, 16 heads, bf16, sustained clocks: 27.4 ms against
// 33.5 ms for the 2 x 2 warps x 2 rows tile this build used before (74 KiB, one CTA = four warps per SM), 29.2 ms for 3 x 4 warps x 1
// row (86 KiB), 31.1 ms for two 2 x 2 x 1 CTAs per SM (48 KiB each); the 4 x 4 x 1 tile (128 registers) spills.  Outputs bitwise equal.
// D=16 / D=64 take the 64-query tiles (not measured on this part).  SM80 geometry is unchanged.  Every value is an #ifndef default so
// the -DTS_* development overrides below still apply (TRIATTN_SM80_NVCC_FLAGS); the small-S D=32 tile has its own TS_S_*32 set.
#ifdef TS_SM120
#ifndef TS_MINB32
#define TS_MINB32 1
#endif
// D=32 small-S tile on SM120 = the large tile (2 x 4 warps x 2 rows, one CTA per SM): the 64-query tile (2 x 2 warps, 74 KiB) cannot
// co-reside twice within the SM's 100 KiB, so it runs four warps per SM and loses 15-25 % at every S measured (256..1000, 16 heads).
#ifndef TS_S_WR32
#define TS_S_WR32 2
#endif
#ifndef TS_S_RW32
#define TS_S_RW32 2
#endif
#ifndef TS_S_QG32
#define TS_S_QG32 4
#endif
#ifndef TS_S_ST32
#define TS_S_ST32 3
#endif
#ifndef TS_S_MINB32
#define TS_S_MINB32 1
#endif
#ifndef TS_QG16
#define TS_QG16 2
#endif
#ifndef TS_MINB16
#define TS_MINB16 1
#endif
#ifndef TS_QG64
#define TS_QG64 2
#endif
#ifndef TS_MINB64
#define TS_MINB64 1
#endif
#ifndef TS_S_MINB64
#define TS_S_MINB64 1
#endif
#endif
#ifndef TS_WR32
#define TS_WR32 2
#endif
#ifndef TS_RW32
#define TS_RW32 2
#endif
#ifndef TS_QG32
#define TS_QG32 4
#endif
#ifndef TS_ST32
#define TS_ST32 3
#endif
#ifndef TS_MINB32
#define TS_MINB32 1
#endif
#ifndef TS_WR16
#define TS_WR16 2
#endif
#ifndef TS_RW16
#define TS_RW16 1
#endif
#ifndef TS_QG16
#define TS_QG16 4
#endif
#ifndef TS_ST16
#define TS_ST16 4
#endif
#ifndef TS_MINB16
#define TS_MINB16 2
#endif
#ifndef TS_WR64
#define TS_WR64 1
#endif
#ifndef TS_RW64
#define TS_RW64 1
#endif
#ifndef TS_QG64
#define TS_QG64 4
#endif
#ifndef TS_ST64
#define TS_ST64 3
#endif
#ifndef TS_MINB64
#define TS_MINB64 2
#endif

template <int D> struct Geo;
template <> struct Geo<32> { static constexpr int WR = TS_WR32, RW = TS_RW32, QG = TS_QG32, ST = TS_ST32, MINB = TS_MINB32; };
template <> struct Geo<16> { static constexpr int WR = TS_WR16, RW = TS_RW16, QG = TS_QG16, ST = TS_ST16, MINB = TS_MINB16; };
template <> struct Geo<64> { static constexpr int WR = TS_WR64, RW = TS_RW64, QG = TS_QG64, ST = TS_ST64, MINB = TS_MINB64; };

// Small-S geometry: 64-query CTA tiles (QG = 2) cut the query padding of short sequences (S = 400: 448 instead of 512 rows computed) and
// give more, smaller CTAs (D=32/16: 4-warp CTAs, two per SM).  fwd uses it when S_q <= SMAX for any operand layout, and up to SMAX_ROWS
// when q/k/v rows are densely strided (position stride <= TS_DENSE_STRIDE elements: contiguous tensors and projection views, the packed
// q|k|v|gate projection included; transposed views at large
// S keep the 128-query tiles, whose half as many CTAs walk the long position stride).  Measured crossovers; 0 disables.
// "Densely strided" q/k/v rows: position stride <= TS_DENSE_STRIDE elements.  512 covered contiguous [.., S, D] operands and the
// per-head projection views of cuEquivariance's layout; OpenDDE-Kernel's inference path projects q|k|v|gate in one packed GEMM, whose
// per-tensor views have a position stride of 4 * H * D (2048 at H=16, D=32) and would otherwise take the 128-query tiles at S in
// (TS_SMAX, TS_SMAXROWS].  Measured on the A800-SXM4-80GB at N = S = 1211, 16 heads, D=32, packed-projection strides: the small-S
// geometry 29.0-29.4 ms vs the large 30.1-31.0 ms (mask / no mask), the same ordering the contiguous layout shows (28.1 vs 29.9);
// every other sm_80 geometry candidate (4/5 ring slots, 2-row CTAs, 8-row CTAs, 4 x 2 x 1 small tiles) was slower.  The row stride
// itself is irrelevant to the cp.async stream (every K/V row is one 2*D-byte segment either way); what the threshold really selects
// is the tile shape, so it includes the packed layout.  The transposed (ending-node) views keep their N*H*D-element stride.
#ifndef TS_DENSE_STRIDE
#define TS_DENSE_STRIDE 2048
#endif
#ifndef TS_SMAX32
#define TS_SMAX32 832
#endif
#ifndef TS_SMAXROWS32
#define TS_SMAXROWS32 1280
#endif
#ifndef TS_SMAX16
#define TS_SMAX16 1664
#endif
#ifndef TS_SMAXROWS16
#define TS_SMAXROWS16 (1 << 30)
#endif
#ifndef TS_SMAX64
#define TS_SMAX64 1408
#endif
#ifndef TS_SMAXROWS64
#define TS_SMAXROWS64 (1 << 30)
#endif
template <int D> struct GeoS;
#ifndef TS_S_WR32
#define TS_S_WR32 2
#endif
#ifndef TS_S_RW32
#define TS_S_RW32 2
#endif
#ifndef TS_S_QG32
#define TS_S_QG32 2
#endif
#ifndef TS_S_ST32
#define TS_S_ST32 3
#endif
#ifndef TS_S_MINB32
#define TS_S_MINB32 2
#endif
template <> struct GeoS<32> { static constexpr int WR = TS_S_WR32, RW = TS_S_RW32, QG = TS_S_QG32, ST = TS_S_ST32, MINB = TS_S_MINB32, SMAX = TS_SMAX32, SMAX_ROWS = TS_SMAXROWS32; };
template <> struct GeoS<16> { static constexpr int WR = 2, RW = 2, QG = 2, ST = 4, MINB = 2, SMAX = TS_SMAX16, SMAX_ROWS = TS_SMAXROWS16; };
// D=64 "small" geometry = the general one: 2 x 2 warps x 1 row (R=2 rows x 64 q), two CTAs per SM; fwd takes it for any layout up to
// S = TS_SMAX64 and for densely strided rows at every S (TS_SMAXROWS64).  Overridable for A/B work (-DTS_S_WR64= / -DTS_S_QG64= /
// -DTS_S_ST64= / -DTS_S_MINB64=).
#ifndef TS_S_WR64
#define TS_S_WR64 2
#endif
#ifndef TS_S_QG64
#define TS_S_QG64 2
#endif
#ifndef TS_S_ST64
#define TS_S_ST64 3
#endif
#ifndef TS_S_MINB64
#define TS_S_MINB64 2
#endif
template <> struct GeoS<64> { static constexpr int WR = TS_S_WR64, RW = 1, QG = TS_S_QG64, ST = TS_S_ST64, MINB = TS_S_MINB64, SMAX = TS_SMAX64, SMAX_ROWS = TS_SMAXROWS64; };

// The hot instantiations for head dim D (large-S and small-S geometry) and their SAFE partners (same geometry, general row kinds, same lse flag).
template <int D, bool GENERAL, bool LSE> using Hot   = Traits<D, Geo<D>::WR, Geo<D>::RW, Geo<D>::QG, Geo<D>::ST, false, GENERAL, LSE, Geo<D>::MINB>;
template <int D, bool GENERAL, bool LSE> using HotS  = Traits<D, GeoS<D>::WR, GeoS<D>::RW, GeoS<D>::QG, GeoS<D>::ST, false, GENERAL, LSE, GeoS<D>::MINB>;
template <int D, bool LSE>               using Safe  = Traits<D, Geo<D>::WR, Geo<D>::RW, Geo<D>::QG, Geo<D>::ST, true, true, LSE, 1>;
template <class T> using SafeOf = Traits<T::D, T::WR, T::RW, T::QG, T::STAGES, true, true, T::LSE, 1>;

template <class T> inline int q_tiles(const Args& a) { return (a.S_q + T::BM - 1) / T::BM; }
template <class T> inline int row_groups(const Args& a) { return (a.N + T::R - 1) / T::R; }
template <class T> inline long long n_cta_tiles(const Args& a) { return (long long)q_tiles<T>(a) * row_groups<T>(a) * a.B * a.H; }
template <class T> inline long long fix_elems(const Args& a) { return FIX_LIST + 3 * n_cta_tiles<T>(a); }   // int32 entries the fix buffer must hold
template <class T> constexpr int smem_bytes() { return T::SMEM_BYTES; }

// q-tile block of the CTA order: the staged-bias rows of qb q tiles (qb x BM x S64 x 4 B) stay within ~16 MB of L2 (PORTING.md 7).
#ifndef TS_QB_MB
#define TS_QB_MB 16          // staged-bias bytes per q-tile block of the CTA order (MB); development A/B only
#endif
template <class T> inline int qtile_block(const Args& a) {
  const long long per_qtile = (long long)T::BM * a.S64 * 4;
  return (int)std::max<long long>(1, std::min<long long>(q_tiles<T>(a), ((long long)TS_QB_MB << 20) / per_qtile));
}

namespace detail {
template <class T, bool kFix> inline cudaError_t opt_in_smem() {   // once per (instantiation, device): dynamic shared memory above 48 KB
  static bool done[64] = {};
  int dev = 0; cudaError_t e = cudaGetDevice(&dev); if (e != cudaSuccess) return e;
  if (dev >= 0 && dev < 64 && done[dev]) return cudaSuccess;
  const void* fn;
  if constexpr (kFix) fn = reinterpret_cast<const void*>(&fix_kernel<T>); else fn = reinterpret_cast<const void*>(&fwd_kernel<T>);   // (only the launched kernels get instantiated)
  e = cudaFuncSetAttribute(fn, cudaFuncAttributeMaxDynamicSharedMemorySize, T::SMEM_BYTES);
  if (e == cudaSuccess && dev >= 0 && dev < 64) done[dev] = true;
  return e;
}
inline int num_sms() {
  static int n[64] = {};
  int dev = 0; if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) return 108;
  if (n[dev] == 0 && cudaDeviceGetAttribute(&n[dev], cudaDevAttrMultiProcessorCount, dev) != cudaSuccess) n[dev] = 108;
  return n[dev];
}
}  // namespace detail

// launch<T>: fills the derived fields of a copy of `a` (n_ktiles, S128, S64, qb), clears this call's fix count, launches the hot pass
// over every CTA tile and then, unconditionally, the SAFE pass over the fix list (empty list = immediate exit; graph-capturable).
template <class T>
inline cudaError_t launch(const Args& a_in, cudaStream_t st, const char** stage = nullptr) {
  static_assert(!T::SAFE, "launch<> takes the hot instantiation; its SAFE partner is derived");
  using S = SafeOf<T>;
  Args a = a_in;
  a.n_ktiles = (a.S_kv + BN - 1) / BN;
  a.S64 = (a.S_kv + 63) / 64 * 64; a.S128 = (a.S_q + 127) / 128 * 128;
  if (a.qb <= 0) a.qb = qtile_block<T>(a);
  cudaError_t e;
  auto fail = [&](const char* w, cudaError_t err) { if (stage) *stage = w; return err; };
  if ((e = detail::opt_in_smem<T, false>()) != cudaSuccess) return fail("cudaFuncSetAttribute(hot)", e);
  if ((e = detail::opt_in_smem<S, true>()) != cudaSuccess) return fail("cudaFuncSetAttribute(safe)", e);
  if ((e = cudaMemsetAsync(a.fix + FIX_COUNT, 0, sizeof(int), st)) != cudaSuccess) return fail("memset(fix count)", e);   // this call's list; fix[FIX_TILES] (census) is the caller's
  const dim3 grid(q_tiles<T>(a), row_groups<T>(a), a.B * a.H), block(T::THREADS);
  fwd_kernel<T><<<grid, block, T::SMEM_BYTES, st>>>(a);
  if ((e = cudaGetLastError()) != cudaSuccess) return fail("hot pass launch", e);
  const long long nct = n_cta_tiles<T>(a);
  const int npers = (int)std::min<long long>(nct, detail::num_sms());
  fix_kernel<S><<<npers, dim3(S::THREADS), S::SMEM_BYTES, st>>>(a);
  if ((e = cudaGetLastError()) != cudaSuccess) return fail("safe pass launch", e);
  return cudaSuccess;
}

}  // namespace triattn_sm80
