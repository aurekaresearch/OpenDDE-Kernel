// SPDX-License-Identifier: Apache-2.0
// Compatibility prototype: uses installed PyTorch warp-reduction helpers.
// PyTorch is BSD-3-Clause; provenance is in docs/SOURCE_MANIFEST.md.
#include <ATen/ATen.h>
#include <ATen/ops/_softmax.h>
#include <ATen/TensorIterator.h>
#include <ATen/native/cuda/Loops.cuh>
#include <ATen/cuda/CUDAContext.h>
#include <ATen/native/cuda/PersistentSoftmax.cuh>
#include <ATen/native/cuda/block_reduce.cuh>
#include <ATen/cuda/detail/IntegerDivider.cuh>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <cmath>
#include <algorithm>
#include <limits>

namespace {
struct BiasLayout {
  int dims;
  bool fast_index;
  int64_t sizes[8], first[8], second[8];
  at::cuda::detail::IntDivider<unsigned int> dividers[8];
};

struct BiasOffsets { int64_t first, second; };

__device__ BiasOffsets row_offsets(int64_t row, const BiasLayout& layout) {
  BiasOffsets result{0, 0};
  if (layout.fast_index) {
    unsigned int index = static_cast<unsigned int>(row);
    for (int d = layout.dims - 2; d >= 0; --d) {
      const auto dm = layout.dividers[d].divmod(index);
      result.first += int64_t(dm.mod) * layout.first[d];
      result.second += int64_t(dm.mod) * layout.second[d];
      index = dm.div;
    }
  } else {
    for (int d = layout.dims - 2; d >= 0; --d) {
      const auto coord = row % layout.sizes[d];
      result.first += coord * layout.first[d];
      result.second += coord * layout.second[d];
      row /= layout.sizes[d];
    }
  }
  return result;
}

// Reuse TensorIterator's general broadcast/vectorized launch machinery; the
// fused expression retains both public dtype-rounding points. This avoids a
// hand-written row loop serializing all columns through each warp.
template <typename scalar_t, typename bias_t>
void dispatch_add(const at::Tensor& s, const at::Tensor& a, const at::Tensor& b,
                  at::Tensor& out, BiasLayout layout) {
  auto iter = at::TensorIteratorConfig().check_all_same_dtype(false)
      .add_output(out).add_const_input(s).add_const_input(a).add_const_input(b).build();
  at::native::gpu_kernel(iter,
      [] GPU_LAMBDA(scalar_t score, bias_t first, scalar_t second) -> scalar_t {
        const scalar_t one = scalar_t(float(score) + float(first));
        return scalar_t(float(one) + float(second));
      });
}

// Materialize only the final, twice-rounded score buffer.  Compared with the
// public expression this removes the raw mask-bias tensor and the intermediate
// result of the first broadcast add.  Keeping Torch's row-softmax as the second
// stage preserves its reduction family while allowing this path to compete
// with the single-kernel warp implementation on wide rows.
template <typename scalar_t>
struct RawAddFunctor {
  float inf;

  __device__ __forceinline__ scalar_t operator()(
      scalar_t score, float mask_value, scalar_t second) const {
    const float first_bias = __fmul_rn(
        inf, __fsub_rn(mask_value, 1.0f));
    const scalar_t one = scalar_t(float(score) + first_bias);
    return scalar_t(float(one) + float(second));
  }
};

template <typename scalar_t>
void dispatch_raw_add(const at::Tensor& s, const at::Tensor& mask,
                      const at::Tensor& b, at::Tensor& out, float inf) {
  auto iter = at::TensorIteratorConfig().check_all_same_dtype(false)
      .add_output(out).add_const_input(s).add_const_input(mask)
      .add_const_input(b).build();
  at::native::gpu_kernel(iter, RawAddFunctor<scalar_t>{inf});
}

template <bool RawMask, typename bias_t>
__device__ __forceinline__ float load_first_bias(
    const bias_t* first, int64_t index, float inf) {
  const float value = static_cast<float>(first[index]);
  if constexpr (RawMask) {
    // Match eager ``inf * (mask - 1)`` with two explicit FP32 roundings.
    // Intrinsics prevent the compiler from contracting the pair into an FMA.
    return __fmul_rn(inf, __fsub_rn(value, 1.0f));
  }
  return value;
}

template <typename scalar_t, typename bias_t, int LogElements, bool RawMask>
__global__ __launch_bounds__(128, 6) void bias_softmax_warp(
    const scalar_t* scores, const bias_t* first, const scalar_t* second,
    scalar_t* out, int64_t rows, int n, BiasLayout layout, float inf) {
  constexpr int Power = 1 << LogElements;
  constexpr int Warp = Power < 32 ? Power : 32;
  constexpr int Iterations = Power / Warp;
  constexpr int Rows = Power <= 128 ? 2 : 1;
  const int64_t first_row = (int64_t(blockIdx.x) * blockDim.y + threadIdx.y) * Rows;
  float values[Rows][Iterations];
  float maxima[Rows];
  #pragma unroll
  for (int r = 0; r < Rows; ++r) {
    // Decode the broadcast batch/row once, not once for every register value.
    // The final score dimension is contiguous and therefore affine in col.
    const auto base = row_offsets(first_row + r, layout);
    #pragma unroll
    for (int k = 0; k < Iterations; ++k) {
      const int col = threadIdx.x + k * Warp;
      const int64_t index = (first_row + r) * n + col;
      float value = -std::numeric_limits<float>::infinity();
      if (first_row + r < rows && col < n) {
        // Both public in-place adds cast back to score dtype separately.
        const float first_bias = load_first_bias<RawMask>(
            first, base.first + col * layout.first[layout.dims - 1], inf);
        const scalar_t one = scalar_t(float(scores[index]) + first_bias);
        const scalar_t two = scalar_t(float(one) + float(second[base.second + col * layout.second[layout.dims - 1]]));
        value = float(two);
      }
      values[r][k] = value;
    }
    maxima[r] = values[r][0];
    #pragma unroll
    for (int k = 0; k < Iterations; ++k)
      maxima[r] = maxima[r] > values[r][k] ? maxima[r] : values[r][k];
  }
  warp_reduce<float, Rows, Warp, Max>(maxima);
  float sums[Rows] = {0.0f};
  #pragma unroll
  for (int r = 0; r < Rows; ++r) {
    #pragma unroll
    for (int k = 0; k < Iterations; ++k) {
      values[r][k] = std::exp(values[r][k] - maxima[r]);
      sums[r] += values[r][k];
    }
  }
  warp_reduce<float, Rows, Warp, Add>(sums);
  #pragma unroll
  for (int r = 0; r < Rows; ++r) {
    #pragma unroll
    for (int k = 0; k < Iterations; ++k) {
      const int col = threadIdx.x + k * Warp;
      if (first_row + r < rows && col < n)
        out[(first_row + r) * n + col] = scalar_t(sums[r] == 0
            ? std::numeric_limits<float>::quiet_NaN() : values[r][k] / sums[r]);
    }
  }
}

template <bool Maximum>
struct RowReduction {
  __device__ float combine(float a, float b) const {
    if constexpr (Maximum) return a < b ? b : a;
    return a + b;
  }
  __device__ float warp_shfl_down(float value, int offset) const {
    return WARP_SHFL_DOWN(value, offset);
  }
};

template <bool Maximum>
__device__ float reduce_row(float value, float* shared) {
  const float identity = Maximum ? -std::numeric_limits<float>::max() : 0.0f;
  const float result = at::native::cuda_utils::BlockReduce(
      value, RowReduction<Maximum>{}, identity, shared);
  if (threadIdx.x == 0) shared[0] = result;
  __syncthreads();
  return shared[0];
}

// Compatibility with Torch's register-family row reduction, not an online
// softmax approximation. Projection/score dtype is rounded before reduction.
template <typename scalar_t, typename bias_t, int Registers, bool RawMask>
__global__ void bias_softmax_block(
    const scalar_t* scores, const bias_t* first, const scalar_t* second,
    scalar_t* out, int n, BiasLayout layout, float inf) {
  __shared__ float shared[32];
  const int64_t row = blockIdx.x;
  const auto base = row_offsets(row, layout);
  float values[Registers];
  float maximum = -std::numeric_limits<float>::max();
  #pragma unroll
  for (int i = 0; i < Registers; ++i) {
    const int col = threadIdx.x + i * 1024;
    if (col < n) {
      const float first_bias = load_first_bias<RawMask>(
          first, base.first + col * layout.first[layout.dims-1], inf);
      const scalar_t a = scalar_t(float(scores[row*n+col]) + first_bias);
      const scalar_t b = scalar_t(float(a) + float(second[base.second+col*layout.second[layout.dims-1]]));
      values[i] = float(b);
      maximum = ::max(maximum, values[i]);
    }
  }
  maximum = reduce_row<true>(maximum, shared);
  float sum = 0.0f;
  #pragma unroll
  for (int i = 0; i < Registers; ++i)
    if (threadIdx.x + i * 1024 < n) sum += std::exp(values[i] - maximum);
  sum = reduce_row<false>(sum, shared);
  #pragma unroll
  for (int i = 0; i < Registers; ++i) {
    const int col = threadIdx.x + i * 1024;
    if (col < n) out[row*n+col] = scalar_t(std::exp(values[i] - maximum) / sum);
  }
}

template <typename scalar_t, typename bias_t, bool RawMask = false>
void dispatch(const at::Tensor& s, const at::Tensor& a, const at::Tensor& b,
              at::Tensor& out, BiasLayout layout, float inf = 0.0f) {
  const int n = s.size(-1);
  const int64_t rows = s.numel() / n;
  auto stream = at::cuda::getCurrentCUDAStream();
  if (n > 2048) {
    TORCH_CHECK(rows <= 2147483647, "bias softmax exceeds CUDA grid limit");
    #define BLOCK(R) case R: bias_softmax_block<scalar_t,bias_t,R,RawMask><<<rows,1024,0,stream>>>(s.data_ptr<scalar_t>(),a.data_ptr<bias_t>(),b.data_ptr<scalar_t>(),out.data_ptr<scalar_t>(),n,layout,inf); break
    switch ((n + 1023) / 1024) {
      BLOCK(3); BLOCK(4); BLOCK(5); BLOCK(6); BLOCK(7); BLOCK(8); BLOCK(9);
    }
    #undef BLOCK
    return;
  }
  int log = 0;
  while ((1 << log) < n) ++log;
  const int warp = std::min(1 << log, 32);
  const int row_pack = (1 << log) <= 128 ? 2 : 1;
  const dim3 threads(warp, 128 / warp);
  const int64_t blocks = (rows + threads.y * row_pack - 1) / (threads.y * row_pack);
  TORCH_CHECK(blocks <= 2147483647, "bias softmax exceeds CUDA grid limit");
  #define LAUNCH(L) case L: bias_softmax_warp<scalar_t, bias_t, L, RawMask><<<blocks, threads, 0, stream>>>(s.data_ptr<scalar_t>(), a.data_ptr<bias_t>(), b.data_ptr<scalar_t>(), out.data_ptr<scalar_t>(), rows, n, layout,inf); break
  switch(log) {
    LAUNCH(0); LAUNCH(1); LAUNCH(2); LAUNCH(3); LAUNCH(4); LAUNCH(5);
    LAUNCH(6); LAUNCH(7); LAUNCH(8); LAUNCH(9); LAUNCH(10); LAUNCH(11);
  }
  #undef LAUNCH
}
} // namespace

static at::Tensor bias_softmax_impl(const at::Tensor& s, const at::Tensor& a,
                                  const at::Tensor& b, bool split,
                                  bool raw_mask = false, double inf = 0.0) {
  TORCH_CHECK(s.is_cuda() && a.device() == s.device() && b.device() == s.device(),
              "bias_softmax requires one CUDA device");
  TORCH_CHECK(s.is_contiguous() && s.dim() >= 1 && s.dim() <= 8,
              "bias_softmax prototype requires contiguous scores, rank 1..8");
  TORCH_CHECK((s.scalar_type() == at::kFloat || s.scalar_type() == at::kBFloat16)
              && b.scalar_type() == s.scalar_type()
              && (a.scalar_type() == at::kFloat || a.scalar_type() == s.scalar_type()),
              "bias_softmax prototype requires FP32/BF16 scores, matching triangle bias and FP32/same-dtype mask bias");
  TORCH_CHECK(!raw_mask || a.scalar_type() == at::kFloat,
              "raw attention mask must be FP32");
  TORCH_CHECK(!raw_mask || std::isfinite(inf),
              "raw attention mask requires a finite inf value");
  TORCH_CHECK(s.size(-1) >= 1 && s.size(-1) <= 9216,
              "bias_softmax prototype supports K=1..9216; larger-row family is not implemented");
  TORCH_CHECK(a.dim() <= s.dim() && b.dim() <= s.dim(), "bias rank exceeds scores");
  BiasLayout layout{};
  layout.dims = s.dim();
  layout.fast_index = s.numel() / s.size(-1) <= 2147483639;
  for (int d = 0; d < s.dim(); ++d) {
    layout.sizes[d] = s.size(d);
    if (layout.fast_index && d < s.dim()-1)
      layout.dividers[d] = at::cuda::detail::IntDivider<unsigned int>(std::max<int64_t>(s.size(d), 1));
    for (int which = 0; which < 2; ++which) {
      const auto& t = which ? b : a;
      const int td = d - (s.dim() - t.dim());
      TORCH_CHECK(td < 0 || t.size(td) == 1 || t.size(td) == s.size(d), "bias is not broadcastable");
      const int64_t stride = td < 0 || t.size(td) == 1 ? 0 : t.stride(td);
      (which ? layout.second[d] : layout.first[d]) = stride;
    }
  }
  const c10::cuda::CUDAGuard guard(s.device());
  auto out = at::empty_like(s);
  if (!s.numel()) return out;
  if (split) {
    if (raw_mask) {
      if (s.scalar_type() == at::kFloat)
        dispatch_raw_add<float>(s, a, b, out, static_cast<float>(inf));
      else
        dispatch_raw_add<at::BFloat16>(s, a, b, out, static_cast<float>(inf));
    } else if (s.scalar_type() == at::kFloat) {
      dispatch_add<float,float>(s,a,b,out,layout);
    } else if (a.scalar_type() == at::kFloat) {
      dispatch_add<at::BFloat16,float>(s,a,b,out,layout);
    } else {
      dispatch_add<at::BFloat16,at::BFloat16>(s,a,b,out,layout);
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    // CUDA row softmax completes row statistics before writing each element.
    // The private buffer can therefore be both input and output: no extra
    // score-sized allocation and no mutation of caller-owned scores/biases.
    at::_softmax_out(out, out, -1, false);
    return out;
  }
  if (raw_mask) {
    if (s.scalar_type() == at::kFloat)
      dispatch<float,float,true>(s,a,b,out,layout,static_cast<float>(inf));
    else
      dispatch<at::BFloat16,float,true>(s,a,b,out,layout,static_cast<float>(inf));
  } else if (s.scalar_type() == at::kFloat) {
    dispatch<float,float>(s,a,b,out,layout);
  } else if (a.scalar_type() == at::kFloat) {
    dispatch<at::BFloat16,float>(s,a,b,out,layout);
  } else {
    dispatch<at::BFloat16,at::BFloat16>(s,a,b,out,layout);
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return out;
}

at::Tensor lifernel_bias_softmax_cuda(const at::Tensor& s, const at::Tensor& a,
                                    const at::Tensor& b) {
  return bias_softmax_impl(s,a,b,false);
}

at::Tensor lifernel_bias_softmax_split_cuda(const at::Tensor& s, const at::Tensor& a,
                                          const at::Tensor& b) {
  return bias_softmax_impl(s,a,b,true);
}

at::Tensor lifernel_mask_bias_softmax_cuda(
    const at::Tensor& s, const at::Tensor& mask,
    const at::Tensor& b, double inf) {
  return bias_softmax_impl(s,mask,b,false,true,inf);
}

at::Tensor lifernel_mask_bias_softmax_split_cuda(
    const at::Tensor& s, const at::Tensor& mask,
    const at::Tensor& b, double inf) {
  return bias_softmax_impl(s,mask,b,true,true,inf);
}
