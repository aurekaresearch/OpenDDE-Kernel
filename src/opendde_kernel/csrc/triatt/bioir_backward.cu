// SPDX-License-Identifier: Apache-2.0
// Dynamic-shape analytical derivative for the BioIR Triangle Attention bridge.
// The four GEMMs intentionally remain ATen/cuBLAS calls.  This prototype owns
// the numerically sensitive probability/softmax-derivative work and never
// specializes or recompiles for a particular sequence length.
#include <ATen/ATen.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <torch/library.h>
#include <cuda_runtime.h>

#include <cmath>
#include <tuple>

namespace {

__device__ __forceinline__ float warp_sum(float value) {
  #pragma unroll
  for (int offset = 16; offset > 0; offset >>= 1)
    value += __shfl_down_sync(0xffffffffu, value, offset);
  return value;
}

// One CTA owns one [outer, head, query] row.  Head dimensions in the current
// OpenDDE/BioIR contract are <=32, so the first warp computes delta without a
// temporary grad_output*output tensor.  All threads then cover arbitrary K.
template <typename scalar_t>
__global__ void probability_gradient_kernel(
    const scalar_t* score,
    const scalar_t* grad_probability,
    const float* bias,
    const bool* mask,
    const float* lse,
    const scalar_t* output,
    const scalar_t* grad_output,
    float* probability,
    float* grad_score,
    int64_t outer,
    int64_t heads,
    int64_t queries,
    int64_t keys,
    int64_t channels,
    float scale) {
  const int64_t row = int64_t(blockIdx.x);
  const int64_t query = row % queries;
  const int64_t head = (row / queries) % heads;
  const int64_t outer_index = row / (queries * heads);
  if (outer_index >= outer) return;

  __shared__ float delta_shared;
  float delta = 0.0f;
  if (threadIdx.x < 32) {
    for (int64_t channel = threadIdx.x; channel < channels; channel += 32) {
      const int64_t index = row * channels + channel;
      delta += float(grad_output[index]) * float(output[index]);
    }
    delta = warp_sum(delta);
    if (threadIdx.x == 0) delta_shared = delta;
  }
  __syncthreads();

  const float row_lse = lse[row];
  const int64_t score_base = row * keys;
  const int64_t bias_base = (head * queries + query) * keys;
  const int64_t mask_base = outer_index * keys;
  for (int64_t key = threadIdx.x; key < keys; key += blockDim.x) {
    const int64_t index = score_base + key;
    float p = 0.0f;
    if (mask[mask_base + key]) {
      // Keep the public analytical expression's three FP32 rounding points;
      // the explicit intrinsics prevent contraction into an FMA.
      const float scaled = __fmul_rn(float(score[index]), scale);
      const float logit = __fadd_rn(scaled, bias[bias_base + key]);
      p = expf(__fsub_rn(logit, row_lse));
    }
    probability[index] = p;
    grad_score[index] = p * (float(grad_probability[index]) - delta_shared);
  }
}

// BF16 fast path.  The QK and dO.V products are already BF16 outputs from
// Tensor-Core contractions.  Their storage is dead after this transform, so
// write the rounded P/dS values back in place and accumulate the only FP32
// consumer (shared-bias gradient) directly.  This avoids two FP32 O(N^3)
// workspaces, two casts, and a separate reduction launch.
__global__ void probability_gradient_bf16_inplace_kernel(
    at::BFloat16* score_probability,
    at::BFloat16* grad_probability_score,
    const float* bias,
    const bool* mask,
    const float* lse,
    const at::BFloat16* output,
    const at::BFloat16* grad_output,
    float* bias_grad,
    int64_t outer,
    int64_t heads,
    int64_t queries,
    int64_t keys,
    int64_t channels,
    float scale) {
  const int64_t row = int64_t(blockIdx.x);
  const int64_t query = row % queries;
  const int64_t head = (row / queries) % heads;
  const int64_t outer_index = row / (queries * heads);
  if (outer_index >= outer) return;

  __shared__ float delta_shared;
  float delta = 0.0f;
  if (threadIdx.x < 32) {
    for (int64_t channel = threadIdx.x; channel < channels; channel += 32) {
      const int64_t index = row * channels + channel;
      delta += float(grad_output[index]) * float(output[index]);
    }
    delta = warp_sum(delta);
    if (threadIdx.x == 0) delta_shared = delta;
  }
  __syncthreads();

  const float row_lse = lse[row];
  const int64_t score_base = row * keys;
  const int64_t bias_base = (head * queries + query) * keys;
  const int64_t mask_base = outer_index * keys;
  for (int64_t key = threadIdx.x; key < keys; key += blockDim.x) {
    const int64_t index = score_base + key;
    float probability = 0.0f;
    if (mask[mask_base + key]) {
      const float scaled = __fmul_rn(float(score_probability[index]), scale);
      const float logit = __fadd_rn(scaled, bias[bias_base + key]);
      probability = expf(__fsub_rn(logit, row_lse));
    }
    const float grad_score = probability *
        (float(grad_probability_score[index]) - delta_shared);
    score_probability[index] = at::BFloat16(probability);
#ifdef LIFERNEL_SCALE_FOLD_PROBE
    // dBias consumes dLogit, while dQ/dK consume dLogit * scale.  Fold the
    // latter into the BF16 contraction boundary and remove two O(N^2*D)
    // post-GEMM scale kernels.
    grad_probability_score[index] = at::BFloat16(grad_score * scale);
#else
    grad_probability_score[index] = at::BFloat16(grad_score);
#endif
    atomicAdd(bias_grad + bias_base + key, grad_score);
  }
}

// Reduce dBias atomic traffic without serializing the full outer dimension.
// One CTA owns four adjacent outer rows for a fixed [head, query]. Four warps
// reproduce the accepted per-row delta reduction; every key thread then
// processes those rows in order and contributes one local sum to dBias.
template <int OuterTile>
__global__ void probability_gradient_bf16_outer_tile_kernel(
    at::BFloat16* score_probability,
    at::BFloat16* grad_probability_score,
    const float* bias,
    const bool* mask,
    const float* lse,
    const at::BFloat16* output,
    const at::BFloat16* grad_output,
    float* bias_grad,
    int64_t outer,
    int64_t heads,
    int64_t queries,
    int64_t keys,
    int64_t channels,
    float scale) {
  const int64_t query = int64_t(blockIdx.x) % queries;
  const int64_t head = (int64_t(blockIdx.x) / queries) % heads;
  const int64_t outer_tile = int64_t(blockIdx.x) / (queries * heads);
  const int64_t outer_start = outer_tile * OuterTile;
  if (outer_start >= outer) return;

  __shared__ float deltas[OuterTile];
  const int warp = threadIdx.x / 32;
  const int lane = threadIdx.x % 32;
  if (warp < OuterTile) {
    const int64_t outer_index = outer_start + warp;
    float delta = 0.0f;
    if (outer_index < outer) {
      const int64_t row = (outer_index * heads + head) * queries + query;
      for (int64_t channel = lane; channel < channels; channel += 32) {
        const int64_t index = row * channels + channel;
        delta += float(grad_output[index]) * float(output[index]);
      }
    }
    delta = warp_sum(delta);
    if (lane == 0) deltas[warp] = delta;
  }
  __syncthreads();

  const int64_t bias_base = (head * queries + query) * keys;
  for (int64_t key = threadIdx.x; key < keys; key += blockDim.x) {
    float bias_sum = 0.0f;
    #pragma unroll
    for (int offset = 0; offset < OuterTile; ++offset) {
      const int64_t outer_index = outer_start + offset;
      if (outer_index >= outer) break;
      const int64_t row = (outer_index * heads + head) * queries + query;
      const int64_t index = row * keys + key;
      float probability = 0.0f;
      if (mask[outer_index * keys + key]) {
        const float scaled = __fmul_rn(float(score_probability[index]), scale);
        const float logit = __fadd_rn(scaled, bias[bias_base + key]);
        probability = expf(__fsub_rn(logit, lse[row]));
      }
      const float grad_score = probability *
          (float(grad_probability_score[index]) - deltas[offset]);
      score_probability[index] = at::BFloat16(probability);
#ifdef LIFERNEL_SCALE_FOLD_PROBE
      grad_probability_score[index] = at::BFloat16(grad_score * scale);
#else
      grad_probability_score[index] = at::BFloat16(grad_score);
#endif
      bias_sum += grad_score;
    }
    atomicAdd(bias_grad + bias_base + key, bias_sum);
  }
}

void validate(
    const at::Tensor& query,
    const at::Tensor& key,
    const at::Tensor& value,
    const at::Tensor& bias,
    const at::Tensor& mask,
    const at::Tensor& lse,
    const at::Tensor& output,
    const at::Tensor& grad_output) {
  TORCH_CHECK(query.is_cuda(), "native BioIR backward requires CUDA tensors");
  TORCH_CHECK(query.scalar_type() == at::kFloat ||
                  query.scalar_type() == at::kBFloat16,
              "native BioIR backward requires FP32 or BF16 projections");
  for (const auto& tensor : {key, value, output, grad_output}) {
    TORCH_CHECK(tensor.device() == query.device() &&
                    tensor.scalar_type() == query.scalar_type(),
                "projection/output tensors must share one CUDA dtype/device");
  }
  TORCH_CHECK(bias.device() == query.device() && bias.scalar_type() == at::kFloat &&
                  lse.device() == query.device() && lse.scalar_type() == at::kFloat,
              "bias and lse must be CUDA FP32 tensors on the projection device");
  TORCH_CHECK(mask.device() == query.device() && mask.scalar_type() == at::kBool,
              "mask must be CUDA bool on the same device");
  TORCH_CHECK(query.dim() == 4 && key.dim() == 4 && value.dim() == 4,
              "expected query/key/value [outer,heads,sequence,channels]");
  TORCH_CHECK(output.sizes() == query.sizes() && grad_output.sizes() == query.sizes(),
              "output and grad_output must match query");
  TORCH_CHECK(key.sizes() == value.sizes(), "key and value shapes must match");
  TORCH_CHECK(query.size(0) == key.size(0) && query.size(1) == key.size(1) &&
                  query.size(3) == key.size(3),
              "query/key outer, head and channel dimensions must match");
  TORCH_CHECK(bias.dim() == 3 && bias.size(0) == query.size(1) &&
                  bias.size(1) == query.size(2) && bias.size(2) == key.size(2),
              "bias must be [heads,queries,keys]");
  TORCH_CHECK(mask.dim() == 2 && mask.size(0) == query.size(0) &&
                  mask.size(1) == key.size(2),
              "mask must be [outer,keys]");
  TORCH_CHECK(lse.numel() == query.size(0) * query.size(1) * query.size(2),
              "lse must contain one value per attention row");
}

std::tuple<at::Tensor, at::Tensor, at::Tensor, at::Tensor>
native_bioir_backward_impl(
    const at::Tensor& query,
    const at::Tensor& key,
    const at::Tensor& value,
    const at::Tensor& bias,
    const at::Tensor& mask,
    const at::Tensor& lse,
    const at::Tensor& output,
    const at::Tensor& grad_output,
    double scale,
    bool outer_tile) {
  validate(query, key, value, bias, mask, lse, output, grad_output);
  const c10::cuda::CUDAGuard guard(query.device());
  // ATen handles arbitrary dense/non-dense projection layouts; the custom
  // row kernel receives compact rows so its indexing is independent of N.
  // Both products are dead after the pointwise derivative.  Transform them
  // in place: score -> probability and grad_probability -> grad_score.  This
  // removes two O(outer*heads*Q*K) allocations without changing operation
  // order or numerical semantics.
  auto probability = at::matmul(query, key.transpose(-1, -2));
  auto grad_score = at::matmul(grad_output, value.transpose(-1, -2));
  const auto compact_bias = bias.contiguous();
  const auto compact_mask = mask.contiguous();
  const auto compact_lse = lse.contiguous();
  const auto compact_output = output.contiguous();
  const auto compact_grad_output = grad_output.contiguous();

  const int64_t rows = query.size(0) * query.size(1) * query.size(2);
  TORCH_CHECK(rows <= 2147483647, "native BioIR backward launch grid is too large");
  auto stream = at::cuda::getCurrentCUDAStream(query.get_device());
  at::Tensor probability_float;
  at::Tensor grad_score_float;
  at::Tensor bias_grad;
#define LAUNCH(SCALAR) probability_gradient_kernel<SCALAR> \
      <<<static_cast<int>(rows), 256, 0, stream.stream()>>>( \
      probability.const_data_ptr<SCALAR>(), \
      grad_score.const_data_ptr<SCALAR>(), \
      compact_bias.const_data_ptr<float>(), \
      compact_mask.const_data_ptr<bool>(), \
      compact_lse.const_data_ptr<float>(), \
      compact_output.const_data_ptr<SCALAR>(), \
      compact_grad_output.const_data_ptr<SCALAR>(), \
      probability_float.mutable_data_ptr<float>(), \
      grad_score_float.mutable_data_ptr<float>(), \
      query.size(0), query.size(1), query.size(2), key.size(2), query.size(3), \
      static_cast<float>(scale))
  if (query.scalar_type() == at::kFloat) {
    probability_float = probability;
    grad_score_float = grad_score;
    LAUNCH(float);
    bias_grad = grad_score_float.sum(0);
  } else {
    bias_grad = at::zeros(
        {query.size(1), query.size(2), key.size(2)}, bias.options());
    if (outer_tile) {
      constexpr int kOuterTile = 4;
      const int64_t outer_tiles =
          (query.size(0) + kOuterTile - 1) / kOuterTile;
      const int64_t blocks = outer_tiles * query.size(1) * query.size(2);
      TORCH_CHECK(blocks <= 2147483647,
                  "native BioIR backward tile grid is too large");
      probability_gradient_bf16_outer_tile_kernel<kOuterTile>
          <<<static_cast<int>(blocks), 256, 0, stream.stream()>>>(
              probability.mutable_data_ptr<at::BFloat16>(),
              grad_score.mutable_data_ptr<at::BFloat16>(),
              compact_bias.const_data_ptr<float>(),
              compact_mask.const_data_ptr<bool>(),
              compact_lse.const_data_ptr<float>(),
              compact_output.const_data_ptr<at::BFloat16>(),
              compact_grad_output.const_data_ptr<at::BFloat16>(),
              bias_grad.mutable_data_ptr<float>(),
              query.size(0), query.size(1), query.size(2), key.size(2),
              query.size(3), static_cast<float>(scale));
    } else {
      probability_gradient_bf16_inplace_kernel
          <<<static_cast<int>(rows), 256, 0, stream.stream()>>>(
              probability.mutable_data_ptr<at::BFloat16>(),
              grad_score.mutable_data_ptr<at::BFloat16>(),
              compact_bias.const_data_ptr<float>(),
              compact_mask.const_data_ptr<bool>(),
              compact_lse.const_data_ptr<float>(),
              compact_output.const_data_ptr<at::BFloat16>(),
              compact_grad_output.const_data_ptr<at::BFloat16>(),
              bias_grad.mutable_data_ptr<float>(),
              query.size(0), query.size(1), query.size(2), key.size(2),
              query.size(3), static_cast<float>(scale));
    }
  }
#undef LAUNCH
  C10_CUDA_KERNEL_LAUNCH_CHECK();

  // BF16 Tensor-Core contractions retain FP32 probability/gradient statistics
  // for shared-bias reduction, matching Lifernel's analytical BF16 family.
  auto contraction_grad_score = query.scalar_type() == at::kFloat
      ? grad_score_float
      : grad_score;
  auto contraction_probability = query.scalar_type() == at::kFloat
      ? probability_float
      : probability;
  auto query_grad = at::matmul(contraction_grad_score, key);
#ifndef LIFERNEL_SCALE_FOLD_PROBE
  query_grad.mul_(scale);
#else
  if (query.scalar_type() == at::kFloat) query_grad.mul_(scale);
#endif
  auto key_grad = at::matmul(contraction_grad_score.transpose(-1, -2), query);
#ifndef LIFERNEL_SCALE_FOLD_PROBE
  key_grad.mul_(scale);
#else
  if (query.scalar_type() == at::kFloat) key_grad.mul_(scale);
#endif
  auto value_grad = at::matmul(
      contraction_probability.transpose(-1, -2), grad_output);
  return {query_grad, key_grad, value_grad, bias_grad};
}

std::tuple<at::Tensor, at::Tensor, at::Tensor, at::Tensor>
native_bioir_backward(
    const at::Tensor& query,
    const at::Tensor& key,
    const at::Tensor& value,
    const at::Tensor& bias,
    const at::Tensor& mask,
    const at::Tensor& lse,
    const at::Tensor& output,
    const at::Tensor& grad_output,
    double scale) {
  return native_bioir_backward_impl(
      query, key, value, bias, mask, lse, output, grad_output, scale, true);
}

std::tuple<at::Tensor, at::Tensor, at::Tensor, at::Tensor>
native_bioir_backward_outer_tile4(
    const at::Tensor& query,
    const at::Tensor& key,
    const at::Tensor& value,
    const at::Tensor& bias,
    const at::Tensor& mask,
    const at::Tensor& lse,
    const at::Tensor& output,
    const at::Tensor& grad_output,
    double scale) {
  return native_bioir_backward_impl(
      query, key, value, bias, mask, lse, output, grad_output, scale, true);
}

std::tuple<at::Tensor, at::Tensor, at::Tensor, at::Tensor>
native_bioir_backward_row_atomic(
    const at::Tensor& query,
    const at::Tensor& key,
    const at::Tensor& value,
    const at::Tensor& bias,
    const at::Tensor& mask,
    const at::Tensor& lse,
    const at::Tensor& output,
    const at::Tensor& grad_output,
    double scale) {
  return native_bioir_backward_impl(
      query, key, value, bias, mask, lse, output, grad_output, scale, false);
}

}  // namespace

#ifdef LIFERNEL_SCALE_FOLD_PROBE
TORCH_LIBRARY(lifernel_scale_fold_probe, m) {
  m.def("backward(Tensor query, Tensor key, Tensor value, Tensor bias, Tensor mask, "
        "Tensor lse, Tensor output, Tensor grad_output, float scale) "
        "-> (Tensor, Tensor, Tensor, Tensor)");
}

TORCH_LIBRARY_IMPL(lifernel_scale_fold_probe, CUDA, m) {
  m.impl("backward", &native_bioir_backward);
}
#else
TORCH_LIBRARY_FRAGMENT(lifernel_native_bioir, m) {
  m.def("backward(Tensor query, Tensor key, Tensor value, Tensor bias, Tensor mask, "
        "Tensor lse, Tensor output, Tensor grad_output, float scale) "
        "-> (Tensor, Tensor, Tensor, Tensor)");
  m.def("backward_outer_tile4(Tensor query, Tensor key, Tensor value, Tensor bias, "
        "Tensor mask, Tensor lse, Tensor output, Tensor grad_output, float scale) "
        "-> (Tensor, Tensor, Tensor, Tensor)");
  m.def("backward_row_atomic(Tensor query, Tensor key, Tensor value, Tensor bias, "
        "Tensor mask, Tensor lse, Tensor output, Tensor grad_output, float scale) "
        "-> (Tensor, Tensor, Tensor, Tensor)");
}

TORCH_LIBRARY_IMPL(lifernel_native_bioir, CUDA, m) {
  m.impl("backward", &native_bioir_backward);
  m.impl("backward_outer_tile4", &native_bioir_backward_outer_tile4);
  m.impl("backward_row_atomic", &native_bioir_backward_row_atomic);
}
#endif
