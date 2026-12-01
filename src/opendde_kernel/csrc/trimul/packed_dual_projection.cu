// SPDX-License-Identifier: Apache-2.0
// Lifernel-owned inference path: one mature ATen/cuBLAS projection followed by
// one CUDA epilogue.  No cuEq source or runtime dependency is used.

#include <ATen/ATen.h>
#include <ATen/Functions.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <c10/util/BFloat16.h>

#include <cuda.h>
#include <cuda_runtime.h>

#include <vector>

namespace {

template <typename value_t, typename mask_t, typename intermediate_t,
          typename output_t>
__global__ void separate_gate_projection_epilogue(
    const value_t* gate_projection, const value_t* value_projection,
    const mask_t* mask, output_t* output,
    int64_t rows, int64_t channels) {
  const int64_t count = rows * channels;
  for (int64_t linear = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
       linear < count; linear += int64_t(blockDim.x) * gridDim.x) {
    const int64_t row = linear / channels;
    const float gate_float = 1.0f /
        (1.0f + ::expf(-static_cast<float>(gate_projection[linear])));
    const value_t gate = static_cast<value_t>(gate_float);
    const intermediate_t masked_gate = static_cast<intermediate_t>(
        static_cast<float>(mask[row]) * static_cast<float>(gate));
    output[linear] = static_cast<output_t>(
        static_cast<float>(masked_gate) *
        static_cast<float>(value_projection[linear]));
  }
}

template <typename value_t, typename mask_t, typename intermediate_t,
          typename output_t>
__global__ void separate_gate_projection_layout_epilogue(
    const value_t* gate_projection, const value_t* value_projection,
    const mask_t* mask, output_t* output,
    int64_t ni, int64_t nj, int64_t channels, int64_t batches,
    bool swapped, int64_t tiles_per_batch) {
  __shared__ output_t tile[32][33];
  const int64_t channel_tiles = (channels + 31) / 32;
  const int64_t batch = blockIdx.x / (tiles_per_batch * channel_tiles);
  if (batch >= batches) return;
  const int64_t spatial_tile =
      (blockIdx.x / channel_tiles) % tiles_per_batch;
  const int64_t channel_start = (blockIdx.x % channel_tiles) * 32;
  const int64_t spatial = ni * nj;
  const int64_t tiles_i = (ni + 31) / 32;
  const int64_t row_start =
      swapped ? (spatial_tile % tiles_i) * 32 : spatial_tile * 32;
  const int64_t column = swapped ? spatial_tile / tiles_i : 0;
  const int64_t rows = swapped ? ni : spatial;
  const bool valid_tile = swapped ? column < nj : row_start < rows;

  for (int offset = 0; offset < 32; offset += 8) {
    const int64_t row = row_start + threadIdx.y + offset;
    const int64_t channel = channel_start + threadIdx.x;
    if (valid_tile && row < rows && channel < channels) {
      const int64_t position = swapped ? row * nj + column : row;
      const int64_t linear = (batch * spatial + position) * channels + channel;
      const float gate_float = 1.0f /
          (1.0f + ::expf(-static_cast<float>(gate_projection[linear])));
      const value_t gate = static_cast<value_t>(gate_float);
      const intermediate_t masked_gate = static_cast<intermediate_t>(
          static_cast<float>(mask[batch * spatial + position]) *
          static_cast<float>(gate));
      tile[threadIdx.y + offset][threadIdx.x] = static_cast<output_t>(
          static_cast<float>(masked_gate) *
          static_cast<float>(value_projection[linear]));
    }
  }
  __syncthreads();
  for (int offset = 0; offset < 32; offset += 8) {
    const int64_t row = row_start + threadIdx.x;
    const int64_t channel = channel_start + threadIdx.y + offset;
    if (valid_tile && row < rows && channel < channels) {
      const int64_t packed_position = swapped ? column * ni + row : row;
      output[(batch * channels + channel) * spatial + packed_position] =
          tile[threadIdx.x][threadIdx.y + offset];
    }
  }
}

void validate(
    const at::Tensor& x, const at::Tensor& packed_weight,
    const at::Tensor& mask) {
  TORCH_CHECK(x.is_cuda(), "packed_dual_projection requires CUDA tensors");
  TORCH_CHECK(packed_weight.device() == x.device() && mask.device() == x.device(),
              "all tensors must be on the same CUDA device");
  TORCH_CHECK((x.scalar_type() == at::kFloat ||
                   x.scalar_type() == at::kBFloat16) &&
                  packed_weight.scalar_type() == x.scalar_type() &&
                  (mask.scalar_type() == at::kFloat ||
                   mask.scalar_type() == at::kBFloat16),
              "expected FP32/BF16 projections and an FP32/BF16 mask");
  TORCH_CHECK(x.scalar_type() == at::kBFloat16 ||
                  mask.scalar_type() == at::kFloat,
              "FP32 projection currently requires an FP32 mask");
  TORCH_CHECK(x.dim() >= 2 && packed_weight.dim() == 2 &&
                  mask.dim() == x.dim() - 1,
              "expected x[...,K], packed_weight[2C,K], mask[...]");
  TORCH_CHECK(packed_weight.size(0) % 2 == 0 &&
                  packed_weight.size(1) == x.size(-1) &&
                  mask.numel() == x.numel() / x.size(-1),
              "incompatible M/K/C dimensions");
  TORCH_CHECK(x.is_contiguous() && packed_weight.is_contiguous() &&
                  mask.is_contiguous(),
              "the prototype requires contiguous tensors");
}

}  // namespace

at::Tensor lifernel_packed_dual_projection_cuda(
    const at::Tensor& x, const at::Tensor& packed_weight,
    const at::Tensor& mask) {
  validate(x, packed_weight, mask);
  const c10::cuda::CUDAGuard guard(x.device());
  const int64_t rows = x.numel() / x.size(-1);
  const int64_t channels = packed_weight.size(0) / 2;
  // Preserve the two original GEMM shapes for every dtype/channel count.
  // Wider packed GEMM launches were faster for several C=64/128 cases but
  // changed FP32 results at C=32 and BF16 results for large M.
  auto gate_weight = packed_weight.narrow(0, 0, channels);
  auto projection_weight = packed_weight.narrow(0, channels, channels);
  auto gate_projection = at::linear(x, gate_weight);
  auto value_projection = at::linear(x, projection_weight);
  const auto projection_type = gate_projection.scalar_type();
  TORCH_CHECK(value_projection.scalar_type() == projection_type,
              "gate/value GEMMs must produce the same dtype");
  const bool promoted = projection_type == at::kBFloat16 &&
      mask.scalar_type() == at::kFloat;
  auto output = at::empty(
      {rows, channels}, promoted ? x.options().dtype(at::kFloat)
                                 : x.options().dtype(projection_type));
  auto stream = at::cuda::getCurrentCUDAStream(x.get_device());
  constexpr int threads = 256;
  const int64_t needed = (rows * channels + threads - 1) / threads;
  const int blocks = static_cast<int>(needed < 4096 ? needed : 4096);
  if (projection_type == at::kFloat) {
    separate_gate_projection_epilogue<float, float, float, float>
        <<<blocks, threads, 0, stream.stream()>>>(
            gate_projection.data_ptr<float>(), value_projection.data_ptr<float>(),
            mask.data_ptr<float>(),
            output.data_ptr<float>(), rows, channels);
  } else {
    if (mask.scalar_type() == at::kFloat) {
      separate_gate_projection_epilogue<c10::BFloat16, float, float, float>
        <<<blocks, threads, 0, stream.stream()>>>(
            gate_projection.data_ptr<c10::BFloat16>(),
            value_projection.data_ptr<c10::BFloat16>(),
            mask.data_ptr<float>(),
            output.data_ptr<float>(), rows, channels);
    } else {
      separate_gate_projection_epilogue<
          c10::BFloat16, c10::BFloat16, c10::BFloat16, c10::BFloat16>
        <<<blocks, threads, 0, stream.stream()>>>(
            gate_projection.data_ptr<c10::BFloat16>(),
            value_projection.data_ptr<c10::BFloat16>(),
            mask.data_ptr<c10::BFloat16>(),
            output.data_ptr<c10::BFloat16>(), rows, channels);
    }
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return output;
}

at::Tensor lifernel_packed_dual_projection_layout_cuda(
    const at::Tensor& x, const at::Tensor& packed_weight,
    const at::Tensor& mask, bool swapped) {
  validate(x, packed_weight, mask);
  TORCH_CHECK(x.dim() >= 3,
              "packed layout requires x[..., I, J, K]");
  TORCH_CHECK(mask.dim() == x.dim() - 1,
              "mask must match x without its channel dimension");
  for (int64_t dimension = 0; dimension < mask.dim(); ++dimension) {
    TORCH_CHECK(mask.size(dimension) == x.size(dimension),
                "mask must match every non-channel x dimension");
  }
  const c10::cuda::CUDAGuard guard(x.device());
  const int64_t channels = packed_weight.size(0) / 2;
  const int64_t ni = x.size(-3), nj = x.size(-2);
  const int64_t spatial = ni * nj;
  const int64_t batches = x.numel() / (spatial * x.size(-1));
  auto sizes = x.sizes().vec();
  sizes.back() = channels;
  std::vector<int64_t> strides(sizes.size());
  const int64_t d = static_cast<int64_t>(sizes.size());
  strides[d - 1] = spatial;
  strides[d - 2] = swapped ? ni : 1;
  strides[d - 3] = swapped ? 1 : nj;
  int64_t batch_stride = spatial * channels;
  for (int64_t dimension = d - 4; dimension >= 0; --dimension) {
    strides[dimension] = batch_stride;
    batch_stride *= sizes[dimension];
  }
  auto gate_weight = packed_weight.narrow(0, 0, channels);
  auto projection_weight = packed_weight.narrow(0, channels, channels);
  auto gate_projection = at::linear(x, gate_weight);
  auto value_projection = at::linear(x, projection_weight);
  const auto projection_type = gate_projection.scalar_type();
  TORCH_CHECK(value_projection.scalar_type() == projection_type,
              "gate/value GEMMs must produce the same dtype");
  const bool promoted = projection_type == at::kBFloat16 &&
      mask.scalar_type() == at::kFloat;
  auto output = at::empty_strided(
      sizes, strides, promoted ? x.options().dtype(at::kFloat)
                               : x.options().dtype(projection_type));
  const int64_t tiles = swapped
      ? ((ni + 31) / 32) * nj
      : (spatial + 31) / 32;
  const int64_t blocks = batches * tiles * ((channels + 31) / 32);
  TORCH_CHECK(blocks <= 2147483647,
              "packed projection launch grid exceeds CUDA limit");
  auto stream = at::cuda::getCurrentCUDAStream(x.get_device());
  const dim3 threads(32, 8);
  if (projection_type == at::kFloat) {
    separate_gate_projection_layout_epilogue<float, float, float, float>
        <<<blocks, threads, 0, stream.stream()>>>(
            gate_projection.data_ptr<float>(), value_projection.data_ptr<float>(),
            mask.data_ptr<float>(), output.data_ptr<float>(), ni, nj, channels,
            batches, swapped, tiles);
  } else if (mask.scalar_type() == at::kFloat) {
    separate_gate_projection_layout_epilogue<c10::BFloat16, float, float, float>
        <<<blocks, threads, 0, stream.stream()>>>(
            gate_projection.data_ptr<c10::BFloat16>(),
            value_projection.data_ptr<c10::BFloat16>(), mask.data_ptr<float>(),
            output.data_ptr<float>(), ni, nj, channels, batches, swapped, tiles);
  } else {
    separate_gate_projection_layout_epilogue<
        c10::BFloat16, c10::BFloat16, c10::BFloat16, c10::BFloat16>
        <<<blocks, threads, 0, stream.stream()>>>(
            gate_projection.data_ptr<c10::BFloat16>(),
            value_projection.data_ptr<c10::BFloat16>(),
            mask.data_ptr<c10::BFloat16>(), output.data_ptr<c10::BFloat16>(),
            ni, nj, channels, batches, swapped, tiles);
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return output;
}

at::Tensor lifernel_dual_projection_layout_cuda(
    const at::Tensor& x, const at::Tensor& gate_weight,
    const at::Tensor& projection_weight, const at::Tensor& mask,
    bool swapped, bool narrow_bf16_output) {
  TORCH_CHECK(x.is_cuda() && mask.is_cuda(),
              "dual_projection_layout requires CUDA tensors");
  TORCH_CHECK(gate_weight.dim() == 2 && projection_weight.dim() == 2 &&
                  gate_weight.sizes() == projection_weight.sizes(),
              "gate/projection weights must be equal-shaped matrices");
  TORCH_CHECK(gate_weight.is_cuda() && projection_weight.is_cuda() &&
                  gate_weight.device() == x.device() &&
                  projection_weight.device() == x.device(),
              "projection weights must be on x's CUDA device");
  TORCH_CHECK(gate_weight.scalar_type() == x.scalar_type() &&
                  projection_weight.scalar_type() == x.scalar_type(),
              "projection weights must match x dtype");
  TORCH_CHECK((x.scalar_type() == at::kFloat ||
                   x.scalar_type() == at::kBFloat16) &&
                  (mask.scalar_type() == at::kFloat ||
                   mask.scalar_type() == at::kBFloat16),
              "expected FP32/BF16 inputs and mask");
  TORCH_CHECK(x.scalar_type() == at::kBFloat16 ||
                  mask.scalar_type() == at::kFloat,
              "FP32 projection currently requires an FP32 mask");
  TORCH_CHECK(x.dim() >= 3 && mask.dim() == x.dim() - 1 &&
                  gate_weight.size(1) == x.size(-1),
              "expected x[...,I,J,K], weights[C,K], mask[...,I,J]");
  for (int64_t dimension = 0; dimension < mask.dim(); ++dimension) {
    TORCH_CHECK(mask.size(dimension) == x.size(dimension),
                "mask must match every non-channel x dimension");
  }
  TORCH_CHECK(x.is_contiguous() && gate_weight.is_contiguous() &&
                  projection_weight.is_contiguous() && mask.is_contiguous(),
              "dual projection inputs must be contiguous");

  const c10::cuda::CUDAGuard guard(x.device());
  const int64_t channels = gate_weight.size(0);
  const int64_t ni = x.size(-3), nj = x.size(-2);
  const int64_t spatial = ni * nj;
  const int64_t batches = x.numel() / (spatial * x.size(-1));
  auto sizes = x.sizes().vec();
  sizes.back() = channels;
  std::vector<int64_t> strides(sizes.size());
  const int64_t d = static_cast<int64_t>(sizes.size());
  strides[d - 1] = spatial;
  strides[d - 2] = swapped ? ni : 1;
  strides[d - 3] = swapped ? 1 : nj;
  int64_t batch_stride = spatial * channels;
  for (int64_t dimension = d - 4; dimension >= 0; --dimension) {
    strides[dimension] = batch_stride;
    batch_stride *= sizes[dimension];
  }
  auto gate_projection = at::linear(x, gate_weight);
  auto value_projection = at::linear(x, projection_weight);
  const auto projection_type = gate_projection.scalar_type();
  TORCH_CHECK(value_projection.scalar_type() == projection_type,
              "gate/value GEMMs must produce the same dtype");
  TORCH_CHECK(!narrow_bf16_output ||
                  (projection_type == at::kBFloat16 &&
                   mask.scalar_type() == at::kFloat),
              "narrow BF16 output requires BF16 projections and FP32 mask");
  const bool promoted = projection_type == at::kBFloat16 &&
      mask.scalar_type() == at::kFloat && !narrow_bf16_output;
  auto output = at::empty_strided(
      sizes, strides, promoted ? x.options().dtype(at::kFloat)
                               : x.options().dtype(projection_type));
  const int64_t tiles = swapped
      ? ((ni + 31) / 32) * nj
      : (spatial + 31) / 32;
  const int64_t blocks = batches * tiles * ((channels + 31) / 32);
  TORCH_CHECK(blocks <= 2147483647,
              "dual projection launch grid exceeds CUDA limit");
  auto stream = at::cuda::getCurrentCUDAStream(x.get_device());
  const dim3 threads(32, 8);
  if (projection_type == at::kFloat) {
    separate_gate_projection_layout_epilogue<float, float, float, float>
        <<<blocks, threads, 0, stream.stream()>>>(
            gate_projection.data_ptr<float>(), value_projection.data_ptr<float>(),
            mask.data_ptr<float>(), output.data_ptr<float>(), ni, nj, channels,
            batches, swapped, tiles);
  } else if (mask.scalar_type() == at::kFloat) {
    if (narrow_bf16_output) {
      separate_gate_projection_layout_epilogue<
          c10::BFloat16, float, float, c10::BFloat16>
          <<<blocks, threads, 0, stream.stream()>>>(
              gate_projection.data_ptr<c10::BFloat16>(),
              value_projection.data_ptr<c10::BFloat16>(), mask.data_ptr<float>(),
              output.data_ptr<c10::BFloat16>(), ni, nj, channels, batches,
              swapped, tiles);
    } else {
      separate_gate_projection_layout_epilogue<
          c10::BFloat16, float, float, float>
          <<<blocks, threads, 0, stream.stream()>>>(
              gate_projection.data_ptr<c10::BFloat16>(),
              value_projection.data_ptr<c10::BFloat16>(), mask.data_ptr<float>(),
              output.data_ptr<float>(), ni, nj, channels, batches, swapped, tiles);
    }
  } else {
    separate_gate_projection_layout_epilogue<
        c10::BFloat16, c10::BFloat16, c10::BFloat16, c10::BFloat16>
        <<<blocks, threads, 0, stream.stream()>>>(
            gate_projection.data_ptr<c10::BFloat16>(),
            value_projection.data_ptr<c10::BFloat16>(),
            mask.data_ptr<c10::BFloat16>(), output.data_ptr<c10::BFloat16>(),
            ni, nj, channels, batches, swapped, tiles);
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return output;
}
