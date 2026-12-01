// SPDX-License-Identifier: Apache-2.0

#include <ATen/ATen.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <tuple>

namespace {

constexpr int kThreads = 256;
constexpr int kWarps = kThreads / 32;
constexpr int kRowsPerTile = 16;
// A 32-row pitch made every lane of the row-wise warp access the same shared
// memory bank.  The extra element is structural: it turns the channel walk
// into a conflict-free stride while retaining coalesced global loads.
constexpr int kSharedRowStride = kRowsPerTile + 1;
constexpr int kParameterRowsPerTile = 256;
// Match the proven research reduction footprint: 16 channels x 256 rows keeps
// the two staged layouts at 16 KiB, allowing four resident CTAs on SM80.
constexpr int kParameterChannelsPerTile = 16;

__device__ __forceinline__ float warp_sum(float value) {
  for (int offset = 16; offset > 0; offset >>= 1) {
    value += __shfl_down_sync(0xffffffffu, value, offset);
  }
  return __shfl_sync(0xffffffffu, value, 0);
}

template <typename weight_t>
__device__ __forceinline__ float as_float(weight_t value) {
  return static_cast<float>(value);
}

template <typename weight_t>
__global__ void channel_major_layer_norm_forward_kernel(
    const __nv_bfloat16* input,
    const weight_t* weight,
    const weight_t* bias,
    __nv_bfloat16* output,
    float* mean,
    float* rstd,
    int64_t rows_per_batch,
    int64_t input_batch_stride,
    int channels,
    float eps) {
  extern __shared__ __nv_bfloat16 tile[];
  const int batch = blockIdx.x / ((rows_per_batch + kRowsPerTile - 1) /
                                  kRowsPerTile);
  const int tile_index = blockIdx.x % ((rows_per_batch + kRowsPerTile - 1) /
                                       kRowsPerTile);
  const int64_t row_start = static_cast<int64_t>(tile_index) * kRowsPerTile;
  const int64_t remaining_rows = rows_per_batch - row_start;
  const int valid_rows = static_cast<int>(
      remaining_rows < kRowsPerTile ? remaining_rows : kRowsPerTile);
  for (int linear = threadIdx.x; linear < channels * kRowsPerTile;
       linear += blockDim.x) {
    const int channel = linear / kRowsPerTile;
    const int row = linear % kRowsPerTile;
    __nv_bfloat16 value = __float2bfloat16(0.0f);
    if (row < valid_rows) {
      const int64_t input_offset =
          static_cast<int64_t>(batch) * input_batch_stride +
          static_cast<int64_t>(channel) * rows_per_batch + row_start + row;
      value = input[input_offset];
    }
    tile[channel * kSharedRowStride + row] = value;
  }
  __syncthreads();

  const int warp = threadIdx.x / 32;
  const int lane = threadIdx.x % 32;
  for (int row = warp; row < valid_rows; row += kWarps) {
    float sum = 0.0f;
    for (int channel = lane; channel < channels; channel += 32) {
      sum += __bfloat162float(tile[channel * kSharedRowStride + row]);
    }
    const float row_mean = warp_sum(sum) / static_cast<float>(channels);
    float variance_sum = 0.0f;
    for (int channel = lane; channel < channels; channel += 32) {
      const float centered =
          __bfloat162float(tile[channel * kSharedRowStride + row]) - row_mean;
      variance_sum += centered * centered;
    }
    const float row_rstd = rsqrtf(
        warp_sum(variance_sum) / static_cast<float>(channels) + eps);
    const int64_t global_row =
        static_cast<int64_t>(batch) * rows_per_batch + row_start + row;
    if (lane == 0) {
      mean[global_row] = row_mean;
      rstd[global_row] = row_rstd;
    }
    for (int channel = lane; channel < channels; channel += 32) {
      const float value =
          (__bfloat162float(tile[channel * kSharedRowStride + row]) - row_mean) *
              row_rstd * as_float(weight[channel]) +
          as_float(bias[channel]);
      output[global_row * channels + channel] = __float2bfloat16(value);
    }
  }
}

template <typename weight_t>
__global__ void channel_major_layer_norm_backward_kernel(
    const __nv_bfloat16* grad_output,
    const __nv_bfloat16* input,
    const weight_t* weight,
    const float* mean,
    const float* rstd,
    __nv_bfloat16* grad_input,
    int64_t rows_per_batch,
    int64_t input_batch_stride,
    int channels) {
  extern __shared__ __nv_bfloat16 shared[];
  __nv_bfloat16* input_tile = shared;
  __nv_bfloat16* grad_input_tile =
      shared + channels * kSharedRowStride;
  const int tiles_per_batch =
      static_cast<int>((rows_per_batch + kRowsPerTile - 1) / kRowsPerTile);
  const int batch = blockIdx.x / tiles_per_batch;
  const int tile_index = blockIdx.x % tiles_per_batch;
  const int64_t row_start = static_cast<int64_t>(tile_index) * kRowsPerTile;
  const int64_t remaining_rows = rows_per_batch - row_start;
  const int valid_rows = static_cast<int>(
      remaining_rows < kRowsPerTile ? remaining_rows : kRowsPerTile);
  for (int linear = threadIdx.x; linear < channels * kRowsPerTile;
       linear += blockDim.x) {
    const int channel = linear / kRowsPerTile;
    const int row = linear % kRowsPerTile;
    __nv_bfloat16 value = __float2bfloat16(0.0f);
    if (row < valid_rows) {
      const int64_t input_offset =
          static_cast<int64_t>(batch) * input_batch_stride +
          static_cast<int64_t>(channel) * rows_per_batch + row_start + row;
      value = input[input_offset];
    }
    input_tile[channel * kSharedRowStride + row] = value;
  }
  __syncthreads();

  const int warp = threadIdx.x / 32;
  const int lane = threadIdx.x % 32;
  for (int row = warp; row < valid_rows; row += kWarps) {
    const int64_t global_row =
        static_cast<int64_t>(batch) * rows_per_batch + row_start + row;
    const float row_mean = mean[global_row];
    const float row_rstd = rstd[global_row];
    float weighted_sum = 0.0f;
    float weighted_xhat_sum = 0.0f;
    for (int channel = lane; channel < channels; channel += 32) {
      const float dy =
          __bfloat162float(grad_output[global_row * channels + channel]);
      const float xhat =
          (__bfloat162float(input_tile[channel * kSharedRowStride + row]) -
           row_mean) *
          row_rstd;
      const float weighted = dy * as_float(weight[channel]);
      weighted_sum += weighted;
      weighted_xhat_sum += weighted * xhat;
    }
    const float mean_weighted =
        warp_sum(weighted_sum) / static_cast<float>(channels);
    const float mean_weighted_xhat =
        warp_sum(weighted_xhat_sum) / static_cast<float>(channels);
    for (int channel = lane; channel < channels; channel += 32) {
      const float dy =
          __bfloat162float(grad_output[global_row * channels + channel]);
      const float xhat =
          (__bfloat162float(input_tile[channel * kSharedRowStride + row]) -
           row_mean) *
          row_rstd;
      const float dx = row_rstd *
          (dy * as_float(weight[channel]) - mean_weighted -
           xhat * mean_weighted_xhat);
      grad_input_tile[channel * kSharedRowStride + row] =
          __float2bfloat16(dx);
    }
  }
  __syncthreads();

  for (int linear = threadIdx.x; linear < channels * kRowsPerTile;
       linear += blockDim.x) {
    const int channel = linear / kRowsPerTile;
    const int row = linear % kRowsPerTile;
    if (row < valid_rows) {
      const int64_t output_offset =
          static_cast<int64_t>(batch) * input_batch_stride +
          static_cast<int64_t>(channel) * rows_per_batch + row_start + row;
      grad_input[output_offset] =
          grad_input_tile[channel * kSharedRowStride + row];
    }
  }
}

// Parameter gradients have a different optimal tile from dX.  Staging both
// physical layouts once lets the load from [D, rows] and the load from
// [rows, D] remain coalesced; each warp then deterministically reduces four
// channels over 256 rows.  This removes the old 32-row partial tensor.
__global__ void channel_major_layer_norm_parameter_partial_kernel(
    const __nv_bfloat16* grad_output,
    const __nv_bfloat16* input,
    const float* mean,
    const float* rstd,
    float* partial_weight,
    float* partial_bias,
    int64_t total_rows,
    int64_t rows_per_batch,
    int64_t input_batch_stride,
    int channels) {
  extern __shared__ __nv_bfloat16 shared[];
  __nv_bfloat16* input_tile = shared;
  __nv_bfloat16* grad_tile =
      shared + kParameterChannelsPerTile * kParameterRowsPerTile;
  const int channel_start = blockIdx.x * kParameterChannelsPerTile;
  const int64_t row_start =
      static_cast<int64_t>(blockIdx.y) * kParameterRowsPerTile;
  const int valid_channels = min(
      kParameterChannelsPerTile, channels - channel_start);
  const int valid_rows = static_cast<int>(min(
      static_cast<int64_t>(kParameterRowsPerTile), total_rows - row_start));

  const int tile_elements =
      kParameterChannelsPerTile * kParameterRowsPerTile;
  // Input is physically [D, rows]: row is the coalesced dimension.
  for (int linear = threadIdx.x; linear < tile_elements;
       linear += blockDim.x) {
    const int local_channel = linear / kParameterRowsPerTile;
    const int local_row = linear % kParameterRowsPerTile;
    __nv_bfloat16 value = __float2bfloat16(0.0f);
    if (local_channel < valid_channels && local_row < valid_rows) {
      const int64_t global_row = row_start + local_row;
      const int64_t batch = global_row / rows_per_batch;
      const int64_t row_in_batch = global_row - batch * rows_per_batch;
      value = input[
          batch * input_batch_stride +
          static_cast<int64_t>(channel_start + local_channel) *
              rows_per_batch +
          row_in_batch];
    }
    input_tile[linear] = value;
  }
  // dY is [rows, D]: channel is the coalesced dimension.
  for (int linear = threadIdx.x; linear < tile_elements;
       linear += blockDim.x) {
    const int local_row = linear / kParameterChannelsPerTile;
    const int local_channel = linear % kParameterChannelsPerTile;
    __nv_bfloat16 value = __float2bfloat16(0.0f);
    if (local_channel < valid_channels && local_row < valid_rows) {
      value = grad_output[
          (row_start + local_row) * channels + channel_start + local_channel];
    }
    grad_tile[
        local_channel * kParameterRowsPerTile + local_row] = value;
  }
  __syncthreads();

  const int warp = threadIdx.x / 32;
  const int lane = threadIdx.x % 32;
  for (int local_channel = warp; local_channel < valid_channels;
       local_channel += kWarps) {
    float dw = 0.0f;
    float db = 0.0f;
    for (int local_row = lane; local_row < valid_rows; local_row += 32) {
      const int64_t global_row = row_start + local_row;
      const float dy = __bfloat162float(
          grad_tile[local_channel * kParameterRowsPerTile + local_row]);
      const float x = __bfloat162float(
          input_tile[local_channel * kParameterRowsPerTile + local_row]);
      const float xhat = (x - mean[global_row]) * rstd[global_row];
      dw += dy * xhat;
      db += dy;
    }
    dw = warp_sum(dw);
    db = warp_sum(db);
    if (lane == 0) {
      const int channel = channel_start + local_channel;
      const int64_t partial_offset =
          static_cast<int64_t>(blockIdx.y) * channels + channel;
      partial_weight[partial_offset] = dw;
      partial_bias[partial_offset] = db;
    }
  }
}

template <typename weight_t>
__global__ void channel_major_layer_norm_reduce_parameters_kernel(
    const float* partial_weight,
    const float* partial_bias,
    weight_t* grad_weight,
    weight_t* grad_bias,
    int blocks) {
  const int channel = blockIdx.x;
  float dw = 0.0f;
  float db = 0.0f;
  for (int index = threadIdx.x; index < blocks; index += blockDim.x) {
    dw += partial_weight[static_cast<int64_t>(index) * gridDim.x + channel];
    db += partial_bias[static_cast<int64_t>(index) * gridDim.x + channel];
  }
  __shared__ float weight_sums[kThreads];
  __shared__ float bias_sums[kThreads];
  weight_sums[threadIdx.x] = dw;
  bias_sums[threadIdx.x] = db;
  __syncthreads();
  for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
    if (threadIdx.x < stride) {
      weight_sums[threadIdx.x] += weight_sums[threadIdx.x + stride];
      bias_sums[threadIdx.x] += bias_sums[threadIdx.x + stride];
    }
    __syncthreads();
  }
  if (threadIdx.x == 0) {
    grad_weight[channel] = static_cast<weight_t>(weight_sums[0]);
    grad_bias[channel] = static_cast<weight_t>(bias_sums[0]);
  }
}

void validate_channel_major(
    const at::Tensor& input,
    const at::Tensor& weight,
    const at::Tensor& bias) {
  TORCH_CHECK(input.is_cuda(), "channel-major LayerNorm requires CUDA input");
  TORCH_CHECK(input.scalar_type() == at::kBFloat16, "only BF16 is supported");
  TORCH_CHECK(input.dim() == 4, "expected logical [B,I,J,D]");
  TORCH_CHECK(weight.is_cuda() && bias.is_cuda(), "parameters must be CUDA tensors");
  TORCH_CHECK(weight.scalar_type() == bias.scalar_type(), "parameter dtypes differ");
  TORCH_CHECK(
      weight.scalar_type() == at::kFloat || weight.scalar_type() == at::kBFloat16,
      "parameters must be FP32 or BF16");
  TORCH_CHECK(weight.numel() == input.size(-1), "invalid weight width");
  TORCH_CHECK(bias.numel() == input.size(-1), "invalid bias width");
  const int64_t rows = input.size(1) * input.size(2);
  TORCH_CHECK(input.stride(2) == 1, "J must be physically contiguous");
  TORCH_CHECK(input.stride(3) == rows, "expected physical [B,D,I,J]");
  TORCH_CHECK(input.size(-1) <= 384, "current kernel supports D <= 384");
}

}  // namespace

std::tuple<at::Tensor, at::Tensor, at::Tensor>
lifernel_channel_major_layer_norm_forward_cuda(
    const at::Tensor& input,
    const at::Tensor& weight,
    const at::Tensor& bias,
    double eps) {
  validate_channel_major(input, weight, bias);
  const int channels = static_cast<int>(input.size(-1));
  const int64_t rows_per_batch = input.size(1) * input.size(2);
  const int blocks_per_batch =
      static_cast<int>((rows_per_batch + kRowsPerTile - 1) / kRowsPerTile);
  const int blocks = static_cast<int>(input.size(0)) * blocks_per_batch;
  auto output = at::empty(input.sizes(), input.options());
  auto stats_options = input.options().dtype(at::kFloat);
  auto mean = at::empty({input.size(0) * rows_per_batch}, stats_options);
  auto rstd = at::empty_like(mean);
  const auto stream = at::cuda::getCurrentCUDAStream();
  const size_t shared_bytes =
      static_cast<size_t>(channels) * kSharedRowStride *
      sizeof(__nv_bfloat16);
  if (weight.scalar_type() == at::kFloat) {
    channel_major_layer_norm_forward_kernel<float>
        <<<blocks, kThreads, shared_bytes, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(input.data_ptr()),
            weight.data_ptr<float>(), bias.data_ptr<float>(),
            reinterpret_cast<__nv_bfloat16*>(output.data_ptr()),
            mean.data_ptr<float>(), rstd.data_ptr<float>(), rows_per_batch,
            input.stride(0), channels, static_cast<float>(eps));
  } else {
    channel_major_layer_norm_forward_kernel<at::BFloat16>
        <<<blocks, kThreads, shared_bytes, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(input.data_ptr()),
            weight.data_ptr<at::BFloat16>(), bias.data_ptr<at::BFloat16>(),
            reinterpret_cast<__nv_bfloat16*>(output.data_ptr()),
            mean.data_ptr<float>(), rstd.data_ptr<float>(), rows_per_batch,
            input.stride(0), channels, static_cast<float>(eps));
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return {output, mean, rstd};
}

std::tuple<at::Tensor, at::Tensor, at::Tensor>
lifernel_channel_major_layer_norm_backward_cuda(
    const at::Tensor& grad_output,
    const at::Tensor& input,
    const at::Tensor& weight,
    const at::Tensor& mean,
    const at::Tensor& rstd) {
  validate_channel_major(input, weight, weight);
  TORCH_CHECK(grad_output.is_contiguous(), "grad_output must be contiguous");
  TORCH_CHECK(grad_output.scalar_type() == at::kBFloat16, "grad_output must be BF16");
  const int channels = static_cast<int>(input.size(-1));
  const int64_t rows_per_batch = input.size(1) * input.size(2);
  const int blocks_per_batch =
      static_cast<int>((rows_per_batch + kRowsPerTile - 1) / kRowsPerTile);
  const int blocks = static_cast<int>(input.size(0)) * blocks_per_batch;
  const int64_t total_rows = input.size(0) * rows_per_batch;
  const int parameter_blocks = static_cast<int>(
      (total_rows + kParameterRowsPerTile - 1) / kParameterRowsPerTile);
  auto grad_input = at::empty_strided(input.sizes(), input.strides(), input.options());
  auto partial_options = input.options().dtype(at::kFloat);
  auto partial_weight = at::empty({parameter_blocks, channels}, partial_options);
  auto partial_bias = at::empty_like(partial_weight);
  auto grad_weight = at::empty_like(weight);
  auto grad_bias = at::empty_like(weight);
  const auto stream = at::cuda::getCurrentCUDAStream();
  const size_t shared_bytes = static_cast<size_t>(2) * channels *
      kSharedRowStride * sizeof(__nv_bfloat16);
  const size_t parameter_shared_bytes = static_cast<size_t>(2) *
      kParameterChannelsPerTile * kParameterRowsPerTile *
      sizeof(__nv_bfloat16);
  const dim3 parameter_grid(
      (channels + kParameterChannelsPerTile - 1) /
          kParameterChannelsPerTile,
      parameter_blocks);
  if (weight.scalar_type() == at::kFloat) {
    channel_major_layer_norm_backward_kernel<float>
        <<<blocks, kThreads, shared_bytes, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(grad_output.data_ptr()),
            reinterpret_cast<const __nv_bfloat16*>(input.data_ptr()),
            weight.data_ptr<float>(), mean.data_ptr<float>(), rstd.data_ptr<float>(),
            reinterpret_cast<__nv_bfloat16*>(grad_input.data_ptr()),
            rows_per_batch, input.stride(0), channels);
    channel_major_layer_norm_parameter_partial_kernel
        <<<parameter_grid, kThreads, parameter_shared_bytes, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(grad_output.data_ptr()),
            reinterpret_cast<const __nv_bfloat16*>(input.data_ptr()),
            mean.data_ptr<float>(), rstd.data_ptr<float>(),
            partial_weight.data_ptr<float>(), partial_bias.data_ptr<float>(),
            total_rows, rows_per_batch, input.stride(0), channels);
    channel_major_layer_norm_reduce_parameters_kernel<float>
        <<<channels, kThreads, 0, stream>>>(
            partial_weight.data_ptr<float>(), partial_bias.data_ptr<float>(),
            grad_weight.data_ptr<float>(), grad_bias.data_ptr<float>(),
            parameter_blocks);
  } else {
    channel_major_layer_norm_backward_kernel<at::BFloat16>
        <<<blocks, kThreads, shared_bytes, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(grad_output.data_ptr()),
            reinterpret_cast<const __nv_bfloat16*>(input.data_ptr()),
            weight.data_ptr<at::BFloat16>(), mean.data_ptr<float>(), rstd.data_ptr<float>(),
            reinterpret_cast<__nv_bfloat16*>(grad_input.data_ptr()),
            rows_per_batch, input.stride(0), channels);
    channel_major_layer_norm_parameter_partial_kernel
        <<<parameter_grid, kThreads, parameter_shared_bytes, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(grad_output.data_ptr()),
            reinterpret_cast<const __nv_bfloat16*>(input.data_ptr()),
            mean.data_ptr<float>(), rstd.data_ptr<float>(),
            partial_weight.data_ptr<float>(), partial_bias.data_ptr<float>(),
            total_rows, rows_per_batch, input.stride(0), channels);
    channel_major_layer_norm_reduce_parameters_kernel<at::BFloat16>
        <<<channels, kThreads, 0, stream>>>(
            partial_weight.data_ptr<float>(), partial_bias.data_ptr<float>(),
            grad_weight.data_ptr<at::BFloat16>(),
            grad_bias.data_ptr<at::BFloat16>(), parameter_blocks);
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return {grad_input, grad_weight, grad_bias};
}
