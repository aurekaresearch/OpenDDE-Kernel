// SPDX-License-Identifier: BSD-3-Clause
// The reduction and epilogue intentionally mirror PyTorch 2.7 SoftMax.cu.
#include <ATen/Dispatch.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <torch/extension.h>

#include <algorithm>
#include <cstdint>

namespace {

template <typename T>
struct Add {
  __device__ __forceinline__ T operator()(T a, T b) const { return a + b; }
};

template <typename T>
__device__ __forceinline__ T block_reduce(
    T* shared,
    T value,
    const Add<T>& operation) {
  __syncthreads();
  shared[threadIdx.x] = value;
  __syncthreads();

  T warp_value = static_cast<T>(0);
  const uint32_t warp_mask = static_cast<uint32_t>(
      (static_cast<uint64_t>(1) << (blockDim.x / 32)) - 1);
  if (threadIdx.x < 32) {
    const int lane = threadIdx.x % 32;
    if (lane < blockDim.x / 32) {
#pragma unroll
      for (int item = 0; item < 32; ++item) {
        warp_value = operation(warp_value, shared[lane * 32 + item]);
      }
      __syncwarp(warp_mask);
      shared[lane] = warp_value;
    }
  }
  __syncthreads();

  T result = static_cast<T>(0);
  if (threadIdx.x == 0) {
    for (int item = 0; item < blockDim.x / 32; ++item) {
      result = operation(result, shared[item]);
    }
    shared[0] = result;
  }
  __syncthreads();
  return shared[0];
}
template <typename scalar_t, int ILP>
__global__ void canonical_softmax_backward_kernel(
    scalar_t* grad_input,
    const scalar_t* grad_output,
    const scalar_t* output,
    int64_t classes,
    int64_t original_outer_size,
    int64_t global_outer_start,
    int64_t local_outer_size,
    int64_t suffix_rows) {
  extern __shared__ float shared[];
  const int64_t local_row = blockIdx.x;
  const int64_t rows_per_prefix = local_outer_size * suffix_rows;
  const int64_t prefix = local_row / rows_per_prefix;
  const int64_t within_prefix = local_row - prefix * rows_per_prefix;
  const int64_t global_row =
      prefix * original_outer_size * suffix_rows +
      global_outer_start * suffix_rows + within_prefix;
  const int64_t shift = (global_row * classes) % ILP;

  grad_input += local_row * classes;
  grad_output += local_row * classes;
  output += local_row * classes;

  auto product = [&](int64_t index) -> scalar_t { return grad_output[index]; };

  float thread_sum = 0.0f;
  int64_t size = classes;
  int64_t base = 0;
  if (shift > 0) {
    const int64_t expanded_size = size + shift;
    if (threadIdx.x >= shift && threadIdx.x < expanded_size) {
      thread_sum += static_cast<float>(product(threadIdx.x - shift));
    }
    const int64_t prologue =
        expanded_size < static_cast<int64_t>(blockDim.x)
        ? expanded_size
        : static_cast<int64_t>(blockDim.x);
    size = expanded_size - prologue;
    base = blockDim.x - shift;
  }

  const int64_t last = size % (ILP * blockDim.x);
  for (int64_t offset = threadIdx.x;
       offset * ILP < size - last;
       offset += blockDim.x) {
    const int64_t index = base + offset * ILP;
#pragma unroll
    for (int item = 0; item < ILP; ++item) {
      thread_sum += static_cast<float>(product(index + item));
    }
  }
  for (int64_t offset = size - last + threadIdx.x;
       offset < size;
       offset += blockDim.x) {
    thread_sum += static_cast<float>(product(base + offset));
  }

  const float sum = block_reduce(shared, thread_sum, Add<float>());
  for (int64_t index = threadIdx.x; index < classes; index += blockDim.x) {
    const scalar_t product_value = product(index);
    grad_input[index] = static_cast<scalar_t>(product_value - output[index] * sum);
  }
}

int softmax_block_size(int ilp, int64_t classes) {
  int64_t block_size = 1;
  int64_t maximum = std::min<int64_t>(classes / ilp, 1024);
  if (ilp > 1) {
    maximum /= 2;
  }
  while (block_size < maximum) {
    block_size *= 2;
  }
  return static_cast<int>(std::max<int64_t>(block_size, 32));
}

}  // namespace

torch::Tensor canonical_softmax_backward_cuda(
    const torch::Tensor& grad_output,
    const torch::Tensor& output,
    int64_t original_outer_size,
    int64_t global_outer_start,
    int64_t local_outer_size,
    int64_t suffix_rows) {
  c10::cuda::CUDAGuard device_guard(grad_output.device());
  const int64_t classes = output.size(-1);
  TORCH_CHECK(classes > 1024, "only the regular softmax kernel is supported");
  const int64_t rows = output.numel() / classes;
  TORCH_CHECK(
      rows % (local_outer_size * suffix_rows) == 0,
      "invalid outer-row mapping");
  const int ilp = 16 / output.element_size();
  const int block = softmax_block_size(ilp, classes);

  // Preserve the first global row's alignment for the following GEMMs too.
  const int64_t phase = (global_outer_start * suffix_rows * classes) % ilp;
  auto storage = torch::empty({output.numel() + phase}, output.options());
  auto grad_input = storage.narrow(0, phase, output.numel()).view(output.sizes());
  const auto stream = at::cuda::getCurrentCUDAStream();
  AT_DISPATCH_FLOATING_TYPES_AND(
      at::ScalarType::BFloat16,
      output.scalar_type(),
      "canonical_softmax_backward_cuda",
      [&] {
        constexpr int scalar_ilp = 16 / sizeof(scalar_t);
        canonical_softmax_backward_kernel<scalar_t, scalar_ilp>
            <<<rows, block, block * sizeof(float), stream>>>(
                grad_input.data_ptr<scalar_t>(),
                grad_output.data_ptr<scalar_t>(),
                output.data_ptr<scalar_t>(),
                classes,
                original_outer_size,
                global_outer_start,
                local_outer_size,
                suffix_rows);
      });
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return grad_input;
}
