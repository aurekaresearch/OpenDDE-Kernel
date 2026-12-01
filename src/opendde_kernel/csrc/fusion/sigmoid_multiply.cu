// SPDX-License-Identifier: Apache-2.0
// Elementwise compatibility expressions checked against PyTorch v2.7.1;
// see docs/SOURCE_MANIFEST.md. No model or third-party kernel is vendored.
#include <ATen/ATen.h>
#include <ATen/TensorIterator.h>
#include <ATen/native/cuda/Loops.cuh>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <cmath>
#include <cstdint>
#include <tuple>

namespace {
template <typename scalar_t>
struct alignas(sizeof(scalar_t) * 4) Pack4 {
  scalar_t x, y, z, w;
};

template <typename scalar_t>
__global__ void sigmoid_multiply_attention_kernel(
    const scalar_t* value,
    const scalar_t* logits,
    scalar_t* output,
    int64_t value_s0,
    int64_t value_s1,
    int64_t value_s2,
    int queries,
    int heads,
    int channel_vectors) {
  const int channel_vector = blockIdx.x * blockDim.x + threadIdx.x;
  const int query = blockIdx.y;
  const int batch = blockIdx.z / heads;
  const int head = blockIdx.z - batch * heads;
  if (channel_vector >= channel_vectors) return;
  const int channel = channel_vector * 4;
  const int64_t value_offset = batch * value_s0 + query * value_s1
      + head * value_s2 + channel;
  const int64_t logits_offset =
      ((int64_t(batch) * queries + query) * heads + head)
      * channel_vectors * 4 + channel;
  const auto v = *reinterpret_cast<const Pack4<scalar_t>*>(value + value_offset);
  const auto l = *reinterpret_cast<const Pack4<scalar_t>*>(logits + logits_offset);
  Pack4<scalar_t> result;
  const scalar_t gx = static_cast<scalar_t>(1.0f / (1.0f + std::exp(-float(l.x))));
  const scalar_t gy = static_cast<scalar_t>(1.0f / (1.0f + std::exp(-float(l.y))));
  const scalar_t gz = static_cast<scalar_t>(1.0f / (1.0f + std::exp(-float(l.z))));
  const scalar_t gw = static_cast<scalar_t>(1.0f / (1.0f + std::exp(-float(l.w))));
  result.x = static_cast<scalar_t>(v.x * gx);
  result.y = static_cast<scalar_t>(v.y * gy);
  result.z = static_cast<scalar_t>(v.z * gz);
  result.w = static_cast<scalar_t>(v.w * gw);
  *reinterpret_cast<Pack4<scalar_t>*>(output + value_offset) = result;
}

bool can_use_attention_kernel(
    const at::Tensor& value,
    const at::Tensor& logits,
    const at::Tensor& output) {
  if (value.dim() != 4 || !logits.is_contiguous()
      || value.strides() != output.strides() || value.size(3) % 4 != 0
      || value.stride(3) != 1 || value.size(1) > 65535
      || value.size(0) * value.size(2) > 65535) return false;
  for (int dimension = 0; dimension < 3; ++dimension)
    if (value.stride(dimension) % 4 != 0) return false;
  const auto alignment = sizeof(float) * 4;
  return reinterpret_cast<uintptr_t>(value.data_ptr()) % alignment == 0
      && reinterpret_cast<uintptr_t>(logits.data_ptr()) % alignment == 0
      && reinterpret_cast<uintptr_t>(output.data_ptr()) % alignment == 0;
}

template <typename scalar_t>
void launch_attention_kernel(
    const at::Tensor& value,
    const at::Tensor& logits,
    at::Tensor& output) {
  if (!value.numel()) return;
  constexpr int threads = 128;
  const int vectors = value.size(3) / 4;
  const dim3 grid((vectors + threads - 1) / threads,
                  value.size(1), value.size(0) * value.size(2));
  sigmoid_multiply_attention_kernel<scalar_t>
      <<<grid, threads, 0, at::cuda::getCurrentCUDAStream()>>>(
          value.data_ptr<scalar_t>(), logits.data_ptr<scalar_t>(),
          output.data_ptr<scalar_t>(), value.stride(0), value.stride(1),
          value.stride(2), value.size(1), value.size(2), vectors);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void validate(const at::Tensor& value, const at::Tensor& logits) {
  TORCH_CHECK(value.is_cuda() && logits.device() == value.device(),
              "sigmoid_multiply requires tensors on the same CUDA device");
  TORCH_CHECK(value.scalar_type() == logits.scalar_type() &&
              (value.scalar_type() == at::kFloat || value.scalar_type() == at::kBFloat16),
              "sigmoid_multiply requires matching FP32/BF16 dtypes");
  TORCH_CHECK(value.sizes() == logits.sizes(), "sigmoid_multiply shapes must match");
}

template <typename scalar_t>
void forward(at::TensorIterator& iter) {
  at::native::gpu_kernel(iter, [] GPU_LAMBDA(scalar_t value, scalar_t logits) -> scalar_t {
    const scalar_t gate = static_cast<scalar_t>(1.0f / (1.0f + std::exp(-float(logits))));
    return value * gate;
  });
}

template <typename scalar_t>
void backward(at::TensorIterator& iter) {
  at::native::gpu_kernel_multiple_outputs(iter,
      [] GPU_LAMBDA(scalar_t grad, scalar_t value, scalar_t logits)
          -> thrust::tuple<scalar_t, scalar_t> {
    const scalar_t gate = static_cast<scalar_t>(1.0f / (1.0f + std::exp(-float(logits))));
    const scalar_t grad_gate = grad * value;
    // Keep the dtype rounding of mul backward and sigmoid backward separate.
    const scalar_t grad_logits = grad_gate * (scalar_t(1.0f) - gate) * gate;
    return thrust::make_tuple(scalar_t(grad * gate), grad_logits);
  });
}
}  // namespace

at::Tensor lifernel_sigmoid_multiply_cuda(const at::Tensor& value, const at::Tensor& logits) {
  validate(value, logits);
  const c10::cuda::CUDAGuard guard(value.device());
  auto out = at::empty_like(value, value.options(), at::MemoryFormat::Preserve);
  if (can_use_attention_kernel(value, logits, out)) {
    if (value.scalar_type() == at::kFloat)
      launch_attention_kernel<float>(value, logits, out);
    else
      launch_attention_kernel<at::BFloat16>(value, logits, out);
    return out;
  }
  auto iter = at::TensorIteratorConfig().add_output(out).add_const_input(value)
      .add_const_input(logits).build();
  if (value.scalar_type() == at::kFloat) forward<float>(iter);
  else forward<at::BFloat16>(iter);
  return out;
}

std::tuple<at::Tensor, at::Tensor> lifernel_sigmoid_multiply_backward_cuda(
    const at::Tensor& grad, const at::Tensor& value, const at::Tensor& logits) {
  validate(value, logits);
  validate(value, grad);
  const c10::cuda::CUDAGuard guard(value.device());
  auto dv = at::empty_like(grad, grad.options(), at::MemoryFormat::Preserve);
  auto dl = at::empty_like(grad, grad.options(), at::MemoryFormat::Preserve);
  auto iter = at::TensorIteratorConfig().add_output(dv).add_output(dl)
      .add_const_input(grad).add_const_input(value).add_const_input(logits).build();
  if (value.scalar_type() == at::kFloat) backward<float>(iter);
  else backward<at::BFloat16>(iter);
  return {dv, dl};
}
