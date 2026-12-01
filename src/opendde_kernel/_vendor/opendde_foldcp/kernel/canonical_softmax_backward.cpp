// SPDX-License-Identifier: Apache-2.0
#include <torch/extension.h>


torch::Tensor canonical_softmax_backward_cuda(
    const torch::Tensor& grad_output,
    const torch::Tensor& output,
    int64_t original_outer_size,
    int64_t global_outer_start,
    int64_t local_outer_size,
    int64_t suffix_rows);

torch::Tensor canonical_softmax_backward(
    const torch::Tensor& grad_output,
    const torch::Tensor& output,
    int64_t original_outer_size,
    int64_t global_outer_start,
    int64_t local_outer_size,
    int64_t suffix_rows) {
  TORCH_CHECK(grad_output.is_cuda(), "grad_output must be CUDA");
  TORCH_CHECK(output.is_cuda(), "output must be CUDA");
  TORCH_CHECK(grad_output.sizes() == output.sizes(), "shape mismatch");
  TORCH_CHECK(grad_output.scalar_type() == output.scalar_type(), "dtype mismatch");
  TORCH_CHECK(grad_output.is_contiguous(), "grad_output must be contiguous");
  TORCH_CHECK(output.is_contiguous(), "output must be contiguous");
  return canonical_softmax_backward_cuda(
      grad_output,
      output,
      original_outer_size,
      global_outer_start,
      local_outer_size,
      suffix_rows);
}
PYBIND11_MODULE(TORCH_EXTENSION_NAME, module) {
  module.def(
      "canonical_softmax_backward",
      &canonical_softmax_backward,
      "Canonical P=1 softmax backward (CUDA)");
}
