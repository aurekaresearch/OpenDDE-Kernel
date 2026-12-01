// SPDX-License-Identifier: Apache-2.0
// Original implementation of the public in-place projection epilogue.
// Reuse PyTorch BSD-style TensorIterator/CUDA launch helpers; source manifest
// pins their version. This order differs from the training mask-first chain.
#include <ATen/ATen.h>
#include <ATen/TensorIterator.h>
#include <ATen/native/cuda/Loops.cuh>
#include <c10/cuda/CUDAGuard.h>
#include <torch/library.h>
#include <cmath>

namespace {
template <typename T, typename M>
struct Epilogue {
  __device__ T operator()(T logits, T projection, M mask) const {
    const T gate = T(1.0f / (1.0f + std::exp(-float(logits))));
    const T product = T(__fmul_rn(float(gate), float(projection)));
    return T(__fmul_rn(float(product), float(mask)));
  }
};

template <typename T, typename M>
void launch(at::TensorIterator& iter) {
  at::native::gpu_kernel(iter, Epilogue<T,M>{});
}

void epilogue(at::Tensor logits, const at::Tensor& projection, const at::Tensor& mask) {
  TORCH_CHECK(logits.is_cuda() && projection.device() == logits.device()
              && mask.device() == logits.device(), "expected tensors on one CUDA device");
  TORCH_CHECK(logits.sizes() == projection.sizes()
              && logits.scalar_type() == projection.scalar_type(), "projection shape/dtype mismatch");
  TORCH_CHECK(logits.dim() >= 1 && mask.dim() == logits.dim() && mask.size(-1) == 1
              && mask.sizes().slice(0, mask.dim()-1) == logits.sizes().slice(0, logits.dim()-1),
              "mask must match projection spatial dimensions with trailing size one");
  TORCH_CHECK(logits.scalar_type() == at::kFloat || logits.scalar_type() == at::kBFloat16,
              "expected FP32/BF16 projections");
  TORCH_CHECK(mask.scalar_type() == at::kFloat || mask.scalar_type() == at::kBFloat16
              || mask.scalar_type() == at::kBool, "expected FP32/BF16/bool mask");
  c10::cuda::CUDAGuard guard(logits.device());
  auto iter = at::TensorIteratorConfig().check_all_same_dtype(false)
      .add_output(logits).add_const_input(logits).add_const_input(projection).add_const_input(mask).build();
  if (logits.scalar_type() == at::kFloat) {
    if (mask.scalar_type() == at::kFloat) launch<float,float>(iter);
    else if (mask.scalar_type() == at::kBFloat16) launch<float,at::BFloat16>(iter);
    else launch<float,bool>(iter);
  } else {
    if (mask.scalar_type() == at::kFloat) launch<at::BFloat16,float>(iter);
    else if (mask.scalar_type() == at::kBFloat16) launch<at::BFloat16,at::BFloat16>(iter);
    else launch<at::BFloat16,bool>(iter);
  }
}
}  // namespace

TORCH_LIBRARY_FRAGMENT(lifernel, m) {
  m.def("inplace_projection_epilogue_(Tensor(a!) logits, Tensor projection, Tensor mask) -> ()");
}
TORCH_LIBRARY_IMPL(lifernel, CUDA, m) {
  m.impl("inplace_projection_epilogue_", &epilogue);
}
