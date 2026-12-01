// SPDX-License-Identifier: Apache-2.0
// Lifernel-owned fused BF16 QK + bias + softmax + PV training forward.
//
// This packages the validated m198 dataflow in the release library and emits
// the row LSE that the Lifernel native backward consumes.  Q/K/V remain
// caller-owned tensors; no O(N^3) probability tensor crosses this boundary.
#define LIFERNEL_SOFTMAX_PV_QK 1
#define LIFERNEL_SOFTMAX_PV_REMATERIALIZE 1
#define LIFERNEL_SOFTMAX_PV_PRELOAD_Q 1
#define LIFERNEL_SOFTMAX_PV_PREFETCH_K 1
#define LIFERNEL_SOFTMAX_PV_PACKED_QK_LOAD 1
#define LIFERNEL_SOFTMAX_PV_PACKED_LAYOUT 1
#define LIFERNEL_SOFTMAX_PV_QK_BIAS 1
#define LIFERNEL_SOFTMAX_PV_QK_PAIRED_BIAS 1
#define LIFERNEL_SOFTMAX_PV_TILE_M 16
#define LIFERNEL_SOFTMAX_PV_BATCH_TILE 64
#define LIFERNEL_SOFTMAX_PV_STAGE_V 1
#define LIFERNEL_SOFTMAX_PV_STAGE_V_ROWS 64
#define LIFERNEL_SOFTMAX_PV_ASYNC_STAGE_V 1
#define LIFERNEL_SOFTMAX_PV_MATRIX_LOAD_V 1
#define LIFERNEL_SOFTMAX_PV_MATRIX_LOAD_P 1
#define LIFERNEL_SOFTMAX_PV_STAGE_FRAGMENT_PIPELINE 1
#define LIFERNEL_SOFTMAX_PV_MMA16 1
#define LIFERNEL_SOFTMAX_PV_WARPS 8
#define LIFERNEL_SOFTMAX_PV_MIN_BLOCKS 3
#define LIFERNEL_SOFTMAX_PV_WARP_STAGE_V 1

#include "../fusion/softmax_pv.cu"

#include <torch/library.h>

#include <tuple>

namespace {

std::tuple<at::Tensor, at::Tensor> native_triangle_attention_forward(
    const at::Tensor& query_scaled,
    const at::Tensor& key,
    const at::Tensor& value,
    const at::Tensor& mask_bias,
    const at::Tensor& pair_bias,
    int64_t strategy,
    bool save_lse) {
  TORCH_CHECK(query_scaled.is_cuda() && key.device() == query_scaled.device() &&
                  value.device() == query_scaled.device() &&
                  mask_bias.device() == query_scaled.device() &&
                  pair_bias.device() == query_scaled.device(),
              "native forward requires one CUDA device");
  TORCH_CHECK(query_scaled.dim() == 4 && key.dim() == 4 && value.dim() == 4,
              "native forward expects Q/K/V [outer,heads,sequence,channels]");
  TORCH_CHECK(query_scaled.scalar_type() == at::kBFloat16 &&
                  key.scalar_type() == at::kBFloat16 &&
                  value.scalar_type() == at::kBFloat16 &&
                  pair_bias.scalar_type() == at::kBFloat16 &&
                  (mask_bias.scalar_type() == at::kFloat ||
                   mask_bias.scalar_type() == at::kBFloat16),
              "native forward requires BF16 Q/K/V/bias and FP32/BF16 mask bias");
  TORCH_CHECK(key.sizes() == value.sizes(), "native forward K/V shapes differ");
  TORCH_CHECK(query_scaled.size(0) == key.size(0) &&
                  query_scaled.size(1) == key.size(1) &&
                  query_scaled.size(3) == key.size(3),
              "native forward Q/K batch, head, or channel mismatch");
  TORCH_CHECK(query_scaled.size(3) == 32 && value.size(3) == 32,
              "native forward initial release supports head dimension 32");
  TORCH_CHECK(query_scaled.size(0) > 0 && query_scaled.size(1) > 0 &&
                  query_scaled.size(0) * query_scaled.size(1) <= 65535 &&
                  query_scaled.size(2) > 0 && query_scaled.size(2) <= 16384 &&
                  key.size(2) >= 32 && key.size(2) <= 2048,
              "native forward shape is outside the validated m198 domain");
  TORCH_CHECK(strategy >= 0 && strategy <= 3, "invalid native forward strategy");
  TORCH_CHECK(mask_bias.dim() <= 4 && pair_bias.dim() <= 4,
              "native forward bias rank exceeds QK rank");

  const at::Tensor key_transposed = key.transpose(2, 3);
  Layout layout{};
  layout.pv_residue_tile = 32;
  layout.heads = query_scaled.size(1);
  layout.queries = query_scaled.size(2);
  layout.keys = key.size(2);
  layout.dim = value.size(3);
  layout.qk_dim = query_scaled.size(3);
  layout.key_ptr = reinterpret_cast<const uint16_t*>(key_transposed.data_ptr());
  const int64_t shape[4] = {
      query_scaled.size(0), query_scaled.size(1), query_scaled.size(2), key.size(2)};
  for (int index = 0; index < 4; ++index) {
    layout.query[index] = query_scaled.stride(index);
    layout.key[index] = key_transposed.stride(index);
    layout.value[index] = value.stride(index);
    for (int which = 0; which < 2; ++which) {
      const auto& tensor = which ? pair_bias : mask_bias;
      const int tensor_index = index - (4 - tensor.dim());
      TORCH_CHECK(tensor_index < 0 || tensor.size(tensor_index) == 1 ||
                      tensor.size(tensor_index) == shape[index],
                  "native forward bias is not broadcastable to QK");
      (which ? layout.bias[index] : layout.mask[index]) =
          tensor_index < 0 || tensor.size(tensor_index) == 1
              ? 0
              : tensor.stride(tensor_index);
    }
  }

  c10::cuda::CUDAGuard guard(query_scaled.device());
  auto output = at::empty(
      {query_scaled.size(0), query_scaled.size(1), query_scaled.size(2), value.size(3)},
      query_scaled.options());
  auto lse = save_lse
      ? at::empty(
            {query_scaled.size(0), query_scaled.size(1), query_scaled.size(2)},
            query_scaled.options().dtype(at::kFloat))
      : at::empty({0}, query_scaled.options().dtype(at::kFloat));
  float* lse_pointer = save_lse ? lse.data_ptr<float>() : nullptr;

#define RUN(S)                                                                  \
  if (mask_bias.scalar_type() == at::kFloat)                                    \
    dispatch<float, S>(query_scaled, mask_bias, pair_bias, value, output,        \
                       layout, nullptr, lse_pointer);                            \
  else                                                                           \
    dispatch<at::BFloat16, S>(query_scaled, mask_bias, pair_bias, value, output, \
                              layout, nullptr, lse_pointer)
  switch (strategy) {
    case 0: RUN(0); break;
    case 1: RUN(1); break;
    case 2: RUN(2); break;
    case 3: RUN(3); break;
  }
#undef RUN
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return {output, lse};
}

}  // namespace

TORCH_LIBRARY_FRAGMENT(lifernel_native_triangle, module) {
  module.def(
      "forward(Tensor query_scaled, Tensor key, Tensor value, Tensor mask_bias, "
      "Tensor pair_bias, int strategy=2, bool save_lse=True) -> (Tensor, Tensor)");
}

TORCH_LIBRARY_IMPL(lifernel_native_triangle, CUDA, module) {
  module.impl("forward", &native_triangle_attention_forward);
}
