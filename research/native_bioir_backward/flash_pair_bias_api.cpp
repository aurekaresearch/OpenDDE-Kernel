// SPDX-License-Identifier: BSD-3-Clause
// Research-only wrapper around the vendored FlashAttention backward pipeline.
// The product operator remains unchanged until this path passes its hard gate.

#include <torch/library.h>
#include <ATen/ATen.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDACachingAllocator.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>

#include <cmath>
#include <limits>
#include <vector>

#include <cutlass/numeric_types.h>

#include "flash.h"

namespace {

using FLASH_NAMESPACE::Flash_bwd_params;
using FLASH_NAMESPACE::Flash_fwd_params;

inline void record_tensor_on_stream(
    const at::Tensor& tensor,
    c10::cuda::CUDAStream stream) {
  if (tensor.defined() && tensor.numel() != 0) {
    c10::cuda::CUDACachingAllocator::recordStream(
        tensor.storage().data_ptr(), stream);
  }
}

std::vector<at::Tensor> forward(
    const at::Tensor& q,
    const at::Tensor& k,
    const at::Tensor& v,
    const at::Tensor& pair_bias,
    double softmax_scale) {
  TORCH_CHECK(q.is_cuda(), "q must be CUDA");
  TORCH_CHECK(q.scalar_type() == at::kBFloat16, "q must be BF16");
  TORCH_CHECK(k.scalar_type() == q.scalar_type() &&
              v.scalar_type() == q.scalar_type(),
              "q/k/v must have the same dtype");
  TORCH_CHECK(q.dim() == 4, "q must be [batch, sequence, heads, channels]");
  TORCH_CHECK(q.sizes() == k.sizes() && q.sizes() == v.sizes(),
              "q/k/v shapes must match");
  TORCH_CHECK(q.size(3) == 32, "research kernel supports head_dim=32 only");
  TORCH_CHECK(q.stride(3) == 1 && k.stride(3) == 1 && v.stride(3) == 1,
              "last dimension must be contiguous");

  const int batch = q.size(0);
  const int seqlen = q.size(1);
  const int heads = q.size(2);
  constexpr int head_dim = 32;
  const int seqlen_rounded = ((seqlen + 127) / 128) * 128;

  TORCH_CHECK(pair_bias.is_cuda() && pair_bias.scalar_type() == at::kFloat,
              "pair_bias must be CUDA FP32");
  TORCH_CHECK(pair_bias.dim() == 3 && pair_bias.size(0) == heads &&
              pair_bias.size(1) == seqlen && pair_bias.size(2) == seqlen,
              "pair_bias must be [heads, sequence, sequence]");
  TORCH_CHECK(pair_bias.stride(2) == 1,
              "pair_bias key dimension must be contiguous");

  c10::cuda::CUDAGuard guard(q.device());
  // The public Flash tile evaluates a complete final 128-column tile before
  // applying its predicate.  Pad the shared pair bias once at the wrapper
  // boundary so the hot loop remains branch-free and never reads OOB.
  at::Tensor pair_bias_for_kernel = pair_bias;
  if (seqlen_rounded != seqlen) {
    pair_bias_for_kernel = at::zeros(
        {heads, seqlen_rounded, seqlen_rounded}, pair_bias.options());
    pair_bias_for_kernel.narrow(1, 0, seqlen)
        .narrow(2, 0, seqlen)
        .copy_(pair_bias);
  }

  auto out = at::empty_like(q);
  auto lse = at::empty({batch, heads, seqlen}, q.options().dtype(at::kFloat));
  auto rng_state = at::zeros({2}, q.options().dtype(at::kLong));

  Flash_fwd_params params{};
  params.is_bf16 = true;
  params.q_ptr = q.data_ptr();
  params.k_ptr = k.data_ptr();
  params.v_ptr = v.data_ptr();
  params.o_ptr = out.data_ptr();
  params.q_batch_stride = q.stride(0);
  params.k_batch_stride = k.stride(0);
  params.v_batch_stride = v.stride(0);
  params.o_batch_stride = out.stride(0);
  params.q_row_stride = q.stride(1);
  params.k_row_stride = k.stride(1);
  params.v_row_stride = v.stride(1);
  params.o_row_stride = out.stride(1);
  params.q_head_stride = q.stride(2);
  params.k_head_stride = k.stride(2);
  params.v_head_stride = v.stride(2);
  params.o_head_stride = out.stride(2);
  params.softmax_lse_ptr = lse.data_ptr();
  params.rng_state = reinterpret_cast<uint64_t*>(rng_state.data_ptr());

  params.b = batch;
  params.h = heads;
  params.h_k = heads;
  params.h_h_k_ratio = 1;
  params.seqlen_q = seqlen;
  params.seqlen_k = seqlen;
  params.seqlen_q_rounded = seqlen_rounded;
  params.seqlen_k_rounded = seqlen_rounded;
  params.d = head_dim;
  params.d_rounded = head_dim;
  params.scale_softmax = static_cast<float>(softmax_scale);
  params.scale_softmax_log2 = static_cast<float>(softmax_scale * M_LOG2E);
  params.p_dropout = 1.0f;
  params.p_dropout_in_uint8_t = 255;
  params.rp_dropout = 1.0f;
  params.scale_softmax_rp_dropout = static_cast<float>(softmax_scale);
  params.window_size_left = -1;
  params.window_size_right = -1;
  params.softcap = 0.0f;
  params.is_causal = false;
  params.is_seqlens_k_cumulative = true;
  params.unpadded_lse = false;
  params.seqlenq_ngroups_swapped = false;
  params.num_splits = 0;

  params.lifernel_pair_bias_ptr = pair_bias_for_kernel.data_ptr();
  params.lifernel_pair_bias_head_stride = pair_bias_for_kernel.stride(0);
  params.lifernel_pair_bias_row_stride = pair_bias_for_kernel.stride(1);

  auto cuda_stream = c10::cuda::getCurrentCUDAStream(q.device().index());
  auto stream = cuda_stream.stream();
  FLASH_NAMESPACE::run_mha_fwd_<cutlass::bfloat16_t, head_dim, false>(
      params, stream);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  // A custom asynchronous operator must protect both its wrapper-owned
  // staging allocations and caller-owned inputs.  The Python reference can
  // release its last view immediately after this function returns, before
  // the launch has finished consuming the storage.
  record_tensor_on_stream(q, cuda_stream);
  record_tensor_on_stream(k, cuda_stream);
  record_tensor_on_stream(v, cuda_stream);
  record_tensor_on_stream(pair_bias, cuda_stream);
  record_tensor_on_stream(pair_bias_for_kernel, cuda_stream);
  record_tensor_on_stream(out, cuda_stream);
  record_tensor_on_stream(lse, cuda_stream);
  record_tensor_on_stream(rng_state, cuda_stream);
  return {out, lse};
}

at::Tensor forward_from_lse(
    const at::Tensor& q,
    const at::Tensor& k,
    const at::Tensor& v,
    const at::Tensor& pair_bias,
    const at::Tensor& softmax_lse,
    double softmax_scale) {
  TORCH_CHECK(q.is_cuda(), "q must be CUDA");
  TORCH_CHECK(q.scalar_type() == at::kBFloat16, "q must be BF16");
  TORCH_CHECK(k.scalar_type() == q.scalar_type() &&
              v.scalar_type() == q.scalar_type(),
              "q/k/v must have the same dtype");
  TORCH_CHECK(q.dim() == 4 && q.sizes() == k.sizes() &&
              q.sizes() == v.sizes(),
              "q/k/v must be matching [batch, sequence, heads, channels]");
  TORCH_CHECK(q.size(3) == 32, "research kernel supports head_dim=32 only");
  TORCH_CHECK(q.stride(3) == 1 && k.stride(3) == 1 && v.stride(3) == 1,
              "last dimension must be contiguous");

  const int batch = q.size(0);
  const int seqlen = q.size(1);
  const int heads = q.size(2);
  constexpr int head_dim = 32;
  const int seqlen_rounded = ((seqlen + 127) / 128) * 128;
  TORCH_CHECK(pair_bias.is_cuda() &&
#if defined(LIFERNEL_FLASH_PAIR_BIAS_BF16) && LIFERNEL_FLASH_PAIR_BIAS_BF16
              pair_bias.scalar_type() == at::kBFloat16 &&
#else
              (pair_bias.scalar_type() == at::kFloat ||
               pair_bias.scalar_type() == at::kBFloat16) &&
#endif
              pair_bias.dim() == 3 && pair_bias.size(0) == heads &&
              pair_bias.size(1) == seqlen && pair_bias.size(2) == seqlen,
              "pair_bias must be CUDA FP32/BF16 [heads, sequence, sequence]");
  TORCH_CHECK(pair_bias.stride(2) == 1,
              "pair_bias key dimension must be contiguous");
  TORCH_CHECK(softmax_lse.is_cuda() && softmax_lse.scalar_type() == at::kFloat,
              "softmax_lse/stats must be CUDA FP32");
  const bool use_stats = softmax_lse.dim() == 4;
  if (use_stats) {
    TORCH_CHECK(softmax_lse.sizes() ==
                    at::IntArrayRef({batch, seqlen, heads, 2}),
                "stats must be [batch, sequence, heads, 2]");
    TORCH_CHECK(softmax_lse.stride(3) == 1,
                "stats max/sum dimension must be contiguous");
  } else {
    TORCH_CHECK(softmax_lse.sizes() ==
                    at::IntArrayRef({batch, heads, seqlen}),
                "softmax_lse must be [batch, heads, sequence]");
  }

  c10::cuda::CUDAGuard guard(q.device());
  at::Tensor pair_bias_for_kernel = pair_bias;
  if (seqlen_rounded != seqlen) {
    pair_bias_for_kernel = at::zeros(
        {heads, seqlen_rounded, seqlen_rounded}, pair_bias.options());
    pair_bias_for_kernel.narrow(1, 0, seqlen)
        .narrow(2, 0, seqlen)
        .copy_(pair_bias);
  }
  auto out = at::empty_like(q);
  auto rng_state = at::zeros({2}, q.options().dtype(at::kLong));

  Flash_fwd_params params{};
  params.is_bf16 = true;
  params.q_ptr = q.data_ptr();
  params.k_ptr = k.data_ptr();
  params.v_ptr = v.data_ptr();
  params.o_ptr = out.data_ptr();
  params.q_batch_stride = q.stride(0);
  params.k_batch_stride = k.stride(0);
  params.v_batch_stride = v.stride(0);
  params.o_batch_stride = out.stride(0);
  params.q_row_stride = q.stride(1);
  params.k_row_stride = k.stride(1);
  params.v_row_stride = v.stride(1);
  params.o_row_stride = out.stride(1);
  params.q_head_stride = q.stride(2);
  params.k_head_stride = k.stride(2);
  params.v_head_stride = v.stride(2);
  params.o_head_stride = out.stride(2);
  params.softmax_lse_ptr = use_stats ? nullptr : softmax_lse.data_ptr();
  params.lifernel_stats_ptr = use_stats ? softmax_lse.data_ptr() : nullptr;
  if (use_stats) {
    params.lifernel_stats_batch_stride = softmax_lse.stride(0);
    params.lifernel_stats_row_stride = softmax_lse.stride(1);
    params.lifernel_stats_head_stride = softmax_lse.stride(2);
  }
  params.rng_state = reinterpret_cast<uint64_t*>(rng_state.data_ptr());
  params.b = batch;
  params.h = heads;
  params.h_k = heads;
  params.h_h_k_ratio = 1;
  params.seqlen_q = seqlen;
  params.seqlen_k = seqlen;
  params.seqlen_q_rounded = seqlen_rounded;
  params.seqlen_k_rounded = seqlen_rounded;
  params.d = head_dim;
  params.d_rounded = head_dim;
  params.scale_softmax = static_cast<float>(softmax_scale);
  params.scale_softmax_log2 = static_cast<float>(softmax_scale * M_LOG2E);
  params.p_dropout = 1.0f;
  params.p_dropout_in_uint8_t = 255;
  params.rp_dropout = 1.0f;
  params.scale_softmax_rp_dropout = static_cast<float>(softmax_scale);
  params.window_size_left = -1;
  params.window_size_right = -1;
  params.softcap = 0.0f;
  params.is_causal = false;
  params.is_seqlens_k_cumulative = true;
  params.unpadded_lse = false;
  params.seqlenq_ngroups_swapped = false;
  params.num_splits = 0;
  params.lifernel_pair_bias_ptr = pair_bias_for_kernel.data_ptr();
  params.lifernel_pair_bias_head_stride = pair_bias_for_kernel.stride(0);
  params.lifernel_pair_bias_row_stride = pair_bias_for_kernel.stride(1);
  params.lifernel_pair_bias_is_bf16 =
      pair_bias_for_kernel.scalar_type() == at::kBFloat16;

  auto cuda_stream = c10::cuda::getCurrentCUDAStream(q.device().index());
  auto stream = cuda_stream.stream();
  FLASH_NAMESPACE::run_mha_fwd_<cutlass::bfloat16_t, head_dim, false>(
      params, stream);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  record_tensor_on_stream(q, cuda_stream);
  record_tensor_on_stream(k, cuda_stream);
  record_tensor_on_stream(v, cuda_stream);
  record_tensor_on_stream(pair_bias, cuda_stream);
  record_tensor_on_stream(pair_bias_for_kernel, cuda_stream);
  record_tensor_on_stream(softmax_lse, cuda_stream);
  record_tensor_on_stream(out, cuda_stream);
  record_tensor_on_stream(rng_state, cuda_stream);
  return out;
}

#if !defined(LIFERNEL_FLASH_FORWARD_ONLY)
std::vector<at::Tensor> backward(
    const at::Tensor& q,
    const at::Tensor& k,
    const at::Tensor& v,
    const at::Tensor& pair_bias,
    const at::Tensor& softmax_lse,
    const at::Tensor& out,
    const at::Tensor& dout,
    double softmax_scale,
    const c10::optional<at::Tensor>& precomputed_softmax_d,
    const c10::optional<at::Tensor>& saved_probability,
    const c10::optional<at::Tensor>& saved_grad_score) {
  TORCH_CHECK(q.is_cuda(), "q must be CUDA");
  TORCH_CHECK(q.scalar_type() == at::kBFloat16, "q must be BF16");
  TORCH_CHECK(k.scalar_type() == q.scalar_type() &&
              v.scalar_type() == q.scalar_type() &&
              out.scalar_type() == q.scalar_type() &&
              dout.scalar_type() == q.scalar_type(),
              "q/k/v/out/dout must have the same dtype");
  TORCH_CHECK(q.dim() == 4, "q must be [batch, sequence, heads, channels]");
  TORCH_CHECK(q.sizes() == k.sizes() && q.sizes() == v.sizes() &&
              q.sizes() == out.sizes() && q.sizes() == dout.sizes(),
              "q/k/v/out/dout shapes must match");
  TORCH_CHECK(q.size(3) == 32, "research kernel supports head_dim=32 only");
  TORCH_CHECK(q.stride(3) == 1 && k.stride(3) == 1 && v.stride(3) == 1 &&
              out.stride(3) == 1 && dout.stride(3) == 1,
              "last dimension must be contiguous");

  const int batch = q.size(0);
  const int seqlen = q.size(1);
  const int heads = q.size(2);
  constexpr int head_dim = 32;
  const int seqlen_rounded = ((seqlen + 127) / 128) * 128;

  TORCH_CHECK(pair_bias.is_cuda() && pair_bias.scalar_type() == at::kFloat,
              "pair_bias must be CUDA FP32");
  TORCH_CHECK(pair_bias.dim() == 3 && pair_bias.size(0) == heads &&
              pair_bias.size(1) == seqlen && pair_bias.size(2) == seqlen,
              "pair_bias must be [heads, sequence, sequence]");
  TORCH_CHECK(pair_bias.stride(2) == 1, "pair_bias key dimension must be contiguous");
  TORCH_CHECK(softmax_lse.is_cuda() && softmax_lse.scalar_type() == at::kFloat,
              "softmax_lse must be CUDA FP32");
  TORCH_CHECK(softmax_lse.sizes() == at::IntArrayRef({batch, heads, seqlen}),
              "softmax_lse must be [batch, heads, sequence]");

  c10::cuda::CUDAGuard guard(q.device());
  // Flash computes a complete final tile before masking invalid lanes.  Keep
  // its hot score loop branch-free by supplying a zero-padded bias allocation
  // for non-128-aligned lengths.  dBias remains tightly packed and uses its
  // own strides below.  The transient padding is O(H*N*padding), independent
  // of the Triangle outer/batch dimension.
  at::Tensor pair_bias_for_kernel = pair_bias;
  if (seqlen_rounded != seqlen) {
    pair_bias_for_kernel = at::zeros(
        {heads, seqlen_rounded, seqlen_rounded}, pair_bias.options());
    pair_bias_for_kernel.narrow(1, 0, seqlen)
        .narrow(2, 0, seqlen)
        .copy_(pair_bias);
  }
  #if defined(LIFERNEL_DEBUG_POISON_GRAD_OUTPUTS) && LIFERNEL_DEBUG_POISON_GRAD_OUTPUTS
  // Diagnostic build only: an element that remains NaN after the CUDA launch
  // was never written by the backward epilogue.  Never enable this in the
  // packaged operator; it exists to distinguish a coverage hole from a
  // genuinely non-finite arithmetic result under the real training schedule.
  const auto poison = std::numeric_limits<float>::quiet_NaN();
  auto dq = at::full_like(q, poison);
  auto dk = at::full_like(k, poison);
  auto dv = at::full_like(v, poison);
  #else
  auto dq = at::empty_like(q);
  auto dk = at::empty_like(k);
  auto dv = at::empty_like(v);
  #endif
  #if defined(LIFERNEL_DEFER_DBIAS) && LIFERNEL_DEFER_DBIAS
  auto dbias = at::empty_like(pair_bias);
  #else
  auto dbias = at::zeros_like(pair_bias);
  #endif
  at::Tensor grad_score;
  if (saved_grad_score.has_value()) {
    grad_score = saved_grad_score.value();
    TORCH_CHECK(grad_score.is_cuda() &&
                    grad_score.scalar_type() == q.scalar_type(),
                "saved_grad_score must be CUDA and match q dtype");
    TORCH_CHECK(
        grad_score.sizes() ==
            at::IntArrayRef({batch, heads, seqlen, seqlen}),
        "saved_grad_score must be [batch, heads, sequence, sequence]");
    TORCH_CHECK(grad_score.stride(3) == 1,
                "saved_grad_score key dimension must be contiguous");
  }
  auto fp32_opts = q.options().dtype(at::kFloat);
  // The stock dot(dO, O) preprocess also clears dQ accumulation.  When a
  // precomputed row reduction bypasses that kernel, preserve the clear here.
  #if defined(LIFERNEL_FIXED_REDUCTION) && LIFERNEL_FIXED_REDUCTION
  // Triangle Attention uses batch=outer=N, so batch*heads already exposes far
  // more CTAs than an A800 has SMs.  Running all K blocks for one row/head on
  // one CTA removes the nondeterministic cross-CTA dQ atomic order without
  // sacrificing device occupancy.  Keep the split dimension expected by the
  // upstream deterministic converter even though it is one for this shape.
  auto dq_accum = at::zeros(
      {1, batch, seqlen_rounded, heads, head_dim}, fp32_opts);
  #else
  auto dq_accum = precomputed_softmax_d.has_value()
      ? at::zeros({batch, seqlen_rounded, heads, head_dim}, fp32_opts)
      : at::empty({batch, seqlen_rounded, heads, head_dim}, fp32_opts);
  #endif
  at::Tensor softmax_d;
  if (precomputed_softmax_d.has_value()) {
    softmax_d = precomputed_softmax_d.value();
    TORCH_CHECK(softmax_d.is_cuda() && softmax_d.scalar_type() == at::kFloat,
                "precomputed_softmax_d must be CUDA FP32");
    TORCH_CHECK(softmax_d.sizes() == at::IntArrayRef({batch, heads, seqlen_rounded}),
                "precomputed_softmax_d must be [batch, heads, seqlen_rounded]");
    TORCH_CHECK(softmax_d.is_contiguous(), "precomputed_softmax_d must be contiguous");
  } else {
    softmax_d = at::empty({batch, heads, seqlen_rounded}, fp32_opts);
  }
  // The no-dropout specialization does not consume randomness, but the
  // upstream kernel constructs its Dropout helper unconditionally.
  auto rng_state = at::zeros({2}, q.options().dtype(at::kLong));

  Flash_bwd_params params{};
  params.is_bf16 = true;
  params.q_ptr = q.data_ptr();
  params.k_ptr = k.data_ptr();
  params.v_ptr = v.data_ptr();
  params.o_ptr = out.data_ptr();
  params.do_ptr = dout.data_ptr();
  params.dq_ptr = dq.data_ptr();
  params.dk_ptr = dk.data_ptr();
  params.dv_ptr = dv.data_ptr();
  params.q_batch_stride = q.stride(0);
  params.k_batch_stride = k.stride(0);
  params.v_batch_stride = v.stride(0);
  params.o_batch_stride = out.stride(0);
  params.do_batch_stride = dout.stride(0);
  params.dq_batch_stride = dq.stride(0);
  params.dk_batch_stride = dk.stride(0);
  params.dv_batch_stride = dv.stride(0);
  params.q_row_stride = q.stride(1);
  params.k_row_stride = k.stride(1);
  params.v_row_stride = v.stride(1);
  params.o_row_stride = out.stride(1);
  params.do_row_stride = dout.stride(1);
  params.dq_row_stride = dq.stride(1);
  params.dk_row_stride = dk.stride(1);
  params.dv_row_stride = dv.stride(1);
  params.q_head_stride = q.stride(2);
  params.k_head_stride = k.stride(2);
  params.v_head_stride = v.stride(2);
  params.o_head_stride = out.stride(2);
  params.do_head_stride = dout.stride(2);
  params.dq_head_stride = dq.stride(2);
  params.dk_head_stride = dk.stride(2);
  params.dv_head_stride = dv.stride(2);

  params.softmax_lse_ptr = softmax_lse.data_ptr();
  params.dsoftmax_sum = softmax_d.data_ptr();
  params.dq_accum_ptr = dq_accum.data_ptr();
  #if defined(LIFERNEL_FIXED_REDUCTION) && LIFERNEL_FIXED_REDUCTION
  params.dq_accum_split_stride = dq_accum.stride(0);
  #else
  params.dq_accum_split_stride = 0;
  #endif
  params.rng_state = reinterpret_cast<uint64_t*>(rng_state.data_ptr());

  params.b = batch;
  params.h = heads;
  params.h_k = heads;
  params.h_h_k_ratio = 1;
  params.seqlen_q = seqlen;
  params.seqlen_k = seqlen;
  params.seqlen_q_rounded = seqlen_rounded;
  params.seqlen_k_rounded = seqlen_rounded;
  params.d = head_dim;
  params.d_rounded = head_dim;
  params.scale_softmax = static_cast<float>(softmax_scale);
  params.scale_softmax_log2 = static_cast<float>(softmax_scale * M_LOG2E);
  params.p_dropout = 1.0f;
  params.p_dropout_in_uint8_t = 255;
  params.rp_dropout = 1.0f;
  params.scale_softmax_rp_dropout = static_cast<float>(softmax_scale);
  params.window_size_left = -1;
  params.window_size_right = -1;
  params.softcap = 0.0f;
  params.is_causal = false;
  params.is_seqlens_k_cumulative = true;
  params.unpadded_lse = false;
  params.seqlenq_ngroups_swapped = false;
  #if defined(LIFERNEL_DIRECT_DQ) && LIFERNEL_DIRECT_DQ
  // The serial-K launch maps blockIdx.x to batch, not to a deterministic
  // split.  Setting this flag would make the shared Flash address helper add
  // blockIdx.x * dq_accum_split_stride a second time and address outside the
  // batch allocation.  Serial-K already has one fixed-order CTA per
  // batch/head, so no split buffer is required for determinism.
  params.deterministic = false;
  #elif defined(LIFERNEL_FIXED_REDUCTION) && LIFERNEL_FIXED_REDUCTION
  params.deterministic = true;
  #else
  params.deterministic = false;
  #endif

  params.lifernel_pair_bias_ptr = pair_bias_for_kernel.data_ptr();
  #if defined(LIFERNEL_DEFER_DBIAS) && LIFERNEL_DEFER_DBIAS
  params.lifernel_pair_dbias_ptr = nullptr;
  #else
  params.lifernel_pair_dbias_ptr = dbias.data_ptr();
  #endif
  params.lifernel_pair_bias_head_stride = pair_bias_for_kernel.stride(0);
  params.lifernel_pair_bias_row_stride = pair_bias_for_kernel.stride(1);
  params.lifernel_pair_dbias_head_stride = dbias.stride(0);
  params.lifernel_pair_dbias_row_stride = dbias.stride(1);
  if (saved_probability.has_value()) {
    const auto& probability = saved_probability.value();
    TORCH_CHECK(probability.is_cuda() && probability.scalar_type() == q.scalar_type(),
                "saved_probability must be CUDA and match q dtype");
    TORCH_CHECK(probability.dim() == 4 && probability.size(0) == batch &&
                probability.size(1) == heads && probability.size(2) == seqlen &&
                probability.size(3) == seqlen,
                "saved_probability must be [batch, heads, sequence, sequence]");
    TORCH_CHECK(probability.stride(3) == 1,
                "saved_probability key dimension must be contiguous");
    params.lifernel_saved_probability_ptr = probability.data_ptr();
    params.lifernel_saved_probability_batch_stride = probability.stride(0);
    params.lifernel_saved_probability_head_stride = probability.stride(1);
    params.lifernel_saved_probability_row_stride = probability.stride(2);
  } else {
    params.lifernel_saved_probability_ptr = nullptr;
    params.lifernel_saved_probability_batch_stride = 0;
    params.lifernel_saved_probability_head_stride = 0;
    params.lifernel_saved_probability_row_stride = 0;
  }
  params.lifernel_grad_score_ptr =
      grad_score.defined() ? grad_score.data_ptr() : nullptr;
  params.lifernel_grad_score_batch_stride =
      grad_score.defined() ? grad_score.stride(0) : 0;
  params.lifernel_grad_score_head_stride =
      grad_score.defined() ? grad_score.stride(1) : 0;
  params.lifernel_grad_score_row_stride =
      grad_score.defined() ? grad_score.stride(2) : 0;

  auto cuda_stream = c10::cuda::getCurrentCUDAStream(q.device().index());
  auto stream = cuda_stream.stream();
  FLASH_NAMESPACE::run_mha_bwd_<cutlass::bfloat16_t, head_dim, false>(params, stream);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  // The Flash pipeline is asynchronous and consumes wrapper-local staging
  // allocations after this C++ function has returned.  Associate every such
  // allocation with the launch stream so the CUDA caching allocator cannot
  // recycle it early (which previously corrupted the final K/V head during
  // multi-step training).
  record_tensor_on_stream(q, cuda_stream);
  record_tensor_on_stream(k, cuda_stream);
  record_tensor_on_stream(v, cuda_stream);
  record_tensor_on_stream(pair_bias, cuda_stream);
  record_tensor_on_stream(pair_bias_for_kernel, cuda_stream);
  record_tensor_on_stream(softmax_lse, cuda_stream);
  record_tensor_on_stream(out, cuda_stream);
  record_tensor_on_stream(dout, cuda_stream);
  if (precomputed_softmax_d.has_value()) {
    record_tensor_on_stream(precomputed_softmax_d.value(), cuda_stream);
  }
  if (saved_probability.has_value()) {
    record_tensor_on_stream(saved_probability.value(), cuda_stream);
  }
  if (saved_grad_score.has_value()) {
    record_tensor_on_stream(saved_grad_score.value(), cuda_stream);
  }
  record_tensor_on_stream(dq_accum, cuda_stream);
  record_tensor_on_stream(softmax_d, cuda_stream);
  record_tensor_on_stream(rng_state, cuda_stream);
  #if defined(LIFERNEL_DEBUG_SYNC_BEFORE_TEMP_DESTRUCT) && LIFERNEL_DEBUG_SYNC_BEFORE_TEMP_DESTRUCT
  // Diagnostic only.  Synchronizing while wrapper-local staging tensors are
  // still alive distinguishes an asynchronous temporary-lifetime bug from a
  // coverage/arithmetic bug in the CUDA epilogue.  Product builds must not
  // enable this because it intentionally serializes every backward call.
  C10_CUDA_CHECK(cudaStreamSynchronize(stream));
  #endif
  #if defined(LIFERNEL_DEFER_DBIAS) && LIFERNEL_DEFER_DBIAS
  // The fused per-element atomic path performs batch=N contended atomics for
  // every bias element.  A dedicated fixed-axis reduction consumes the BF16
  // dS that this research kernel already exports, removes the contention, and
  // matches the frozen Torch boundary (BF16 dS -> FP32 sum over outer).
  dbias = at::sum(grad_score, at::IntArrayRef{0}, false, at::kFloat);
  #endif
  if (grad_score.defined()) {
    return {dq, dk, dv, dbias, grad_score};
  }
  return {dq, dk, dv, dbias};
}
#endif

}  // namespace

#ifndef LIFERNEL_FLASH_LIBRARY_NAMESPACE
#define LIFERNEL_FLASH_LIBRARY_NAMESPACE lifernel_flash_pair_bias_probe
#endif

TORCH_LIBRARY(LIFERNEL_FLASH_LIBRARY_NAMESPACE, m) {
  m.def("forward(Tensor q, Tensor k, Tensor v, Tensor pair_bias, float softmax_scale) -> Tensor[]");
  m.impl("forward", &forward);
  m.def("forward_from_lse(Tensor q, Tensor k, Tensor v, Tensor pair_bias, Tensor softmax_lse, float softmax_scale) -> Tensor");
  m.impl("forward_from_lse", &forward_from_lse);
#if !defined(LIFERNEL_FLASH_FORWARD_ONLY)
  m.def("backward(Tensor q, Tensor k, Tensor v, Tensor pair_bias, Tensor softmax_lse, Tensor out, Tensor dout, float softmax_scale, Tensor? precomputed_softmax_d=None, Tensor? saved_probability=None, Tensor? saved_grad_score=None) -> Tensor[]");
  m.impl("backward", &backward);
#endif
}
