// SPDX-License-Identifier: Apache-2.0
// Lifernel-owned SM80 dual-mainloop Triangle Attention backward producer.
//
// One CTA forms a 64x64 QK tile and the matching dO.V^T tile with BF16
// Tensor Cores, then consumes both accumulator tiles on chip to produce the
// BF16 P/dS boundary and FP32 shared-bias gradient.  Only P and dS reach
// global memory; the transient score and dP products never do.
#include <ATen/ATen.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <torch/library.h>

#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <mma.h>

#include <cmath>
#include <tuple>

namespace {

constexpr int kTileM = 64;
constexpr int kTileN = 64;
constexpr int kHeadDim = 32;
constexpr int kThreads = 256;

struct alignas(16) DualMainloopShared {
  __nv_bfloat16 query[kTileM * kHeadDim];
  __nv_bfloat16 grad_output[kTileM * kHeadDim];
  __nv_bfloat16 key[kTileN * kHeadDim];
  __nv_bfloat16 value[kTileN * kHeadDim];
  float score[kTileM * kTileN];
  float grad_probability[kTileM * kTileN];
};

__device__ __forceinline__ float warp_sum(float value) {
  #pragma unroll
  for (int offset = 16; offset > 0; offset >>= 1) {
    value += __shfl_down_sync(0xffffffffu, value, offset);
  }
  return value;
}

__global__ void output_delta_kernel(
    const at::BFloat16* output,
    const at::BFloat16* grad_output,
    float* delta,
    int64_t rows) {
  const int64_t row = int64_t(blockIdx.x);
  if (row >= rows) return;
  float value = 0.0f;
  for (int channel = int(threadIdx.x); channel < kHeadDim; channel += 32) {
    const int64_t index = row * kHeadDim + channel;
    value += __bfloat162float(
                 *reinterpret_cast<const __nv_bfloat16*>(grad_output + index)) *
             __bfloat162float(
                 *reinterpret_cast<const __nv_bfloat16*>(output + index));
  }
  value = warp_sum(value);
  if (threadIdx.x == 0) delta[row] = value;
}

__global__ void dual_mainloop_probability_gradient_kernel(
    const at::BFloat16* query,
    const at::BFloat16* key,
    const at::BFloat16* value,
    const float* bias,
    const bool* mask,
    const float* lse,
    const at::BFloat16* output,
    const at::BFloat16* grad_output,
    const float* delta,
    at::BFloat16* probability,
    at::BFloat16* grad_score,
    float* bias_grad,
    int64_t outer,
    int64_t heads,
    int64_t queries,
    int64_t keys,
    float scale) {
  using namespace nvcuda;
  __shared__ DualMainloopShared shared;

  const int64_t outer_head = int64_t(blockIdx.z);
  const int64_t outer_index = outer_head / heads;
  const int64_t head = outer_head % heads;
  if (outer_index >= outer) return;

  const int query_start = int(blockIdx.x) * kTileM;
  const int key_start = int(blockIdx.y) * kTileN;
  const int tid = int(threadIdx.x);

  // Stage both independent GEMM operand pairs. The original K/V [N,D]
  // layout is exactly the column-major [D,N] layout consumed by WMMA B.
  const int vector_row = tid / 4;
  const int vector_channel = (tid % 4) * 8;
  const int vector_element = vector_row * kHeadDim + vector_channel;
  const int q_index = query_start + vector_row;
  uint4 q_vector = make_uint4(0, 0, 0, 0);
  uint4 go_vector = make_uint4(0, 0, 0, 0);
  if (q_index < queries) {
    const int64_t index =
        ((outer_index * heads + head) * queries + q_index) * kHeadDim +
        vector_channel;
    q_vector = *reinterpret_cast<const uint4*>(query + index);
    go_vector = *reinterpret_cast<const uint4*>(grad_output + index);
  }
  *reinterpret_cast<uint4*>(shared.query + vector_element) = q_vector;
  *reinterpret_cast<uint4*>(shared.grad_output + vector_element) = go_vector;

  const int k_index = key_start + vector_row;
  uint4 k_vector = make_uint4(0, 0, 0, 0);
  uint4 v_vector = make_uint4(0, 0, 0, 0);
  if (k_index < keys) {
    const int64_t index =
        ((outer_index * heads + head) * keys + k_index) * kHeadDim +
        vector_channel;
    k_vector = *reinterpret_cast<const uint4*>(key + index);
    v_vector = *reinterpret_cast<const uint4*>(value + index);
  }
  *reinterpret_cast<uint4*>(shared.key + vector_element) = k_vector;
  *reinterpret_cast<uint4*>(shared.value + vector_element) = v_vector;
  __syncthreads();

  const int warp = tid / 32;
  #pragma unroll
  for (int pass = 0; pass < 2; ++pass) {
    const int tile = warp + pass * 8;
    const int tile_row = tile / 4;
    const int tile_col = tile % 4;
    wmma::fragment<wmma::matrix_a, 16, 16, 16, __nv_bfloat16,
                   wmma::row_major>
        q_fragment;
    wmma::fragment<wmma::matrix_a, 16, 16, 16, __nv_bfloat16,
                   wmma::row_major>
        go_fragment;
    wmma::fragment<wmma::matrix_b, 16, 16, 16, __nv_bfloat16,
                   wmma::col_major>
        k_fragment;
    wmma::fragment<wmma::matrix_b, 16, 16, 16, __nv_bfloat16,
                   wmma::col_major>
        v_fragment;
    wmma::fragment<wmma::accumulator, 16, 16, 16, float> score_fragment;
    wmma::fragment<wmma::accumulator, 16, 16, 16, float>
        grad_probability_fragment;
    wmma::fill_fragment(score_fragment, 0.0f);
    wmma::fill_fragment(grad_probability_fragment, 0.0f);

    #pragma unroll
    for (int k_offset = 0; k_offset < kHeadDim; k_offset += 16) {
      wmma::load_matrix_sync(
          q_fragment,
          shared.query + tile_row * 16 * kHeadDim + k_offset,
          kHeadDim);
      wmma::load_matrix_sync(
          go_fragment,
          shared.grad_output + tile_row * 16 * kHeadDim + k_offset,
          kHeadDim);
      wmma::load_matrix_sync(
          k_fragment,
          shared.key + tile_col * 16 * kHeadDim + k_offset,
          kHeadDim);
      wmma::load_matrix_sync(
          v_fragment,
          shared.value + tile_col * 16 * kHeadDim + k_offset,
          kHeadDim);
      wmma::mma_sync(score_fragment, q_fragment, k_fragment, score_fragment);
      wmma::mma_sync(
          grad_probability_fragment,
          go_fragment,
          v_fragment,
          grad_probability_fragment);
    }
    // Operand storage is dead after every warp has loaded its final K slice.
    // A block barrier below separates this write from pointwise consumption.
    wmma::store_matrix_sync(
        shared.score + tile_row * 16 * kTileN + tile_col * 16,
        score_fragment,
        kTileN,
        wmma::mem_row_major);
    wmma::store_matrix_sync(
        shared.grad_probability + tile_row * 16 * kTileN + tile_col * 16,
        grad_probability_fragment,
        kTileN,
        wmma::mem_row_major);
  }
  __syncthreads();

  for (int element = tid; element < kTileM * kTileN; element += kThreads) {
    const int row = element / kTileN;
    const int column = element % kTileN;
    const int q_index = query_start + row;
    const int k_index = key_start + column;
    if (q_index >= queries || k_index >= keys) continue;
    const int64_t tensor_index =
        ((outer_index * heads + head) * queries + q_index) * keys + k_index;
    const int64_t bias_index = (head * queries + q_index) * keys + k_index;
    float p = 0.0f;
    if (mask[outer_index * keys + k_index]) {
      const float scaled = __fmul_rn(shared.score[element], scale);
      const float logit = __fadd_rn(scaled, bias[bias_index]);
      p = expf(__fsub_rn(
          logit,
          lse[(outer_index * heads + head) * queries + q_index]));
    }
    const float row_delta =
        delta[(outer_index * heads + head) * queries + q_index];
    const float ds = p * (shared.grad_probability[element] - row_delta);
    *reinterpret_cast<__nv_bfloat16*>(probability + tensor_index) =
        __float2bfloat16_rn(p);
    *reinterpret_cast<__nv_bfloat16*>(grad_score + tensor_index) =
        __float2bfloat16_rn(ds);
    atomicAdd(bias_grad + bias_index, ds);
  }
}

#ifdef LIFERNEL_FUSED_CONSUMER_PROBE
// Complete the three backward contractions inside the producer CTA.  The
// QK/dO.V accumulators are converted to BF16 P/dS in shared memory, then fed
// directly to WMMA consumers.  Only the O(N^2*D) FP32 output gradients reach
// global memory.  Cross-key/query tile partials are accumulated atomically;
// this is the fast numerical boundary and is intentionally a separate
// research operator until the E2E tolerance gate passes.
__global__ void fused_consumer_backward_kernel(
    const at::BFloat16* query,
    const at::BFloat16* key,
    const at::BFloat16* value,
    const float* bias,
    const bool* mask,
    const float* lse,
    const at::BFloat16* output,
    const at::BFloat16* grad_output,
    const float* delta,
    float* query_grad,
    float* key_grad,
    float* value_grad,
    float* bias_grad,
    int64_t outer,
    int64_t heads,
    int64_t queries,
    int64_t keys,
    float scale) {
  using namespace nvcuda;
  __shared__ DualMainloopShared shared;

  const int64_t outer_head = int64_t(blockIdx.z);
  const int64_t outer_index = outer_head / heads;
  const int64_t head = outer_head % heads;
  if (outer_index >= outer) return;

  const int query_start = int(blockIdx.x) * kTileM;
  const int key_start = int(blockIdx.y) * kTileN;
  const int tid = int(threadIdx.x);
  const int warp = tid / 32;

  const int vector_row = tid / 4;
  const int vector_channel = (tid % 4) * 8;
  const int vector_element = vector_row * kHeadDim + vector_channel;
  const int q_index = query_start + vector_row;
  uint4 q_vector = make_uint4(0, 0, 0, 0);
  uint4 go_vector = make_uint4(0, 0, 0, 0);
  if (q_index < queries) {
    const int64_t index =
        (outer_head * queries + q_index) * kHeadDim + vector_channel;
    q_vector = *reinterpret_cast<const uint4*>(query + index);
    go_vector = *reinterpret_cast<const uint4*>(grad_output + index);
  }
  *reinterpret_cast<uint4*>(shared.query + vector_element) = q_vector;
  *reinterpret_cast<uint4*>(shared.grad_output + vector_element) = go_vector;

  const int k_index = key_start + vector_row;
  uint4 k_vector = make_uint4(0, 0, 0, 0);
  uint4 v_vector = make_uint4(0, 0, 0, 0);
  if (k_index < keys) {
    const int64_t index =
        (outer_head * keys + k_index) * kHeadDim + vector_channel;
    k_vector = *reinterpret_cast<const uint4*>(key + index);
    v_vector = *reinterpret_cast<const uint4*>(value + index);
  }
  *reinterpret_cast<uint4*>(shared.key + vector_element) = k_vector;
  *reinterpret_cast<uint4*>(shared.value + vector_element) = v_vector;
  __syncthreads();

  #pragma unroll
  for (int pass = 0; pass < 2; ++pass) {
    const int tile = warp + pass * 8;
    const int tile_row = tile / 4;
    const int tile_col = tile % 4;
    wmma::fragment<wmma::matrix_a, 16, 16, 16, __nv_bfloat16,
                   wmma::row_major> q_fragment;
    wmma::fragment<wmma::matrix_a, 16, 16, 16, __nv_bfloat16,
                   wmma::row_major> go_fragment;
    wmma::fragment<wmma::matrix_b, 16, 16, 16, __nv_bfloat16,
                   wmma::col_major> k_fragment;
    wmma::fragment<wmma::matrix_b, 16, 16, 16, __nv_bfloat16,
                   wmma::col_major> v_fragment;
    wmma::fragment<wmma::accumulator, 16, 16, 16, float> score_fragment;
    wmma::fragment<wmma::accumulator, 16, 16, 16, float> dp_fragment;
    wmma::fill_fragment(score_fragment, 0.0f);
    wmma::fill_fragment(dp_fragment, 0.0f);
    #pragma unroll
    for (int offset = 0; offset < kHeadDim; offset += 16) {
      wmma::load_matrix_sync(
          q_fragment, shared.query + tile_row * 16 * kHeadDim + offset,
          kHeadDim);
      wmma::load_matrix_sync(
          go_fragment,
          shared.grad_output + tile_row * 16 * kHeadDim + offset, kHeadDim);
      wmma::load_matrix_sync(
          k_fragment, shared.key + tile_col * 16 * kHeadDim + offset,
          kHeadDim);
      wmma::load_matrix_sync(
          v_fragment, shared.value + tile_col * 16 * kHeadDim + offset,
          kHeadDim);
      wmma::mma_sync(score_fragment, q_fragment, k_fragment, score_fragment);
      wmma::mma_sync(dp_fragment, go_fragment, v_fragment, dp_fragment);
    }
    wmma::store_matrix_sync(
        shared.score + tile_row * 16 * kTileN + tile_col * 16,
        score_fragment, kTileN, wmma::mem_row_major);
    wmma::store_matrix_sync(
        shared.grad_probability + tile_row * 16 * kTileN + tile_col * 16,
        dp_fragment, kTileN, wmma::mem_row_major);
  }
  __syncthreads();

  auto* probability = reinterpret_cast<__nv_bfloat16*>(shared.score);
  auto* grad_score = reinterpret_cast<__nv_bfloat16*>(shared.grad_probability);
  // BF16 P occupies only the lower half of score's former FP32 storage.  The
  // now-dead upper half is exactly 8 KiB, enough for eight 16x16 FP32 output
  // fragments, so the fused path stays within the original 48 KiB footprint.
  float* gradient_tile = shared.score + (kTileM * kTileN) / 2;
  constexpr int kElementsPerThread =
      (kTileM * kTileN + kThreads - 1) / kThreads;
  float local_probability[kElementsPerThread];
  float local_grad_score[kElementsPerThread];
  #pragma unroll
  for (int ordinal = 0; ordinal < kElementsPerThread; ++ordinal) {
    const int element = tid + ordinal * kThreads;
    const int row = element / kTileN;
    const int column = element % kTileN;
    const int global_q = query_start + row;
    const int global_k = key_start + column;
    float p = 0.0f;
    float ds = 0.0f;
    if (global_q < queries && global_k < keys) {
      const int64_t bias_index =
          (head * queries + global_q) * keys + global_k;
      if (mask[outer_index * keys + global_k]) {
        const float scaled = __fmul_rn(shared.score[element], scale);
        const float logit = __fadd_rn(scaled, bias[bias_index]);
        p = expf(__fsub_rn(
            logit, lse[(outer_head * queries) + global_q]));
      }
      ds = p * (shared.grad_probability[element] -
                delta[(outer_head * queries) + global_q]);
      atomicAdd(bias_grad + bias_index, ds);
    }
    local_probability[ordinal] = p;
    local_grad_score[ordinal] = ds;
  }
  // Every FP32 score/dP load must complete before the packed BF16 stores
  // reuse those same shared-memory arrays.
  __syncthreads();
  #pragma unroll
  for (int ordinal = 0; ordinal < kElementsPerThread; ++ordinal) {
    const int element = tid + ordinal * kThreads;
    probability[element] = __float2bfloat16_rn(local_probability[ordinal]);
    grad_score[element] = __float2bfloat16_rn(local_grad_score[ordinal]);
  }
  __syncthreads();

  const int out_row_tile = warp / 2;
  const int out_col_tile = warp % 2;

  // dQ_partial = dS @ K.
  {
    wmma::fragment<wmma::matrix_a, 16, 16, 16, __nv_bfloat16,
                   wmma::row_major> a;
    wmma::fragment<wmma::matrix_b, 16, 16, 16, __nv_bfloat16,
                   wmma::row_major> b;
    wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc;
    wmma::fill_fragment(acc, 0.0f);
    #pragma unroll
    for (int offset = 0; offset < kTileN; offset += 16) {
      wmma::load_matrix_sync(
          a, grad_score + out_row_tile * 16 * kTileN + offset, kTileN);
      wmma::load_matrix_sync(
          b, shared.key + offset * kHeadDim + out_col_tile * 16,
          kHeadDim);
      wmma::mma_sync(acc, a, b, acc);
    }
    wmma::store_matrix_sync(
        gradient_tile + warp * 16 * 16, acc, 16,
        wmma::mem_row_major);
  }
  __syncthreads();
  for (int element = tid; element < 8 * 16 * 16; element += kThreads) {
    const int owner = element / (16 * 16);
    const int local = element % (16 * 16);
    const int global_q = query_start + (owner / 2) * 16 + local / 16;
    const int channel = (owner % 2) * 16 + local % 16;
    if (global_q < queries) {
      atomicAdd(
          query_grad + (outer_head * queries + global_q) * kHeadDim + channel,
          gradient_tile[element] * scale);
    }
  }
  __syncthreads();

  // dK_partial = dS^T @ Q.
  {
    wmma::fragment<wmma::matrix_a, 16, 16, 16, __nv_bfloat16,
                   wmma::col_major> a;
    wmma::fragment<wmma::matrix_b, 16, 16, 16, __nv_bfloat16,
                   wmma::row_major> b;
    wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc;
    wmma::fill_fragment(acc, 0.0f);
    #pragma unroll
    for (int offset = 0; offset < kTileM; offset += 16) {
      wmma::load_matrix_sync(
          a, grad_score + offset * kTileN + out_row_tile * 16, kTileN);
      wmma::load_matrix_sync(
          b, shared.query + offset * kHeadDim + out_col_tile * 16,
          kHeadDim);
      wmma::mma_sync(acc, a, b, acc);
    }
    wmma::store_matrix_sync(
        gradient_tile + warp * 16 * 16, acc, 16,
        wmma::mem_row_major);
  }
  __syncthreads();
  for (int element = tid; element < 8 * 16 * 16; element += kThreads) {
    const int owner = element / (16 * 16);
    const int local = element % (16 * 16);
    const int global_k = key_start + (owner / 2) * 16 + local / 16;
    const int channel = (owner % 2) * 16 + local % 16;
    if (global_k < keys) {
      atomicAdd(
          key_grad + (outer_head * keys + global_k) * kHeadDim + channel,
          gradient_tile[element] * scale);
    }
  }
  __syncthreads();

  // dV_partial = P^T @ dO.
  {
    wmma::fragment<wmma::matrix_a, 16, 16, 16, __nv_bfloat16,
                   wmma::col_major> a;
    wmma::fragment<wmma::matrix_b, 16, 16, 16, __nv_bfloat16,
                   wmma::row_major> b;
    wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc;
    wmma::fill_fragment(acc, 0.0f);
    #pragma unroll
    for (int offset = 0; offset < kTileM; offset += 16) {
      wmma::load_matrix_sync(
          a, probability + offset * kTileN + out_row_tile * 16, kTileN);
      wmma::load_matrix_sync(
          b, shared.grad_output + offset * kHeadDim + out_col_tile * 16,
          kHeadDim);
      wmma::mma_sync(acc, a, b, acc);
    }
    wmma::store_matrix_sync(
        gradient_tile + warp * 16 * 16, acc, 16,
        wmma::mem_row_major);
  }
  __syncthreads();
  for (int element = tid; element < 8 * 16 * 16; element += kThreads) {
    const int owner = element / (16 * 16);
    const int local = element % (16 * 16);
    const int global_k = key_start + (owner / 2) * 16 + local / 16;
    const int channel = (owner % 2) * 16 + local % 16;
    if (global_k < keys) {
      atomicAdd(
          value_grad + (outer_head * keys + global_k) * kHeadDim + channel,
          gradient_tile[element]);
    }
  }
}
#endif

std::tuple<at::Tensor, at::Tensor, at::Tensor, at::Tensor>
dual_mainloop_backward_impl(
    const at::Tensor& query,
    const at::Tensor& key,
    const at::Tensor& value,
    const at::Tensor& bias,
    const at::Tensor& mask,
    const at::Tensor& lse,
    const at::Tensor& output,
    const at::Tensor& grad_output,
    double scale) {
  TORCH_CHECK(query.is_cuda(), "dual mainloop requires CUDA tensors");
  TORCH_CHECK(query.scalar_type() == at::kBFloat16,
              "dual mainloop currently supports BF16 only");
  TORCH_CHECK(query.dim() == 4 && query.size(3) == kHeadDim,
              "dual mainloop requires [outer,heads,N,32]");
  TORCH_CHECK(key.sizes() == value.sizes(), "K/V shapes must match");
  TORCH_CHECK(output.sizes() == query.sizes() &&
                  grad_output.sizes() == query.sizes(),
              "output gradients must match Q");
  TORCH_CHECK(query.size(0) == key.size(0) &&
                  query.size(1) == key.size(1),
              "Q/K outer and head dimensions must match");
  TORCH_CHECK(bias.scalar_type() == at::kFloat && mask.scalar_type() == at::kBool &&
                  lse.scalar_type() == at::kFloat,
              "bias/lse must be FP32 and mask bool");

  const c10::cuda::CUDAGuard guard(query.device());
  const auto q = query.contiguous();
  const auto k = key.contiguous();
  const auto v = value.contiguous();
  const auto b = bias.contiguous();
  const auto m = mask.contiguous();
  const auto row_lse = lse.contiguous();
  const auto out = output.contiguous();
  const auto dout = grad_output.contiguous();

  const int64_t outer = q.size(0);
  const int64_t heads = q.size(1);
  const int64_t queries = q.size(2);
  const int64_t keys = k.size(2);
  auto probability = at::empty(
      {outer, heads, queries, keys}, query.options());
  auto grad_score = at::empty_like(probability);
  auto bias_grad = at::zeros({heads, queries, keys}, bias.options());
  auto delta = at::empty({outer, heads, queries}, bias.options());

  const dim3 grid(
      static_cast<unsigned>((queries + kTileM - 1) / kTileM),
      static_cast<unsigned>((keys + kTileN - 1) / kTileN),
      static_cast<unsigned>(outer * heads));
  auto stream = at::cuda::getCurrentCUDAStream(query.get_device());
  const int64_t rows = outer * heads * queries;
  output_delta_kernel<<<static_cast<unsigned>(rows), 32, 0, stream.stream()>>>(
      out.const_data_ptr<at::BFloat16>(),
      dout.const_data_ptr<at::BFloat16>(),
      delta.mutable_data_ptr<float>(),
      rows);
  dual_mainloop_probability_gradient_kernel
      <<<grid, kThreads, 0, stream.stream()>>>(
          q.const_data_ptr<at::BFloat16>(),
          k.const_data_ptr<at::BFloat16>(),
          v.const_data_ptr<at::BFloat16>(),
          b.const_data_ptr<float>(),
          m.const_data_ptr<bool>(),
          row_lse.const_data_ptr<float>(),
          out.const_data_ptr<at::BFloat16>(),
          dout.const_data_ptr<at::BFloat16>(),
          delta.const_data_ptr<float>(),
          probability.mutable_data_ptr<at::BFloat16>(),
          grad_score.mutable_data_ptr<at::BFloat16>(),
          bias_grad.mutable_data_ptr<float>(),
          outer, heads, queries, keys, static_cast<float>(scale));
  C10_CUDA_KERNEL_LAUNCH_CHECK();

  auto query_grad = at::matmul(grad_score, k);
  query_grad.mul_(scale);
  auto key_grad = at::matmul(grad_score.transpose(-1, -2), q);
  key_grad.mul_(scale);
  auto value_grad = at::matmul(
      probability.transpose(-1, -2), dout);
  return {query_grad, key_grad, value_grad, bias_grad};
}

std::tuple<at::Tensor, at::Tensor, at::Tensor, at::Tensor>
dual_mainloop_backward(
    const at::Tensor& query,
    const at::Tensor& key,
    const at::Tensor& value,
    const at::Tensor& bias,
    const at::Tensor& mask,
    const at::Tensor& lse,
    const at::Tensor& output,
    const at::Tensor& grad_output,
    double scale) {
  return dual_mainloop_backward_impl(
      query, key, value, bias, mask, lse, output, grad_output, scale);
}

#ifdef LIFERNEL_FUSED_CONSUMER_PROBE
std::tuple<at::Tensor, at::Tensor, at::Tensor, at::Tensor>
fused_consumer_backward(
    const at::Tensor& query,
    const at::Tensor& key,
    const at::Tensor& value,
    const at::Tensor& bias,
    const at::Tensor& mask,
    const at::Tensor& lse,
    const at::Tensor& output,
    const at::Tensor& grad_output,
    double scale) {
  TORCH_CHECK(query.is_cuda(), "fused consumer requires CUDA tensors");
  TORCH_CHECK(query.scalar_type() == at::kBFloat16,
              "fused consumer currently supports BF16 only");
  TORCH_CHECK(query.dim() == 4 && query.size(3) == kHeadDim,
              "fused consumer requires [outer,heads,N,32]");
  TORCH_CHECK(key.sizes() == value.sizes(), "K/V shapes must match");
  TORCH_CHECK(output.sizes() == query.sizes() &&
                  grad_output.sizes() == query.sizes(),
              "output gradients must match Q");
  TORCH_CHECK(query.size(0) == key.size(0) &&
                  query.size(1) == key.size(1),
              "Q/K outer and head dimensions must match");
  TORCH_CHECK(bias.scalar_type() == at::kFloat &&
                  mask.scalar_type() == at::kBool &&
                  lse.scalar_type() == at::kFloat,
              "bias/lse must be FP32 and mask bool");

  const c10::cuda::CUDAGuard guard(query.device());
  const auto q = query.contiguous();
  const auto k = key.contiguous();
  const auto v = value.contiguous();
  const auto b = bias.contiguous();
  const auto m = mask.contiguous();
  const auto row_lse = lse.contiguous();
  const auto out = output.contiguous();
  const auto dout = grad_output.contiguous();
  const int64_t outer = q.size(0);
  const int64_t heads = q.size(1);
  const int64_t queries = q.size(2);
  const int64_t keys = k.size(2);

  auto q_grad_float = at::zeros(q.sizes(), q.options().dtype(at::kFloat));
  auto k_grad_float = at::zeros(k.sizes(), k.options().dtype(at::kFloat));
  auto v_grad_float = at::zeros(v.sizes(), v.options().dtype(at::kFloat));
  auto bias_grad = at::zeros({heads, queries, keys}, bias.options());
  auto delta = at::empty({outer, heads, queries}, bias.options());

  auto stream = at::cuda::getCurrentCUDAStream(query.get_device());
  const int64_t rows = outer * heads * queries;
  output_delta_kernel<<<static_cast<unsigned>(rows), 32, 0, stream.stream()>>>(
      out.const_data_ptr<at::BFloat16>(),
      dout.const_data_ptr<at::BFloat16>(),
      delta.mutable_data_ptr<float>(), rows);
  const dim3 grid(
      static_cast<unsigned>((queries + kTileM - 1) / kTileM),
      static_cast<unsigned>((keys + kTileN - 1) / kTileN),
      static_cast<unsigned>(outer * heads));
  fused_consumer_backward_kernel<<<grid, kThreads, 0, stream.stream()>>>(
      q.const_data_ptr<at::BFloat16>(),
      k.const_data_ptr<at::BFloat16>(),
      v.const_data_ptr<at::BFloat16>(),
      b.const_data_ptr<float>(),
      m.const_data_ptr<bool>(),
      row_lse.const_data_ptr<float>(),
      out.const_data_ptr<at::BFloat16>(),
      dout.const_data_ptr<at::BFloat16>(),
      delta.const_data_ptr<float>(),
      q_grad_float.mutable_data_ptr<float>(),
      k_grad_float.mutable_data_ptr<float>(),
      v_grad_float.mutable_data_ptr<float>(),
      bias_grad.mutable_data_ptr<float>(),
      outer, heads, queries, keys, static_cast<float>(scale));
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return {
      q_grad_float.to(query.scalar_type()),
      k_grad_float.to(key.scalar_type()),
      v_grad_float.to(value.scalar_type()),
      bias_grad};
}
#endif

}  // namespace

#ifdef LIFERNEL_FUSED_CONSUMER_PROBE
TORCH_LIBRARY(lifernel_fused_consumer_probe, m) {
  m.def("backward(Tensor query, Tensor key, Tensor value, Tensor bias, "
        "Tensor mask, Tensor lse, Tensor output, Tensor grad_output, "
        "float scale) -> (Tensor, Tensor, Tensor, Tensor)");
}

TORCH_LIBRARY_IMPL(lifernel_fused_consumer_probe, CUDA, m) {
  m.impl("backward", &fused_consumer_backward);
}
#else
TORCH_LIBRARY(lifernel_dual_mainloop, m) {
  m.def("backward(Tensor query, Tensor key, Tensor value, Tensor bias, Tensor mask, "
        "Tensor lse, Tensor output, Tensor grad_output, float scale) "
        "-> (Tensor, Tensor, Tensor, Tensor)");
}

TORCH_LIBRARY_IMPL(lifernel_dual_mainloop, CUDA, m) {
  m.impl("backward", &dual_mainloop_backward);
}
#endif
