// SPDX-License-Identifier: BSD-3-Clause
// Lifernel adaptation: arbitrary shared pair bias for Triangle Attention.
#pragma once

#include <cuda_bf16.h>
#include <cute/tensor.hpp>

namespace FLASH_NAMESPACE {

using namespace cute;

struct LifernelPairBias {
    const float* bias;
    const __nv_bfloat16* bias_bf16;
    float* dbias;
    int64_t bias_head_stride;
    int64_t bias_row_stride;
    int64_t dbias_head_stride;
    int64_t dbias_row_stride;
    float inverse_softmax_scale;
    bool is_bf16;

    __forceinline__ __device__ LifernelPairBias(
            const float* bias_, float* dbias_, int64_t bias_head_stride_,
            int64_t bias_row_stride_, int64_t dbias_head_stride_,
            int64_t dbias_row_stride_, float inverse_softmax_scale_,
            bool is_bf16_ = false)
        : bias(bias_),
          bias_bf16(reinterpret_cast<const __nv_bfloat16*>(bias_)), dbias(dbias_),
          bias_head_stride(bias_head_stride_),
          bias_row_stride(bias_row_stride_),
          dbias_head_stride(dbias_head_stride_),
          dbias_row_stride(dbias_row_stride_),
          inverse_softmax_scale(inverse_softmax_scale_), is_bf16(is_bf16_) {}

    __forceinline__ __device__ float load_one(int64_t offset) const {
#if defined(LIFERNEL_FLASH_PAIR_BIAS_BF16) && LIFERNEL_FLASH_PAIR_BIAS_BF16
        return __bfloat162float(bias_bf16[offset]);
#else
        return is_bf16 ? __bfloat162float(bias_bf16[offset]) : bias[offset];
#endif
    }

    template <typename Engine, typename Layout>
    __forceinline__ __device__ void load(
            Tensor<Engine, Layout>& values, int head, int col_offset_,
            int row_offset, int warp_row_stride) const {
        static_assert(Layout::rank == 2, "pair bias expects a 2D accumulator");
        const int lane = threadIdx.x % 32;
        const int col_offset = col_offset_ + (lane % 4) * 2;
        #pragma unroll
        for (int mi = 0; mi < size<0, 1>(values); ++mi) {
            const int row_base = row_offset + mi * warp_row_stride;
            #pragma unroll
            for (int i = 0; i < size<0, 0>(values); ++i) {
                const int row = row_base + i * 8;
                #pragma unroll
                for (int nj = 0; nj < size<1, 1>(values); ++nj) {
                    const int col_base = col_offset + nj * 8;
                    #pragma unroll
                    for (int j = 0; j < size<1, 0>(values); ++j) {
                        const int col = col_base + j;
                        // Keep the unscaled operand resident.  Scaling here
                        // would split the original score += bias * scale FMA
                        // into a multiply followed by an add and change BF16
                        // probability bits even though the algebra matches.
                        values(make_coord(i, mi), make_coord(j, nj)) =
                            bias == nullptr ? 0.0f
                                : load_one(head * bias_head_stride +
                                           row * bias_row_stride + col);
                    }
                }
            }
        }
    }

    template <typename ScoreEngine, typename BiasEngine, typename Layout>
    __forceinline__ __device__ void add_loaded(
            Tensor<ScoreEngine, Layout>& scores,
            const Tensor<BiasEngine, Layout>& values) const {
        #pragma unroll
        for (int mi = 0; mi < size<0, 1>(scores); ++mi) {
            #pragma unroll
            for (int i = 0; i < size<0, 0>(scores); ++i) {
                #pragma unroll
                for (int nj = 0; nj < size<1, 1>(scores); ++nj) {
                    #pragma unroll
                    for (int j = 0; j < size<1, 0>(scores); ++j) {
                        scores(make_coord(i, mi), make_coord(j, nj)) +=
                            values(make_coord(i, mi), make_coord(j, nj)) *
                            inverse_softmax_scale;
                    }
                }
            }
        }
    }

    template <typename Engine, typename Layout>
    __forceinline__ __device__ void add(
            Tensor<Engine, Layout>& scores, int head, int col_offset_,
            int row_offset, int warp_row_stride) const {
        static_assert(Layout::rank == 2, "pair bias expects a 2D accumulator");
        if (bias == nullptr) return;
        const int lane = threadIdx.x % 32;
        const int col_offset = col_offset_ + (lane % 4) * 2;
        #pragma unroll
        for (int mi = 0; mi < size<0, 1>(scores); ++mi) {
            const int row_base = row_offset + mi * warp_row_stride;
            #pragma unroll
            for (int i = 0; i < size<0, 0>(scores); ++i) {
                const int row = row_base + i * 8;
                #pragma unroll
                for (int nj = 0; nj < size<1, 1>(scores); ++nj) {
                    const int col_base = col_offset + nj * 8;
                    #pragma unroll
                    for (int j = 0; j < size<1, 0>(scores); ++j) {
                        const int col = col_base + j;
                        scores(make_coord(i, mi), make_coord(j, nj)) +=
                            load_one(head * bias_head_stride +
                                     row * bias_row_stride + col) *
                            inverse_softmax_scale;
                    }
                }
            }
        }
    }

    template <typename Engine, typename Layout>
    __forceinline__ __device__ void accumulate_grad(
            Tensor<Engine, Layout>& ds, int head, int col_offset_,
            int row_offset, int warp_row_stride, int seqlen_q,
            int seqlen_k) const {
        if (dbias == nullptr) return;
        const int lane = threadIdx.x % 32;
        const int col_offset = col_offset_ + (lane % 4) * 2;
        #pragma unroll
        for (int mi = 0; mi < size<0, 1>(ds); ++mi) {
            const int row_base = row_offset + mi * warp_row_stride;
            #pragma unroll
            for (int i = 0; i < size<0, 0>(ds); ++i) {
                const int row = row_base + i * 8;
                #pragma unroll
                for (int nj = 0; nj < size<1, 1>(ds); ++nj) {
                    const int col_base = col_offset + nj * 8;
                    #pragma unroll
                    for (int j = 0; j < size<1, 0>(ds); ++j) {
                        const int col = col_base + j;
                        if (row < seqlen_q && col < seqlen_k) {
                            atomicAdd(
                                dbias + head * dbias_head_stride +
                                    row * dbias_row_stride + col,
                                ds(make_coord(i, mi), make_coord(j, nj)));
                        }
                    }
                }
            }
        }
    }
};

// Convert the unscaled Flash score convention (QK + bias / scale) into the
// frozen OpenDDE BF16 logit boundary without materialising a score tensor.
// The following softmax must therefore use a unit natural scale.  This is a
// research-only numerical boundary; the ordinary Flash path is unchanged.
template <typename Element, typename Engine, typename Layout>
__forceinline__ __device__ void lifernel_scale_round_logits(
        Tensor<Engine, Layout>& scores, float scale) {
    #pragma unroll
    for (int i = 0; i < size(scores); ++i) {
        scores(i) = static_cast<float>(
            static_cast<Element>(scores(i) * scale));
    }
}

template <typename Element>
struct LifernelSavedProbability {
    const Element* probability;
    Element* grad_score;
    int64_t batch_stride;
    int64_t head_stride;
    int64_t row_stride;
    int64_t grad_score_batch_stride;
    int64_t grad_score_head_stride;
    int64_t grad_score_row_stride;

    __forceinline__ __device__ LifernelSavedProbability(
            const Element* probability_, int64_t batch_stride_,
            int64_t head_stride_, int64_t row_stride_, Element* grad_score_,
            int64_t grad_score_batch_stride_, int64_t grad_score_head_stride_,
            int64_t grad_score_row_stride_)
        : probability(probability_), grad_score(grad_score_),
          batch_stride(batch_stride_), head_stride(head_stride_),
          row_stride(row_stride_),
          grad_score_batch_stride(grad_score_batch_stride_),
          grad_score_head_stride(grad_score_head_stride_),
          grad_score_row_stride(grad_score_row_stride_) {}

    template <typename Engine, typename Layout>
    __forceinline__ __device__ void load(
            Tensor<Engine, Layout>& scores, int batch, int head,
            int col_offset_, int row_offset, int warp_row_stride,
            int seqlen_q, int seqlen_k) const {
        static_assert(Layout::rank == 2, "saved probability expects a 2D accumulator");
        const int lane = threadIdx.x % 32;
        const int col_offset = col_offset_ + (lane % 4) * 2;
        #pragma unroll
        for (int mi = 0; mi < size<0, 1>(scores); ++mi) {
            const int row_base = row_offset + mi * warp_row_stride;
            #pragma unroll
            for (int i = 0; i < size<0, 0>(scores); ++i) {
                const int row = row_base + i * 8;
                #pragma unroll
                for (int nj = 0; nj < size<1, 1>(scores); ++nj) {
                    const int col_base = col_offset + nj * 8;
                    #pragma unroll
                    for (int j = 0; j < size<1, 0>(scores); ++j) {
                        const int col = col_base + j;
                        scores(make_coord(i, mi), make_coord(j, nj)) =
                            row < seqlen_q && col < seqlen_k
                                ? static_cast<float>(probability[
                                      batch * batch_stride + head * head_stride +
                                      row * row_stride + col])
                                : 0.0f;
                    }
                }
            }
        }
    }

    template <typename Engine, typename Layout>
    __forceinline__ __device__ void store_gradient(
            Tensor<Engine, Layout>& ds, int batch, int head,
            int col_offset_, int row_offset, int warp_row_stride,
            int seqlen_q, int seqlen_k) const {
        if (grad_score == nullptr) return;
        const int lane = threadIdx.x % 32;
        const int col_offset = col_offset_ + (lane % 4) * 2;
        #pragma unroll
        for (int mi = 0; mi < size<0, 1>(ds); ++mi) {
            const int row_base = row_offset + mi * warp_row_stride;
            #pragma unroll
            for (int i = 0; i < size<0, 0>(ds); ++i) {
                const int row = row_base + i * 8;
                #pragma unroll
                for (int nj = 0; nj < size<1, 1>(ds); ++nj) {
                    const int col_base = col_offset + nj * 8;
                    #pragma unroll
                    for (int j = 0; j < size<1, 0>(ds); ++j) {
                        const int col = col_base + j;
                        if (row < seqlen_q && col < seqlen_k) {
                            grad_score[
                                batch * grad_score_batch_stride +
                                head * grad_score_head_stride +
                                row * grad_score_row_stride + col] =
                                static_cast<Element>(
                                    ds(make_coord(i, mi), make_coord(j, nj)));
                        }
                    }
                }
            }
        }
    }

    template <typename Engine, typename Layout>
    __forceinline__ __device__ void load_gradient(
            Tensor<Engine, Layout>& ds, int batch, int head,
            int col_offset_, int row_offset, int warp_row_stride,
            int seqlen_q, int seqlen_k) const {
        static_assert(Layout::rank == 2,
                      "saved gradient expects a 2D accumulator");
        const int lane = threadIdx.x % 32;
        const int col_offset = col_offset_ + (lane % 4) * 2;
        #pragma unroll
        for (int mi = 0; mi < size<0, 1>(ds); ++mi) {
            const int row_base = row_offset + mi * warp_row_stride;
            #pragma unroll
            for (int i = 0; i < size<0, 0>(ds); ++i) {
                const int row = row_base + i * 8;
                #pragma unroll
                for (int nj = 0; nj < size<1, 1>(ds); ++nj) {
                    const int col_base = col_offset + nj * 8;
                    #pragma unroll
                    for (int j = 0; j < size<1, 0>(ds); ++j) {
                        const int col = col_base + j;
                        ds(make_coord(i, mi), make_coord(j, nj)) =
                            row < seqlen_q && col < seqlen_k
                                ? static_cast<float>(grad_score[
                                      batch * grad_score_batch_stride +
                                      head * grad_score_head_stride +
                                      row * grad_score_row_stride + col])
                                : 0.0f;
                    }
                }
            }
        }
    }
};

}  // namespace FLASH_NAMESPACE
