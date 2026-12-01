// SPDX-License-Identifier: Apache-2.0
// Lifernel direct plane-major Q/K/V/G projection for SM80.

#include <ATen/ATen.h>
#include <ATen/cuda/CUDAContext.h>
#include <torch/library.h>

#include <limits>

#include <cutlass/bfloat16.h>
#include <cutlass/gemm/device/gemm_batched.h>
#include <cutlass/gemm/device/gemm_universal.h>
#include <cutlass/gemm/gemm.h>
#include <cutlass/layout/matrix.h>
#include <cutlass/layout/permute.h>
#include <cutlass/epilogue/thread/linear_combination.h>

namespace {

// CUTLASS's permuted epilogue constructor receives the logical matrix extent
// and the output layout stride, but no arbitrary user payload.  Encode the
// dynamic query count in the otherwise-unused row-major stride.  With beta=0
// and a null C pointer this value is consumed only by this D permutation.
// The low 12 bits retain the physical GEMM width; both values are validated
// before launch and the encoding remains a multiple of the vector alignment.
class DynamicHeadMajorPermute : public cutlass::layout::PermuteBase {
 public:
  static constexpr Index kStrideBase = 4096;

 private:
  Index queries_;
  Index columns_;
  Index rows_;

 public:
  CUTLASS_HOST_DEVICE
  DynamicHeadMajorPermute(cutlass::MatrixCoord extent, Index encoded_stride)
      : queries_(encoded_stride / kStrideBase),
        columns_(extent.column()),
        rows_(extent.row()) {}

  CUTLASS_HOST_DEVICE
  DynamicHeadMajorPermute(
      cutlass::PitchLinearCoord extent, Index encoded_stride)
      : DynamicHeadMajorPermute(
            cutlass::MatrixCoord(extent.strided(), extent.contiguous()),
            encoded_stride) {}

  CUTLASS_HOST_DEVICE
  LongIndex operator()(cutlass::MatrixCoord coord) const {
    constexpr Index dim = 32;
    const Index group_head = coord.column() / dim;
    const Index d = coord.column() % dim;
    const Index q = coord.row() % queries_;
    const Index b = coord.row() / queries_;
    const Index group_heads = columns_ / dim;
    const Index heads = group_heads / 4;
    const Index group = group_head / heads;
    const Index head = group_head % heads;
    const Index batch = rows_ / queries_;
    return ((((LongIndex(group) * batch + b) * heads + head) * queries_ + q)
            * dim + d);
  }

  CUTLASS_HOST_DEVICE
  LongIndex operator()(cutlass::PitchLinearCoord coord) const {
    return operator()(cutlass::MatrixCoord(coord.strided(), coord.contiguous()));
  }
};

// Direct BioIR storage for a single wide Q/K/V/G GEMM.  Logical GEMM rows are
// [B,Q] and columns are [group,H,D]; physical planes are
// [group,B,Q,H,D].  Selecting one group therefore yields the canonical
// contiguous [B,Q,H,D] tensor consumed by BioIR without a transpose/copy.
class DynamicBioIRPermute : public cutlass::layout::PermuteBase {
 private:
  Index columns_;
  Index rows_;

 public:
  CUTLASS_HOST_DEVICE
  DynamicBioIRPermute(cutlass::MatrixCoord extent, Index /*stride*/)
      : columns_(extent.column()), rows_(extent.row()) {}

  CUTLASS_HOST_DEVICE
  DynamicBioIRPermute(cutlass::PitchLinearCoord extent, Index stride)
      : DynamicBioIRPermute(
            cutlass::MatrixCoord(extent.strided(), extent.contiguous()),
            stride) {}

  CUTLASS_HOST_DEVICE
  LongIndex operator()(cutlass::MatrixCoord coord) const {
    constexpr Index dim = 32;
    const Index group_head = coord.column() / dim;
    const Index d = coord.column() % dim;
    const Index group_heads = columns_ / dim;
    const Index heads = group_heads / 4;
    const Index group = group_head / heads;
    const Index head = group_head % heads;
    return (((LongIndex(group) * rows_ + coord.row()) * heads + head) * dim + d);
  }

  CUTLASS_HOST_DEVICE
  LongIndex operator()(cutlass::PitchLinearCoord coord) const {
    return operator()(cutlass::MatrixCoord(coord.strided(), coord.contiguous()));
  }
};

class DynamicBioIRQKVPermute : public cutlass::layout::PermuteBase {
 private:
  Index columns_;
  Index rows_;

 public:
  CUTLASS_HOST_DEVICE
  DynamicBioIRQKVPermute(cutlass::MatrixCoord extent, Index /*stride*/)
      : columns_(extent.column()), rows_(extent.row()) {}

  CUTLASS_HOST_DEVICE
  DynamicBioIRQKVPermute(cutlass::PitchLinearCoord extent, Index stride)
      : DynamicBioIRQKVPermute(
            cutlass::MatrixCoord(extent.strided(), extent.contiguous()),
            stride) {}

  CUTLASS_HOST_DEVICE
  LongIndex operator()(cutlass::MatrixCoord coord) const {
    constexpr Index dim = 32;
    const Index group_head = coord.column() / dim;
    const Index d = coord.column() % dim;
    const Index group_heads = columns_ / dim;
    const Index heads = group_heads / 3;
    const Index group = group_head / heads;
    const Index head = group_head % heads;
    return (((LongIndex(group) * rows_ + coord.row()) * heads + head) * dim + d);
  }

  CUTLASS_HOST_DEVICE
  LongIndex operator()(cutlass::PitchLinearCoord coord) const {
    return operator()(cutlass::MatrixCoord(coord.strided(), coord.contiguous()));
  }
};

using Element = cutlass::bfloat16_t;
using Accumulator = float;
using LayoutA = cutlass::layout::RowMajor;
using LayoutB = cutlass::layout::ColumnMajor;
using LayoutC = cutlass::layout::RowMajor;
using OutputOp = cutlass::epilogue::thread::LinearCombination<
    Element, 8, Accumulator, Accumulator>;

// The output width is fixed at the OpenDDE head dimension (32).  A 32-column
// CTA avoids wasting the majority of a conventional 128-column GEMM tile.
using HeadMajorGemm = cutlass::gemm::device::GemmBatched<
    Element,
    LayoutA,
    Element,
    LayoutB,
    Element,
    LayoutC,
    Accumulator,
    cutlass::arch::OpClassTensorOp,
    cutlass::arch::Sm80,
    cutlass::gemm::GemmShape<128, 32, 32>,
    cutlass::gemm::GemmShape<64, 32, 32>,
    cutlass::gemm::GemmShape<16, 8, 16>,
    OutputOp,
    cutlass::gemm::threadblock::GemmBatchedIdentityThreadblockSwizzle,
    3,
    8,
    8>;

using WidePermutedGemm = cutlass::gemm::device::GemmUniversal<
    Element,
    LayoutA,
    Element,
    LayoutB,
    Element,
    LayoutC,
    Accumulator,
    cutlass::arch::OpClassTensorOp,
    cutlass::arch::Sm80,
    cutlass::gemm::GemmShape<128, 128, 32>,
    cutlass::gemm::GemmShape<64, 64, 32>,
    cutlass::gemm::GemmShape<16, 8, 16>,
    OutputOp,
    cutlass::gemm::threadblock::GemmIdentityThreadblockSwizzle<8>,
    4,
    8,
    8,
    cutlass::arch::OpMultiplyAdd,
    cutlass::ComplexTransform::kNone,
    cutlass::ComplexTransform::kNone,
    false,
    false,
    false,
    DynamicHeadMajorPermute>;

using WideBioIRGemm = cutlass::gemm::device::GemmUniversal<
    Element,
    LayoutA,
    Element,
    LayoutB,
    Element,
    LayoutC,
    Accumulator,
    cutlass::arch::OpClassTensorOp,
    cutlass::arch::Sm80,
    cutlass::gemm::GemmShape<128, 128, 32>,
    cutlass::gemm::GemmShape<64, 64, 32>,
    cutlass::gemm::GemmShape<16, 8, 16>,
    OutputOp,
    cutlass::gemm::threadblock::GemmIdentityThreadblockSwizzle<8>,
    4,
    8,
    8,
    cutlass::arch::OpMultiplyAdd,
    cutlass::ComplexTransform::kNone,
    cutlass::ComplexTransform::kNone,
    false,
    false,
    false,
    DynamicBioIRPermute>;

using WideBioIRQKVGemm = cutlass::gemm::device::GemmUniversal<
    Element,
    LayoutA,
    Element,
    LayoutB,
    Element,
    LayoutC,
    Accumulator,
    cutlass::arch::OpClassTensorOp,
    cutlass::arch::Sm80,
    cutlass::gemm::GemmShape<128, 128, 32>,
    cutlass::gemm::GemmShape<64, 64, 32>,
    cutlass::gemm::GemmShape<16, 8, 16>,
    OutputOp,
    cutlass::gemm::threadblock::GemmIdentityThreadblockSwizzle<8>,
    4,
    8,
    8,
    cutlass::arch::OpMultiplyAdd,
    cutlass::ComplexTransform::kNone,
    cutlass::ComplexTransform::kNone,
    false,
    false,
    false,
    DynamicBioIRQKVPermute>;

at::Tensor project_head_major_bf16(
    const at::Tensor& input,
    const at::Tensor& grouped_weight) {
  TORCH_CHECK(input.is_cuda() && grouped_weight.is_cuda(), "CUDA tensors required");
  TORCH_CHECK(
      input.scalar_type() == at::kBFloat16 &&
          grouped_weight.scalar_type() == at::kBFloat16,
      "BF16 tensors required");
  TORCH_CHECK(input.is_contiguous(), "input must be contiguous [B,Q,C]");
  TORCH_CHECK(
      grouped_weight.is_contiguous(),
      "weight must be contiguous [4,H,D,C]");
  TORCH_CHECK(input.dim() == 3, "input must have rank 3");
  TORCH_CHECK(grouped_weight.dim() == 4, "weight must have rank 4");
  TORCH_CHECK(grouped_weight.size(0) == 4, "expected Q/K/V/G groups");
  TORCH_CHECK(grouped_weight.size(2) == 32, "validated head dimension is 32");
  TORCH_CHECK(
      grouped_weight.size(3) == input.size(2),
      "projection channel mismatch");

  const int64_t batch = input.size(0);
  const int64_t queries = input.size(1);
  const int64_t channels = input.size(2);
  const int64_t heads = grouped_weight.size(1);
  const int64_t dim = grouped_weight.size(2);
  const int64_t problem_batches = 4 * heads;
  const int64_t rows = batch * queries;
  TORCH_CHECK(
      rows <= std::numeric_limits<int>::max() &&
          channels <= std::numeric_limits<int>::max(),
      "problem exceeds CUTLASS int32 geometry");

  auto output = at::empty(
      {4, heads, batch, queries, dim}, input.options());
  const auto* a = reinterpret_cast<const Element*>(input.data_ptr<at::BFloat16>());
  const auto* b = reinterpret_cast<const Element*>(
      grouped_weight.data_ptr<at::BFloat16>());
  auto* d = reinterpret_cast<Element*>(output.data_ptr<at::BFloat16>());

  typename HeadMajorGemm::Arguments arguments(
      {static_cast<int>(rows), static_cast<int>(dim), static_cast<int>(channels)},
      {a, LayoutA(static_cast<int>(channels))},
      0,
      {b, LayoutB(static_cast<int>(channels))},
      dim * channels,
      {d, LayoutC(static_cast<int>(dim))},
      rows * dim,
      {d, LayoutC(static_cast<int>(dim))},
      rows * dim,
      {1.0f, 0.0f},
      static_cast<int>(problem_batches));

  auto status = HeadMajorGemm::can_implement(arguments);
  TORCH_CHECK(
      status == cutlass::Status::kSuccess,
      "CUTLASS cannot implement head-major projection: ",
      cutlassGetStatusString(status));
  HeadMajorGemm operation;
  status = operation(arguments, nullptr, at::cuda::getCurrentCUDAStream());
  TORCH_CHECK(
      status == cutlass::Status::kSuccess,
      "CUTLASS head-major projection failed: ",
      cutlassGetStatusString(status));
  return output;
}

at::Tensor project_wide_permuted_bf16(
    const at::Tensor& input,
    const at::Tensor& grouped_weight) {
  TORCH_CHECK(input.is_cuda() && grouped_weight.is_cuda(), "CUDA tensors required");
  TORCH_CHECK(
      input.scalar_type() == at::kBFloat16 &&
          grouped_weight.scalar_type() == at::kBFloat16,
      "BF16 tensors required");
  TORCH_CHECK(input.is_contiguous(), "input must be contiguous [B,Q,C]");
  TORCH_CHECK(grouped_weight.is_contiguous(), "weight must be contiguous");
  TORCH_CHECK(input.dim() == 3 && grouped_weight.dim() == 4, "rank mismatch");
  TORCH_CHECK(grouped_weight.size(0) == 4, "expected Q/K/V/G groups");
  TORCH_CHECK(grouped_weight.size(2) == 32, "validated head dimension is 32");
  TORCH_CHECK(grouped_weight.size(3) == input.size(2), "channel mismatch");

  const int64_t batch = input.size(0);
  const int64_t queries = input.size(1);
  const int64_t channels = input.size(2);
  const int64_t heads = grouped_weight.size(1);
  const int64_t dim = grouped_weight.size(2);
  const int64_t rows = batch * queries;
  const int64_t columns = 4 * heads * dim;
  TORCH_CHECK(columns < DynamicHeadMajorPermute::kStrideBase, "projection width too large");
  TORCH_CHECK(
      queries <= (std::numeric_limits<int>::max() - columns) /
          DynamicHeadMajorPermute::kStrideBase,
      "query count exceeds encoded layout range");
  const int64_t encoded_stride =
      queries * DynamicHeadMajorPermute::kStrideBase + columns;

  // Q/K/V/G planes are physically independent and each selected Q/K/V tensor
  // is contiguous [B,H,Q,D], matching the accepted exact-core contract.
  auto output = at::empty({4, batch, heads, queries, dim}, input.options());
  const auto* a = reinterpret_cast<const Element*>(input.data_ptr<at::BFloat16>());
  const auto* b = reinterpret_cast<const Element*>(grouped_weight.data_ptr<at::BFloat16>());
  auto* d = reinterpret_cast<Element*>(output.data_ptr<at::BFloat16>());

  typename WidePermutedGemm::Arguments arguments(
      cutlass::gemm::GemmUniversalMode::kGemm,
      {static_cast<int>(rows), static_cast<int>(columns), static_cast<int>(channels)},
      1,
      {1.0f, 0.0f},
      a,
      b,
      nullptr,
      d,
      0,
      0,
      0,
      0,
      channels,
      channels,
      encoded_stride,
      encoded_stride);
  auto status = WidePermutedGemm::can_implement(arguments);
  TORCH_CHECK(
      status == cutlass::Status::kSuccess,
      "CUTLASS cannot implement wide permuted projection: ",
      cutlassGetStatusString(status));
  WidePermutedGemm operation;
  const size_t workspace_size = operation.get_workspace_size(arguments);
  TORCH_CHECK(workspace_size == 0, "unexpected CUTLASS workspace requirement");
  status = operation(arguments, nullptr, at::cuda::getCurrentCUDAStream());
  TORCH_CHECK(
      status == cutlass::Status::kSuccess,
      "CUTLASS wide permuted projection failed: ",
      cutlassGetStatusString(status));
  return output;
}

at::Tensor project_wide_bioir_bf16(
    const at::Tensor& input,
    const at::Tensor& grouped_weight) {
  TORCH_CHECK(input.is_cuda() && grouped_weight.is_cuda(), "CUDA tensors required");
  TORCH_CHECK(
      input.scalar_type() == at::kBFloat16 &&
          grouped_weight.scalar_type() == at::kBFloat16,
      "BF16 tensors required");
  TORCH_CHECK(input.is_contiguous(), "input must be contiguous [B,Q,C]");
  TORCH_CHECK(grouped_weight.is_contiguous(), "weight must be contiguous");
  TORCH_CHECK(input.dim() == 3 && grouped_weight.dim() == 4, "rank mismatch");
  TORCH_CHECK(grouped_weight.size(0) == 4, "expected Q/K/V/G groups");
  TORCH_CHECK(grouped_weight.size(2) == 32, "validated head dimension is 32");
  TORCH_CHECK(grouped_weight.size(3) == input.size(2), "channel mismatch");

  const int64_t batch = input.size(0);
  const int64_t queries = input.size(1);
  const int64_t channels = input.size(2);
  const int64_t heads = grouped_weight.size(1);
  const int64_t dim = grouped_weight.size(2);
  const int64_t rows = batch * queries;
  const int64_t columns = 4 * heads * dim;

  auto output = at::empty({4, batch, queries, heads, dim}, input.options());
  const auto* a = reinterpret_cast<const Element*>(input.data_ptr<at::BFloat16>());
  const auto* b = reinterpret_cast<const Element*>(grouped_weight.data_ptr<at::BFloat16>());
  auto* d = reinterpret_cast<Element*>(output.data_ptr<at::BFloat16>());

  typename WideBioIRGemm::Arguments arguments(
      cutlass::gemm::GemmUniversalMode::kGemm,
      {static_cast<int>(rows), static_cast<int>(columns), static_cast<int>(channels)},
      1,
      {1.0f, 0.0f},
      a,
      b,
      nullptr,
      d,
      0,
      0,
      0,
      0,
      channels,
      channels,
      columns,
      columns);
  auto status = WideBioIRGemm::can_implement(arguments);
  TORCH_CHECK(
      status == cutlass::Status::kSuccess,
      "CUTLASS cannot implement BioIR projection: ",
      cutlassGetStatusString(status));
  WideBioIRGemm operation;
  const size_t workspace_size = operation.get_workspace_size(arguments);
  TORCH_CHECK(workspace_size == 0, "unexpected CUTLASS workspace requirement");
  status = operation(arguments, nullptr, at::cuda::getCurrentCUDAStream());
  TORCH_CHECK(
      status == cutlass::Status::kSuccess,
      "CUTLASS BioIR projection failed: ",
      cutlassGetStatusString(status));
  return output;
}

at::Tensor project_wide_bioir_qkv_bf16(
    const at::Tensor& input,
    const at::Tensor& grouped_weight) {
  TORCH_CHECK(input.is_cuda() && grouped_weight.is_cuda(), "CUDA tensors required");
  TORCH_CHECK(
      input.scalar_type() == at::kBFloat16 &&
          grouped_weight.scalar_type() == at::kBFloat16,
      "BF16 tensors required");
  TORCH_CHECK(input.is_contiguous(), "input must be contiguous [B,Q,C]");
  TORCH_CHECK(grouped_weight.is_contiguous(), "weight must be contiguous");
  TORCH_CHECK(input.dim() == 3 && grouped_weight.dim() == 4, "rank mismatch");
  TORCH_CHECK(grouped_weight.size(0) == 3, "expected Q/K/V groups");
  TORCH_CHECK(grouped_weight.size(2) == 32, "validated head dimension is 32");
  TORCH_CHECK(grouped_weight.size(3) == input.size(2), "channel mismatch");

  const int64_t batch = input.size(0);
  const int64_t queries = input.size(1);
  const int64_t channels = input.size(2);
  const int64_t heads = grouped_weight.size(1);
  const int64_t dim = grouped_weight.size(2);
  const int64_t rows = batch * queries;
  const int64_t columns = 3 * heads * dim;
  auto output = at::empty({3, batch, queries, heads, dim}, input.options());
  const auto* a = reinterpret_cast<const Element*>(input.data_ptr<at::BFloat16>());
  const auto* b = reinterpret_cast<const Element*>(grouped_weight.data_ptr<at::BFloat16>());
  auto* d = reinterpret_cast<Element*>(output.data_ptr<at::BFloat16>());

  typename WideBioIRQKVGemm::Arguments arguments(
      cutlass::gemm::GemmUniversalMode::kGemm,
      {static_cast<int>(rows), static_cast<int>(columns), static_cast<int>(channels)},
      1,
      {1.0f, 0.0f},
      a,
      b,
      nullptr,
      d,
      0,
      0,
      0,
      0,
      channels,
      channels,
      columns,
      columns);
  auto status = WideBioIRQKVGemm::can_implement(arguments);
  TORCH_CHECK(
      status == cutlass::Status::kSuccess,
      "CUTLASS cannot implement BioIR QKV projection: ",
      cutlassGetStatusString(status));
  WideBioIRQKVGemm operation;
  TORCH_CHECK(
      operation.get_workspace_size(arguments) == 0,
      "unexpected CUTLASS workspace requirement");
  status = operation(arguments, nullptr, at::cuda::getCurrentCUDAStream());
  TORCH_CHECK(
      status == cutlass::Status::kSuccess,
      "CUTLASS BioIR QKV projection failed: ",
      cutlassGetStatusString(status));
  return output;
}

}  // namespace

TORCH_LIBRARY(lifernel_head_major_projection, m) {
  m.def("project_bf16(Tensor input, Tensor grouped_weight) -> Tensor");
  m.def("project_wide_bf16(Tensor input, Tensor grouped_weight) -> Tensor");
  m.def("project_wide_bioir_bf16(Tensor input, Tensor grouped_weight) -> Tensor");
  m.def("project_wide_bioir_qkv_bf16(Tensor input, Tensor grouped_weight) -> Tensor");
}

TORCH_LIBRARY_IMPL(lifernel_head_major_projection, CUDA, m) {
  m.impl("project_bf16", &project_head_major_bf16);
  m.impl("project_wide_bf16", &project_wide_permuted_bf16);
  m.impl("project_wide_bioir_bf16", &project_wide_bioir_bf16);
  m.impl("project_wide_bioir_qkv_bf16", &project_wide_bioir_qkv_bf16);
}
