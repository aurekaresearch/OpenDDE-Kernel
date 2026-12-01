// SPDX-License-Identifier: Apache-2.0

#include <ATen/ATen.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <c10/util/BFloat16.h>

#include <cuda.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <tuple>
#include <algorithm>
#include <cstdint>

namespace {

constexpr int kThreads = 256;

struct GradientLayout {
  int dims = 0;
  int64_t sizes[8];
  int64_t strides_a[8];
  int64_t strides_b[8];
  int64_t output_strides_a[8];
  int64_t output_strides_b[8];
};

template <typename scalar_t>
struct alignas(sizeof(scalar_t) * 4) Pack4 {
  scalar_t x;
  scalar_t y;
  scalar_t z;
  scalar_t w;
};

template <typename value_t, typename mask_t, typename output_t, bool paired = true>
__global__ void pair_gate_kernel(
    const mask_t* mask,
    const value_t* gate_a,
    const value_t* projection_a,
    const value_t* gate_b,
    const value_t* projection_b,
    output_t* output_a,
    output_t* output_b,
    int64_t element_count,
    int64_t channels) {
  const int64_t index =
      static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (index >= element_count) {
    return;
  }
  const int64_t mask_index = index / channels;
  const output_t first_a =
      static_cast<output_t>(mask[mask_index] * gate_a[index]);
  output_a[index] = static_cast<output_t>(first_a * projection_a[index]);
  if constexpr (paired) {
    const output_t first_b =
        static_cast<output_t>(mask[mask_index] * gate_b[index]);
    output_b[index] = static_cast<output_t>(first_b * projection_b[index]);
  }
}

template <typename value_t, typename mask_t, typename output_t, bool paired = true>
__global__ void pair_gate_vector_kernel(
    const mask_t* mask,
    const Pack4<value_t>* gate_a,
    const Pack4<value_t>* projection_a,
    const Pack4<value_t>* gate_b,
    const Pack4<value_t>* projection_b,
    Pack4<output_t>* output_a,
    Pack4<output_t>* output_b,
    int64_t vector_count,
    int64_t channel_vectors) {
  const int64_t index =
      static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (index >= vector_count) {
    return;
  }
  const mask_t m = mask[index / channel_vectors];
  const auto ga = gate_a[index];
  const auto pa = projection_a[index];
  Pack4<output_t> oa;
  oa.x = static_cast<output_t>(static_cast<output_t>(m * ga.x) * pa.x);
  oa.y = static_cast<output_t>(static_cast<output_t>(m * ga.y) * pa.y);
  oa.z = static_cast<output_t>(static_cast<output_t>(m * ga.z) * pa.z);
  oa.w = static_cast<output_t>(static_cast<output_t>(m * ga.w) * pa.w);
  output_a[index] = oa;
  if constexpr (paired) {
    const auto gb = gate_b[index];
    const auto pb = projection_b[index];
    Pack4<output_t> ob;
    ob.x = static_cast<output_t>(static_cast<output_t>(m * gb.x) * pb.x);
    ob.y = static_cast<output_t>(static_cast<output_t>(m * gb.y) * pb.y);
    ob.z = static_cast<output_t>(static_cast<output_t>(m * gb.z) * pb.z);
    ob.w = static_cast<output_t>(static_cast<output_t>(m * gb.w) * pb.w);
    output_b[index] = ob;
  }
}

template <typename value_t, typename mask_t, typename output_t, bool paired = true>
void launch_pair_gate(
    const at::Tensor& mask,
    const at::Tensor& gate_a,
    const at::Tensor& projection_a,
    const at::Tensor& gate_b,
    const at::Tensor& projection_b,
    at::Tensor& output_a,
    at::Tensor& output_b,
    cudaStream_t stream) {
  const int64_t count = gate_a.numel();
  const int64_t channels = gate_a.size(-1);
  const auto aligned = [](const void* pointer, size_t alignment) {
    return reinterpret_cast<uintptr_t>(pointer) % alignment == 0;
  };
  const bool vectorized = channels % 4 == 0 &&
      aligned(gate_a.data_ptr(), alignof(Pack4<value_t>)) &&
      aligned(projection_a.data_ptr(), alignof(Pack4<value_t>)) &&
      aligned(gate_b.data_ptr(), alignof(Pack4<value_t>)) &&
      aligned(projection_b.data_ptr(), alignof(Pack4<value_t>));
  if (vectorized) {
    const int blocks = static_cast<int>((count / 4 + kThreads - 1) / kThreads);
    pair_gate_vector_kernel<value_t, mask_t, output_t, paired>
        <<<blocks, kThreads, 0, stream>>>(
            mask.data_ptr<mask_t>(),
            reinterpret_cast<const Pack4<value_t>*>(gate_a.data_ptr<value_t>()),
            reinterpret_cast<const Pack4<value_t>*>(projection_a.data_ptr<value_t>()),
            reinterpret_cast<const Pack4<value_t>*>(gate_b.data_ptr<value_t>()),
            reinterpret_cast<const Pack4<value_t>*>(projection_b.data_ptr<value_t>()),
            reinterpret_cast<Pack4<output_t>*>(output_a.data_ptr<output_t>()),
            reinterpret_cast<Pack4<output_t>*>(output_b.data_ptr<output_t>()),
            count / 4,
            channels / 4);
  } else {
    const int blocks = static_cast<int>((count + kThreads - 1) / kThreads);
    pair_gate_kernel<value_t, mask_t, output_t, paired>
        <<<blocks, kThreads, 0, stream>>>(
            mask.data_ptr<mask_t>(),
            gate_a.data_ptr<value_t>(),
            projection_a.data_ptr<value_t>(),
            gate_b.data_ptr<value_t>(),
            projection_b.data_ptr<value_t>(),
            output_a.data_ptr<output_t>(),
            output_b.data_ptr<output_t>(),
            count,
            channels);
  }
}

// No reduction and no mask gradient. Each intermediate is rounded at exactly
// the same multiplication boundary as the unfused PyTorch autograd graph.
template <typename value_t, typename mask_t, typename output_t>
__global__ void pair_gate_backward_kernel(
    const mask_t* mask, const value_t* ga, const value_t* pa,
    const value_t* gb, const value_t* pb,
    const output_t* da, const output_t* db,
    value_t* dga, value_t* dpa, value_t* dgb, value_t* dpb,
    int64_t count, int64_t channels, GradientLayout layout) {
  const int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= count) return;
  int64_t ia = i, ib = i;
  int64_t oa = i, ob = i;
  if (layout.dims) {
    ia = 0;
    ib = 0;
    oa = 0;
    ob = 0;
    int64_t remaining = i;
    for (int dim = layout.dims - 1; dim >= 0; --dim) {
      const auto coordinate = remaining % layout.sizes[dim];
      remaining /= layout.sizes[dim];
      ia += coordinate * layout.strides_a[dim];
      ib += coordinate * layout.strides_b[dim];
      oa += coordinate * layout.output_strides_a[dim];
      ob += coordinate * layout.output_strides_b[dim];
    }
  }
  const auto m = mask[i / channels];
  const output_t dfirst_a = static_cast<output_t>(da[ia] * pa[i]);
  const output_t first_a = static_cast<output_t>(m * ga[i]);
  const output_t dfirst_b = static_cast<output_t>(db[ib] * pb[i]);
  const output_t first_b = static_cast<output_t>(m * gb[i]);
  dga[oa] = static_cast<value_t>(static_cast<output_t>(dfirst_a * m));
  dpa[oa] = static_cast<value_t>(static_cast<output_t>(da[ia] * first_a));
  dgb[ob] = static_cast<value_t>(static_cast<output_t>(dfirst_b * m));
  dpb[ob] = static_cast<value_t>(static_cast<output_t>(db[ib] * first_b));
}

template <typename value_t, typename mask_t, typename output_t>
void launch_pair_gate_backward(
    const at::Tensor& mask, const at::Tensor& ga, const at::Tensor& pa,
    const at::Tensor& gb, const at::Tensor& pb,
    const at::Tensor& da, const at::Tensor& db,
    at::Tensor& dga, at::Tensor& dpa, at::Tensor& dgb, at::Tensor& dpb,
    cudaStream_t stream) {
  const auto count = ga.numel();
  const int blocks = static_cast<int>((count + kThreads - 1) / kThreads);
  GradientLayout layout{};
  if (!da.is_contiguous() || !db.is_contiguous()) {
    layout.dims = ga.dim();
    for (int dim = 0; dim < layout.dims; ++dim) {
      layout.sizes[dim] = ga.size(dim);
      layout.strides_a[dim] = da.stride(dim);
      layout.strides_b[dim] = db.stride(dim);
      layout.output_strides_a[dim] = dga.stride(dim);
      layout.output_strides_b[dim] = dgb.stride(dim);
    }
  }
  pair_gate_backward_kernel<value_t, mask_t, output_t>
      <<<blocks, kThreads, 0, stream>>>(
          mask.data_ptr<mask_t>(), ga.data_ptr<value_t>(), pa.data_ptr<value_t>(),
          gb.data_ptr<value_t>(), pb.data_ptr<value_t>(),
          da.data_ptr<output_t>(), db.data_ptr<output_t>(),
          dga.data_ptr<value_t>(), dpa.data_ptr<value_t>(),
          dgb.data_ptr<value_t>(), dpb.data_ptr<value_t>(), count, ga.size(-1), layout);
}

// Bridge channel-last projections to channel-major GEMM gradients in tiles.
// Both global-memory phases are coalesced; only shared memory transposes.
template <typename value_t, typename mask_t, typename output_t>
__global__ void pair_gate_backward_transpose_kernel(
    const mask_t* mask, const value_t* gate, const value_t* projection,
    const output_t* grad, value_t* grad_gate, value_t* grad_projection,
    int64_t rows, int64_t columns, int64_t channels, bool swapped) {
  __shared__ output_t upstream[32][33];
  __shared__ value_t dg[32][33];
  __shared__ value_t dp[32][33];
  const int64_t fast_size = swapped ? rows : columns;
  const int64_t slow = blockIdx.z;
  const int64_t fast_base = static_cast<int64_t>(blockIdx.y) * 32;
  const int64_t channel_base = static_cast<int64_t>(blockIdx.x) * 32;
  // Read the channel-major upstream; x traverses its contiguous spatial axis.
  for (int k = 0; k < 32; k += 8) {
    const int c = threadIdx.y + k;
    const int f = threadIdx.x;
    if (channel_base + c < channels && fast_base + f < fast_size) {
      const int64_t offset = (channel_base + c) * rows * columns +
          slow * fast_size + fast_base + f;
      upstream[c][f] = grad[offset];
    }
  }
  __syncthreads();
  // Read channel-last gate/projection; x now traverses contiguous channels.
  for (int k = 0; k < 32; k += 8) {
    const int c = threadIdx.x;
    const int f = threadIdx.y + k;
    if (channel_base + c < channels && fast_base + f < fast_size) {
      const int64_t row = swapped ? fast_base + f : slow;
      const int64_t column = swapped ? slow : fast_base + f;
      const int64_t position = row * columns + column;
      const int64_t offset = position * channels + channel_base + c;
      const auto m = mask[position];
      const output_t g = upstream[c][f];
      const output_t dfirst = static_cast<output_t>(g * projection[offset]);
      const output_t first = static_cast<output_t>(m * gate[offset]);
      dg[c][f] = static_cast<value_t>(static_cast<output_t>(dfirst * m));
      dp[c][f] = static_cast<value_t>(static_cast<output_t>(g * first));
    }
  }
  __syncthreads();
  // Preserve the upstream permutation for downstream weight-gradient GEMMs.
  for (int k = 0; k < 32; k += 8) {
    const int c = threadIdx.y + k;
    const int f = threadIdx.x;
    if (channel_base + c < channels && fast_base + f < fast_size) {
      const int64_t offset = (channel_base + c) * rows * columns +
          slow * fast_size + fast_base + f;
      grad_gate[offset] = dg[c][f];
      grad_projection[offset] = dp[c][f];
    }
  }
}

bool channel_major_gradient(const at::Tensor& grad) {
  if (grad.dim() != 3 || grad.size(0) > 65535 || grad.size(1) > 65535) return false;
  return grad.stride(2) == grad.size(0) * grad.size(1) &&
      ((grad.stride(0) == grad.size(1) && grad.stride(1) == 1) ||
       (grad.stride(0) == 1 && grad.stride(1) == grad.size(0)));
}

// Consume a contraction-major upstream tile and write gate/value derivatives
// directly beside each other in the row-major matrix expected by the
// projection-gradient GEMMs. This removes four N^2*H layout copies and the
// following torch.cat launches.
template <typename value_t, typename mask_t, typename output_t>
__global__ void pair_gate_backward_packed_kernel(
    const mask_t* mask, const value_t* gate, const value_t* projection,
    const output_t* grad, value_t* packed,
    int64_t rows, int64_t columns, int64_t channels,
    int64_t packed_channels, int64_t branch_offset, bool swapped) {
  __shared__ output_t upstream[32][33];
  const int64_t fast_size = swapped ? rows : columns;
  const int64_t slow = blockIdx.z;
  const int64_t fast_base = static_cast<int64_t>(blockIdx.y) * 32;
  const int64_t channel_base = static_cast<int64_t>(blockIdx.x) * 32;
  for (int k = 0; k < 32; k += 8) {
    const int c = threadIdx.y + k;
    const int f = threadIdx.x;
    if (channel_base + c < channels && fast_base + f < fast_size) {
      const int64_t offset = (channel_base + c) * rows * columns +
          slow * fast_size + fast_base + f;
      upstream[c][f] = grad[offset];
    }
  }
  __syncthreads();
  for (int k = 0; k < 32; k += 8) {
    const int c = threadIdx.x;
    const int f = threadIdx.y + k;
    if (channel_base + c < channels && fast_base + f < fast_size) {
      const int64_t row = swapped ? fast_base + f : slow;
      const int64_t column = swapped ? slow : fast_base + f;
      const int64_t position = row * columns + column;
      const int64_t input_offset = position * channels + channel_base + c;
      const int64_t output_offset =
          position * packed_channels + branch_offset + channel_base + c;
      const auto m = mask[position];
      const output_t g = upstream[c][f];
      const output_t dfirst = static_cast<output_t>(g * projection[input_offset]);
      const output_t dgate = static_cast<output_t>(dfirst * m);
      const output_t gate_value = static_cast<output_t>(gate[input_offset]);
      packed[output_offset] = static_cast<value_t>(
          static_cast<output_t>(dgate * gate_value *
                                (static_cast<output_t>(1) - gate_value)));
      const output_t first = static_cast<output_t>(m * gate_value);
      packed[output_offset + channels] =
          static_cast<value_t>(static_cast<output_t>(g * first));
    }
  }
}

template <typename value_t, typename mask_t, typename output_t>
void launch_pair_gate_backward_packed(
    const at::Tensor& mask, const at::Tensor& gate,
    const at::Tensor& projection, const at::Tensor& grad,
    at::Tensor& packed, int64_t branch_offset, cudaStream_t stream) {
  const bool swapped = grad.stride(0) == 1;
  const int64_t fast = swapped ? gate.size(0) : gate.size(1);
  const int64_t slow = swapped ? gate.size(1) : gate.size(0);
  const dim3 blocks((gate.size(2) + 31) / 32, (fast + 31) / 32, slow);
  const dim3 threads(32, 8);
  pair_gate_backward_packed_kernel<value_t, mask_t, output_t>
      <<<blocks, threads, 0, stream>>>(
          mask.data_ptr<mask_t>(), gate.data_ptr<value_t>(),
          projection.data_ptr<value_t>(), grad.data_ptr<output_t>(),
          packed.data_ptr<value_t>(), gate.size(0), gate.size(1),
          gate.size(2), packed.size(-1), branch_offset, swapped);
}

template <typename value_t, typename mask_t, typename output_t>
void dispatch_pair_gate_backward(
    const at::Tensor& mask, const at::Tensor& ga, const at::Tensor& pa,
    const at::Tensor& gb, const at::Tensor& pb,
    const at::Tensor& da, const at::Tensor& db,
    at::Tensor& dga, at::Tensor& dpa, at::Tensor& dgb, at::Tensor& dpb,
    cudaStream_t stream) {
  if (channel_major_gradient(da) && channel_major_gradient(db)) {
    const auto launch = [&](const at::Tensor& g, const at::Tensor& p,
                            const at::Tensor& d, at::Tensor& dg, at::Tensor& dp) {
      const bool swapped = d.stride(0) == 1;
      const int64_t fast = swapped ? g.size(0) : g.size(1);
      const int64_t slow = swapped ? g.size(1) : g.size(0);
      const dim3 blocks((g.size(2) + 31) / 32, (fast + 31) / 32, slow);
      const dim3 threads(32, 8);
      pair_gate_backward_transpose_kernel<value_t, mask_t, output_t>
          <<<blocks, threads, 0, stream>>>(
              mask.data_ptr<mask_t>(), g.data_ptr<value_t>(), p.data_ptr<value_t>(),
              d.data_ptr<output_t>(), dg.data_ptr<value_t>(), dp.data_ptr<value_t>(),
              g.size(0), g.size(1), g.size(2), swapped);
    };
    launch(ga, pa, da, dga, dpa);
    launch(gb, pb, db, dgb, dpb);
  } else {
    launch_pair_gate_backward<value_t, mask_t, output_t>(
        mask, ga, pa, gb, pb, da, db, dga, dpa, dgb, dpb, stream);
  }
}

void validate_inputs(
    const at::Tensor& mask,
    const at::Tensor& gate_a,
    const at::Tensor& projection_a,
    const at::Tensor& gate_b,
    const at::Tensor& projection_b) {
  TORCH_CHECK(mask.is_cuda(), "mask must be a CUDA tensor");
  TORCH_CHECK(
      gate_a.is_cuda() && projection_a.is_cuda() && gate_b.is_cuda() &&
          projection_b.is_cuda(),
      "all pair-gate inputs must be CUDA tensors");
  TORCH_CHECK(
      mask.is_contiguous() && gate_a.is_contiguous() &&
          projection_a.is_contiguous() && gate_b.is_contiguous() &&
          projection_b.is_contiguous(),
      "pair-gate inputs must be contiguous");
  TORCH_CHECK(
      gate_a.sizes() == projection_a.sizes() &&
          gate_a.sizes() == gate_b.sizes() &&
          gate_a.sizes() == projection_b.sizes(),
      "gate and projection tensors must have equal shapes");
  TORCH_CHECK(gate_a.dim() >= 1, "gate tensors need a channel dimension");
  TORCH_CHECK(
      mask.dim() == gate_a.dim() && mask.size(-1) == 1,
      "mask must match the value rank with a singleton channel dimension");
  for (int64_t dimension = 0; dimension < gate_a.dim() - 1; ++dimension) {
    TORCH_CHECK(
        mask.size(dimension) == gate_a.size(dimension),
        "mask must match every non-channel value dimension");
  }
  TORCH_CHECK(
      mask.numel() * gate_a.size(-1) == gate_a.numel(),
      "mask must contain one value per non-channel position");
  TORCH_CHECK(
      gate_a.scalar_type() == projection_a.scalar_type() &&
          gate_a.scalar_type() == gate_b.scalar_type() &&
          gate_a.scalar_type() == projection_b.scalar_type(),
      "gate and projection dtypes must match");
  TORCH_CHECK(
      gate_a.scalar_type() == at::kFloat ||
          gate_a.scalar_type() == at::kBFloat16,
      "pair-gate currently supports FP32 and BF16 values");
  TORCH_CHECK(
      mask.scalar_type() == at::kFloat ||
          mask.scalar_type() == at::kBFloat16,
      "pair-gate currently supports FP32 and BF16 masks");
  TORCH_CHECK(
      mask.device() == gate_a.device() && gate_a.device() == gate_b.device() &&
          gate_a.device() == projection_a.device() &&
          gate_a.device() == projection_b.device(),
      "all pair-gate inputs must use one CUDA device");
}

// Each branch writes the exact channel-major physical layout consumed by
// contraction. Input loads and output stores are both coalesced; the shared
// tile replaces a separate gate-output transpose/copy. Arithmetic boundaries
// are identical to pair_gate_kernel (including mixed mask/value promotion).
template <typename value_t, typename mask_t, typename output_t, bool paired = true>
__global__ void pair_gate_packed_kernel(
    const mask_t* mask, const value_t* ga, const value_t* pa,
    const value_t* gb, const value_t* pb, output_t* oa, output_t* ob,
    int64_t ni, int64_t nj, int64_t channels, bool incoming,
    int64_t tiles_per_branch) {
  __shared__ output_t tile[32][33];
  const int64_t channel_tiles = (channels + 31) / 32;
  const int64_t batch_branch = blockIdx.x / (tiles_per_branch * channel_tiles);
  const bool branch_b = paired && batch_branch % 2;
  const int64_t batch = batch_branch / (paired ? 2 : 1);
  const bool swapped = branch_b ? !incoming : incoming;
  const int64_t flat_tile = (blockIdx.x / channel_tiles) % tiles_per_branch;
  const int64_t tiles_i = (ni + 31) / 32;
  const int64_t row_start = swapped ? (flat_tile % tiles_i) * 32 : flat_tile * 32;
  const int64_t column_j = swapped ? flat_tile / tiles_i : 0;
  const int64_t rows = swapped ? ni : ni * nj;
  const bool valid_tile = swapped ? column_j < nj : row_start < rows;
  const int64_t c_start = (blockIdx.x % channel_tiles) * 32;
  const auto* gate = branch_b ? gb : ga;
  const auto* projection = branch_b ? pb : pa;
  auto* output = branch_b ? ob : oa;
  const int64_t spatial = ni * nj;
  for (int k = 0; k < 32; k += 8) {
    const int64_t row = row_start + threadIdx.y + k;
    const int64_t c = c_start + threadIdx.x;
    if (valid_tile && row < rows && c < channels) {
      const int64_t position = swapped ? row * nj + column_j : row;
      const int64_t m = batch * spatial + position;
      const int64_t index = m * channels + c;
      const output_t first = static_cast<output_t>(mask[m] * gate[index]);
      tile[threadIdx.y + k][threadIdx.x] =
          static_cast<output_t>(first * projection[index]);
    }
  }
  __syncthreads();
  for (int k = 0; k < 32; k += 8) {
    const int64_t row = row_start + threadIdx.x;
    const int64_t c = c_start + threadIdx.y + k;
    if (valid_tile && row < rows && c < channels) {
      const int64_t packed_position = swapped ? column_j * ni + row : row;
      output[(batch * channels + c) * spatial + packed_position] =
          tile[threadIdx.x][threadIdx.y + k];
    }
  }
}

template <typename value_t, typename mask_t, typename output_t, bool paired = true>
void launch_pair_gate_packed(
    const at::Tensor& mask, const at::Tensor& ga, const at::Tensor& pa,
    const at::Tensor& gb, const at::Tensor& pb, at::Tensor& oa,
    at::Tensor& ob, bool incoming, cudaStream_t stream) {
  const auto ni = ga.size(-3), nj = ga.size(-2), channels = ga.size(-1);
  const auto batches = ga.numel() / (ni * nj * channels);
  const auto flat_tiles = (ni * nj + 31) / 32;
  const auto swapped_tiles = ((ni + 31) / 32) * nj;
  const auto tiles = std::max(flat_tiles, swapped_tiles);
  const auto blocks = ((channels + 31) / 32) * tiles * batches * (paired ? 2 : 1);
  TORCH_CHECK(blocks <= 2147483647, "packed gate launch grid exceeds CUDA limit");
  pair_gate_packed_kernel<value_t, mask_t, output_t, paired>
      <<<blocks, dim3(32, 8), 0, stream>>>(
          mask.data_ptr<mask_t>(), ga.data_ptr<value_t>(), pa.data_ptr<value_t>(),
          gb.data_ptr<value_t>(), pb.data_ptr<value_t>(), oa.data_ptr<output_t>(),
          ob.data_ptr<output_t>(), ni, nj, channels, incoming, tiles);
}

constexpr int kSwiGLUForwardItemsPerThread = 4;
constexpr int kSwiGLUBackwardItemsPerThread = 1;

__device__ __forceinline__ float swiglu_sigmoid(float value) {
  return 1.0f / (1.0f + expf(-value));
}

template <int ItemsPerThread>
__global__ void pair_transition_swiglu_forward_kernel(
    const __nv_bfloat16* activation,
    const __nv_bfloat16* gate,
    __nv_bfloat16* output,
    int64_t elements) {
  const int64_t thread_index =
      static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const int64_t stride =
      static_cast<int64_t>(blockDim.x) * gridDim.x * ItemsPerThread;
  for (int64_t base = thread_index * ItemsPerThread;
       base < elements;
       base += stride) {
#pragma unroll
    for (int item = 0; item < ItemsPerThread; ++item) {
      const int64_t index = base + item;
      if (index >= elements) break;
      const float x = __bfloat162float(activation[index]);
      // Match OpenDDE/Torch's materialized BF16 SiLU followed by a second
      // BF16 multiplication.  The four independent items expose SFU ILP but
      // do not change any per-element arithmetic or rounding boundary.
      const __nv_bfloat16 silu =
          __float2bfloat16_rn(x * swiglu_sigmoid(x));
      output[index] = __float2bfloat16_rn(
          __bfloat162float(silu) * __bfloat162float(gate[index]));
    }
  }
}

template <int ItemsPerThread>
__global__ void pair_transition_swiglu_backward_kernel(
    const __nv_bfloat16* grad,
    const __nv_bfloat16* activation,
    const __nv_bfloat16* gate,
    __nv_bfloat16* grad_activation,
    __nv_bfloat16* grad_gate,
    int64_t elements) {
  const int64_t thread_index =
      static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const int64_t stride =
      static_cast<int64_t>(blockDim.x) * gridDim.x * ItemsPerThread;
  for (int64_t base = thread_index * ItemsPerThread;
       base < elements;
       base += stride) {
#pragma unroll
    for (int item = 0; item < ItemsPerThread; ++item) {
      const int64_t index = base + item;
      if (index >= elements) break;
      const float upstream = __bfloat162float(grad[index]);
      const float x = __bfloat162float(activation[index]);
      const float gate_value = __bfloat162float(gate[index]);
      const float sigma = swiglu_sigmoid(x);
      const __nv_bfloat16 silu = __float2bfloat16_rn(x * sigma);
      const __nv_bfloat16 grad_silu =
          __float2bfloat16_rn(upstream * gate_value);
      grad_gate[index] =
          __float2bfloat16_rn(upstream * __bfloat162float(silu));
      const float derivative = sigma * (1.0f + x * (1.0f - sigma));
      grad_activation[index] = __float2bfloat16_rn(
          __bfloat162float(grad_silu) * derivative);
    }
  }
}

template <int ItemsPerThread>
__global__ void pair_transition_packed_swiglu_forward_kernel(
    const __nv_bfloat16* packed,
    __nv_bfloat16* output,
    int64_t elements,
    int64_t hidden) {
  const int64_t thread_index =
      static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const int64_t stride =
      static_cast<int64_t>(blockDim.x) * gridDim.x * ItemsPerThread;
  for (int64_t base = thread_index * ItemsPerThread;
       base < elements;
       base += stride) {
#pragma unroll
    for (int item = 0; item < ItemsPerThread; ++item) {
      const int64_t index = base + item;
      if (index >= elements) break;
      const int64_t row = index / hidden;
      const int64_t column = index - row * hidden;
      const int64_t packed_base = row * (2 * hidden) + column;
      const float gate = __bfloat162float(packed[packed_base]);
      const float x = __bfloat162float(packed[packed_base + hidden]);
      const __nv_bfloat16 silu =
          __float2bfloat16_rn(x * swiglu_sigmoid(x));
      output[index] = __float2bfloat16_rn(
          __bfloat162float(silu) * gate);
    }
  }
}

template <int ItemsPerThread>
__global__ void pair_transition_packed_swiglu_backward_kernel(
    const __nv_bfloat16* grad,
    const __nv_bfloat16* packed,
    __nv_bfloat16* grad_packed,
    int64_t elements,
    int64_t hidden) {
  const int64_t thread_index =
      static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const int64_t stride =
      static_cast<int64_t>(blockDim.x) * gridDim.x * ItemsPerThread;
  for (int64_t base = thread_index * ItemsPerThread;
       base < elements;
       base += stride) {
#pragma unroll
    for (int item = 0; item < ItemsPerThread; ++item) {
      const int64_t index = base + item;
      if (index >= elements) break;
      const int64_t row = index / hidden;
      const int64_t column = index - row * hidden;
      const int64_t packed_base = row * (2 * hidden) + column;
      const float upstream = __bfloat162float(grad[index]);
      const float gate = __bfloat162float(packed[packed_base]);
      const float x = __bfloat162float(packed[packed_base + hidden]);
      const float sigma = swiglu_sigmoid(x);
      const __nv_bfloat16 silu = __float2bfloat16_rn(x * sigma);
      const __nv_bfloat16 grad_silu =
          __float2bfloat16_rn(upstream * gate);
      grad_packed[packed_base] =
          __float2bfloat16_rn(upstream * __bfloat162float(silu));
      const float derivative = sigma * (1.0f + x * (1.0f - sigma));
      grad_packed[packed_base + hidden] = __float2bfloat16_rn(
          __bfloat162float(grad_silu) * derivative);
    }
  }
}

int swiglu_blocks(int64_t elements, int items_per_thread, int device_index) {
  const auto* properties = at::cuda::getDeviceProperties(device_index);
  const int64_t items_per_block =
      static_cast<int64_t>(kThreads) * items_per_thread;
  const int64_t required =
      (elements + items_per_block - 1) / items_per_block;
  return static_cast<int>(std::min<int64_t>(
      required, properties->multiProcessorCount * 8));
}

}  // namespace

at::Tensor lifernel_pair_transition_swiglu_cuda(
    const at::Tensor& activation, const at::Tensor& gate) {
  TORCH_CHECK(
      activation.is_cuda() && gate.is_cuda(),
      "PairTransition SwiGLU inputs must be CUDA tensors");
  TORCH_CHECK(
      activation.scalar_type() == at::kBFloat16 &&
          gate.scalar_type() == at::kBFloat16,
      "PairTransition SwiGLU currently supports BF16");
  TORCH_CHECK(
      activation.sizes() == gate.sizes(), "SwiGLU input shapes must match");
  TORCH_CHECK(
      activation.is_contiguous() && gate.is_contiguous(),
      "PairTransition SwiGLU inputs must be contiguous");
  const c10::cuda::CUDAGuard guard(activation.device());
  auto output = at::empty_like(activation);
  const auto elements = activation.numel();
  if (!elements) return output;
  const auto stream = at::cuda::getCurrentCUDAStream();
  const int blocks = swiglu_blocks(
      elements, kSwiGLUForwardItemsPerThread, activation.get_device());
  pair_transition_swiglu_forward_kernel<kSwiGLUForwardItemsPerThread>
      <<<blocks, kThreads, 0, stream>>>(
          reinterpret_cast<const __nv_bfloat16*>(activation.data_ptr()),
          reinterpret_cast<const __nv_bfloat16*>(gate.data_ptr()),
          reinterpret_cast<__nv_bfloat16*>(output.data_ptr()), elements);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return output;
}

std::tuple<at::Tensor, at::Tensor>
lifernel_pair_transition_swiglu_backward_cuda(
    const at::Tensor& grad,
    const at::Tensor& activation,
    const at::Tensor& gate) {
  TORCH_CHECK(
      activation.is_cuda() && gate.is_cuda() && grad.is_cuda(),
      "PairTransition SwiGLU inputs must be CUDA tensors");
  TORCH_CHECK(
      activation.scalar_type() == at::kBFloat16 &&
          gate.scalar_type() == at::kBFloat16 &&
          grad.scalar_type() == at::kBFloat16,
      "PairTransition SwiGLU backward currently supports BF16");
  TORCH_CHECK(
      activation.sizes() == gate.sizes() && activation.sizes() == grad.sizes(),
      "SwiGLU input and gradient shapes must match");
  TORCH_CHECK(
      activation.is_contiguous() && gate.is_contiguous(),
      "PairTransition SwiGLU saved inputs must be contiguous");
  const c10::cuda::CUDAGuard guard(activation.device());
  const auto grad_contiguous = grad.contiguous();
  auto grad_activation = at::empty_like(activation);
  auto grad_gate = at::empty_like(gate);
  const auto elements = activation.numel();
  if (!elements) return std::make_tuple(grad_activation, grad_gate);
  const auto stream = at::cuda::getCurrentCUDAStream();
  const int blocks = swiglu_blocks(
      elements, kSwiGLUBackwardItemsPerThread, activation.get_device());
  pair_transition_swiglu_backward_kernel<kSwiGLUBackwardItemsPerThread>
      <<<blocks, kThreads, 0, stream>>>(
          reinterpret_cast<const __nv_bfloat16*>(grad_contiguous.data_ptr()),
          reinterpret_cast<const __nv_bfloat16*>(activation.data_ptr()),
          reinterpret_cast<const __nv_bfloat16*>(gate.data_ptr()),
          reinterpret_cast<__nv_bfloat16*>(grad_activation.data_ptr()),
          reinterpret_cast<__nv_bfloat16*>(grad_gate.data_ptr()), elements);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return std::make_tuple(grad_activation, grad_gate);
}

at::Tensor lifernel_pair_transition_packed_swiglu_cuda(
    const at::Tensor& packed) {
  TORCH_CHECK(packed.is_cuda(), "packed PairTransition SwiGLU must be CUDA");
  TORCH_CHECK(
      packed.scalar_type() == at::kBFloat16,
      "packed PairTransition SwiGLU currently supports BF16");
  TORCH_CHECK(
      packed.is_contiguous(),
      "packed PairTransition SwiGLU input must be contiguous");
  TORCH_CHECK(
      packed.dim() >= 1 && packed.size(-1) % 2 == 0,
      "packed PairTransition SwiGLU expects [gate|activation]");
  const c10::cuda::CUDAGuard guard(packed.device());
  const int64_t hidden = packed.size(-1) / 2;
  auto output_sizes = packed.sizes().vec();
  output_sizes.back() = hidden;
  auto output = at::empty(output_sizes, packed.options());
  const int64_t elements = output.numel();
  if (!elements) return output;
  const auto stream = at::cuda::getCurrentCUDAStream();
  const int blocks = swiglu_blocks(
      elements, kSwiGLUForwardItemsPerThread, packed.get_device());
  pair_transition_packed_swiglu_forward_kernel<kSwiGLUForwardItemsPerThread>
      <<<blocks, kThreads, 0, stream>>>(
          reinterpret_cast<const __nv_bfloat16*>(packed.data_ptr()),
          reinterpret_cast<__nv_bfloat16*>(output.data_ptr()),
          elements,
          hidden);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return output;
}

at::Tensor lifernel_pair_transition_packed_swiglu_backward_cuda(
    const at::Tensor& grad, const at::Tensor& packed) {
  TORCH_CHECK(
      grad.is_cuda() && packed.is_cuda(),
      "packed PairTransition SwiGLU backward inputs must be CUDA");
  TORCH_CHECK(
      grad.scalar_type() == at::kBFloat16 &&
          packed.scalar_type() == at::kBFloat16,
      "packed PairTransition SwiGLU backward currently supports BF16");
  TORCH_CHECK(
      packed.is_contiguous(),
      "packed PairTransition SwiGLU saved input must be contiguous");
  TORCH_CHECK(
      packed.dim() >= 1 && packed.size(-1) == 2 * grad.size(-1),
      "packed PairTransition SwiGLU backward shape mismatch");
  TORCH_CHECK(
      packed.numel() == 2 * grad.numel(),
      "packed PairTransition SwiGLU backward leading shape mismatch");
  const c10::cuda::CUDAGuard guard(packed.device());
  const auto grad_contiguous = grad.contiguous();
  auto grad_packed = at::empty_like(packed);
  const int64_t hidden = grad.size(-1);
  const int64_t elements = grad.numel();
  if (!elements) return grad_packed;
  const auto stream = at::cuda::getCurrentCUDAStream();
  const int blocks = swiglu_blocks(
      elements, kSwiGLUBackwardItemsPerThread, packed.get_device());
  pair_transition_packed_swiglu_backward_kernel<kSwiGLUBackwardItemsPerThread>
      <<<blocks, kThreads, 0, stream>>>(
          reinterpret_cast<const __nv_bfloat16*>(grad_contiguous.data_ptr()),
          reinterpret_cast<const __nv_bfloat16*>(packed.data_ptr()),
          reinterpret_cast<__nv_bfloat16*>(grad_packed.data_ptr()),
          elements,
          hidden);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return grad_packed;
}

std::tuple<at::Tensor, at::Tensor> lifernel_pair_gate_packed_cuda(
    const at::Tensor& mask, const at::Tensor& ga, const at::Tensor& pa,
    const at::Tensor& gb, const at::Tensor& pb, bool incoming) {
  validate_inputs(mask, ga, pa, gb, pb);
  TORCH_CHECK(ga.dim() >= 3, "packed gate requires [..., I, J, C]");
  const c10::cuda::CUDAGuard guard(ga.device());
  const auto dtype = (mask.scalar_type() == at::kFloat || ga.scalar_type() == at::kFloat)
      ? at::kFloat : at::kBFloat16;
  auto make_output = [&](bool swapped) {
    auto strides = ga.strides().vec();
    const int d = ga.dim();
    strides[d - 1] = ga.size(-3) * ga.size(-2);
    strides[d - 2] = swapped ? ga.size(-3) : 1;
    strides[d - 3] = swapped ? 1 : ga.size(-2);
    return at::empty_strided(ga.sizes(), strides, ga.options().dtype(dtype));
  };
  auto oa = make_output(incoming), ob = make_output(!incoming);
  if (!ga.numel()) return std::make_tuple(oa, ob);
  const auto stream = at::cuda::getCurrentCUDAStream();
  if (ga.scalar_type() == at::kFloat && mask.scalar_type() == at::kFloat) {
    launch_pair_gate_packed<float, float, float>(mask, ga, pa, gb, pb, oa, ob, incoming, stream);
  } else if (ga.scalar_type() == at::kFloat) {
    launch_pair_gate_packed<float, at::BFloat16, float>(mask, ga, pa, gb, pb, oa, ob, incoming, stream);
  } else if (mask.scalar_type() == at::kFloat) {
    launch_pair_gate_packed<at::BFloat16, float, float>(mask, ga, pa, gb, pb, oa, ob, incoming, stream);
  } else {
    launch_pair_gate_packed<at::BFloat16, at::BFloat16, at::BFloat16>(mask, ga, pa, gb, pb, oa, ob, incoming, stream);
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return std::make_tuple(oa, ob);
}

at::Tensor lifernel_masked_gate_packed_cuda(
    const at::Tensor& mask, const at::Tensor& gate,
    const at::Tensor& projection, bool swapped) {
  validate_inputs(mask, gate, projection, gate, projection);
  TORCH_CHECK(gate.dim() >= 3, "packed gate requires [..., I, J, C]");
  const c10::cuda::CUDAGuard guard(gate.device());
  const auto dtype = (mask.scalar_type() == at::kFloat || gate.scalar_type() == at::kFloat)
      ? at::kFloat : at::kBFloat16;
  auto strides = gate.strides().vec();
  const int d = gate.dim();
  strides[d - 1] = gate.size(-3) * gate.size(-2);
  strides[d - 2] = swapped ? gate.size(-3) : 1;
  strides[d - 3] = swapped ? 1 : gate.size(-2);
  auto output = at::empty_strided(gate.sizes(), strides, gate.options().dtype(dtype));
  if (!gate.numel()) return output;
  const auto stream = at::cuda::getCurrentCUDAStream();
  if (gate.scalar_type() == at::kFloat && mask.scalar_type() == at::kFloat) {
    launch_pair_gate_packed<float, float, float, false>(mask, gate, projection, gate, projection, output, output, swapped, stream);
  } else if (gate.scalar_type() == at::kFloat) {
    launch_pair_gate_packed<float, at::BFloat16, float, false>(mask, gate, projection, gate, projection, output, output, swapped, stream);
  } else if (mask.scalar_type() == at::kFloat) {
    launch_pair_gate_packed<at::BFloat16, float, float, false>(mask, gate, projection, gate, projection, output, output, swapped, stream);
  } else {
    launch_pair_gate_packed<at::BFloat16, at::BFloat16, at::BFloat16, false>(mask, gate, projection, gate, projection, output, output, swapped, stream);
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return output;
}

std::tuple<at::Tensor, at::Tensor> lifernel_pair_gate_cuda(
    const at::Tensor& mask,
    const at::Tensor& gate_a,
    const at::Tensor& projection_a,
    const at::Tensor& gate_b,
    const at::Tensor& projection_b) {
  validate_inputs(mask, gate_a, projection_a, gate_b, projection_b);
  const c10::cuda::CUDAGuard device_guard(gate_a.device());
  const bool promote_to_float =
      mask.scalar_type() == at::kFloat || gate_a.scalar_type() == at::kFloat;
  const auto output_options = gate_a.options().dtype(
      promote_to_float ? at::kFloat : at::kBFloat16);
  auto output_a = at::empty(gate_a.sizes(), output_options);
  auto output_b = at::empty(gate_b.sizes(), output_options);
  const int64_t count = gate_a.numel();
  if (count == 0) {
    return std::make_tuple(output_a, output_b);
  }
  const auto stream = at::cuda::getCurrentCUDAStream();
  if (gate_a.scalar_type() == at::kFloat && mask.scalar_type() == at::kFloat) {
    launch_pair_gate<float, float, float>(
        mask, gate_a, projection_a, gate_b, projection_b, output_a, output_b, stream);
  } else if (
      gate_a.scalar_type() == at::kFloat &&
      mask.scalar_type() == at::kBFloat16) {
    launch_pair_gate<float, at::BFloat16, float>(
        mask, gate_a, projection_a, gate_b, projection_b, output_a, output_b, stream);
  } else if (
      gate_a.scalar_type() == at::kBFloat16 &&
      mask.scalar_type() == at::kFloat) {
    launch_pair_gate<at::BFloat16, float, float>(
        mask, gate_a, projection_a, gate_b, projection_b, output_a, output_b, stream);
  } else if (
      gate_a.scalar_type() == at::kBFloat16 &&
      mask.scalar_type() == at::kBFloat16) {
    launch_pair_gate<at::BFloat16, at::BFloat16, at::BFloat16>(
        mask, gate_a, projection_a, gate_b, projection_b, output_a, output_b, stream);
  } else {
    TORCH_CHECK(false, "unsupported mask/value dtype combination");
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return std::make_tuple(output_a, output_b);
}

at::Tensor lifernel_masked_gate_cuda(
    const at::Tensor& mask, const at::Tensor& gate, const at::Tensor& projection) {
  validate_inputs(mask, gate, projection, gate, projection);
  const c10::cuda::CUDAGuard device_guard(gate.device());
  const auto dtype = (mask.scalar_type() == at::kFloat || gate.scalar_type() == at::kFloat)
      ? at::kFloat : at::kBFloat16;
  auto output = at::empty(gate.sizes(), gate.options().dtype(dtype));
  if (gate.numel() == 0) return output;
  const auto stream = at::cuda::getCurrentCUDAStream();
  // paired=false removes the second branch at compile time; no duplicate
  // output, hidden copy or in-place mutation of caller-owned tensors.
  if (gate.scalar_type() == at::kFloat && mask.scalar_type() == at::kFloat) {
    launch_pair_gate<float, float, float, false>(
        mask, gate, projection, gate, projection, output, output, stream);
  } else if (gate.scalar_type() == at::kFloat) {
    launch_pair_gate<float, at::BFloat16, float, false>(
        mask, gate, projection, gate, projection, output, output, stream);
  } else if (mask.scalar_type() == at::kFloat) {
    launch_pair_gate<at::BFloat16, float, float, false>(
        mask, gate, projection, gate, projection, output, output, stream);
  } else {
    launch_pair_gate<at::BFloat16, at::BFloat16, at::BFloat16, false>(
        mask, gate, projection, gate, projection, output, output, stream);
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return output;
}

std::tuple<at::Tensor, at::Tensor, at::Tensor, at::Tensor>
lifernel_pair_gate_backward_cuda(
    const at::Tensor& mask, const at::Tensor& ga, const at::Tensor& pa,
    const at::Tensor& gb, const at::Tensor& pb,
    const at::Tensor& da, const at::Tensor& db) {
  validate_inputs(mask, ga, pa, gb, pb);
  const auto output_dtype =
      (mask.scalar_type() == at::kFloat || ga.scalar_type() == at::kFloat)
      ? at::kFloat : at::kBFloat16;
  for (const auto* grad : {&da, &db}) {
    TORCH_CHECK(grad->device() == ga.device(),
                "upstream gradients must use the value device");
    TORCH_CHECK(grad->is_contiguous() || grad->dim() <= 8,
                "strided upstream gradients currently support up to 8 dimensions");
    TORCH_CHECK(grad->sizes() == ga.sizes() && grad->scalar_type() == output_dtype,
                "upstream gradient shape/dtype must match the forward output");
  }
  const c10::cuda::CUDAGuard device_guard(ga.device());
  // PyTorch's elementwise backward keeps the dense upstream permutation.
  // A contiguous result changes downstream projection-gradient GEMM layouts.
  auto dga = at::empty_like(da, ga.options());
  auto dpa = at::empty_like(da, pa.options());
  auto dgb = at::empty_like(db, gb.options());
  auto dpb = at::empty_like(db, pb.options());
  if (ga.numel() == 0) return std::make_tuple(dga, dpa, dgb, dpb);
  const auto stream = at::cuda::getCurrentCUDAStream();
  if (ga.scalar_type() == at::kFloat && mask.scalar_type() == at::kFloat) {
    dispatch_pair_gate_backward<float, float, float>(
        mask, ga, pa, gb, pb, da, db, dga, dpa, dgb, dpb, stream);
  } else if (ga.scalar_type() == at::kFloat) {
    dispatch_pair_gate_backward<float, at::BFloat16, float>(
        mask, ga, pa, gb, pb, da, db, dga, dpa, dgb, dpb, stream);
  } else if (mask.scalar_type() == at::kFloat) {
    dispatch_pair_gate_backward<at::BFloat16, float, float>(
        mask, ga, pa, gb, pb, da, db, dga, dpa, dgb, dpb, stream);
  } else {
    dispatch_pair_gate_backward<at::BFloat16, at::BFloat16, at::BFloat16>(
        mask, ga, pa, gb, pb, da, db, dga, dpa, dgb, dpb, stream);
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return std::make_tuple(dga, dpa, dgb, dpb);
}

at::Tensor
lifernel_pair_gate_backward_packed_cuda(
    const at::Tensor& mask, const at::Tensor& ga, const at::Tensor& pa,
    const at::Tensor& gb, const at::Tensor& pb,
    const at::Tensor& da, const at::Tensor& db) {
  validate_inputs(mask, ga, pa, gb, pb);
  TORCH_CHECK((ga.dim() == 3 || (ga.dim() == 4 && ga.size(0) == 1)),
              "packed pair-gate backward supports 3D values or a singleton batch");
  const auto mask_view = ga.dim() == 4 ? mask.squeeze(0) : mask;
  const auto ga_view = ga.dim() == 4 ? ga.squeeze(0) : ga;
  const auto pa_view = ga.dim() == 4 ? pa.squeeze(0) : pa;
  const auto gb_view = ga.dim() == 4 ? gb.squeeze(0) : gb;
  const auto pb_view = ga.dim() == 4 ? pb.squeeze(0) : pb;
  const auto da_view = ga.dim() == 4 ? da.squeeze(0) : da;
  const auto db_view = ga.dim() == 4 ? db.squeeze(0) : db;
  TORCH_CHECK(channel_major_gradient(da_view) &&
                  channel_major_gradient(db_view),
              "packed pair-gate backward requires contraction-major gradients");
  const auto output_dtype =
      (mask.scalar_type() == at::kFloat || ga.scalar_type() == at::kFloat)
      ? at::kFloat : at::kBFloat16;
  TORCH_CHECK(da.scalar_type() == output_dtype && db.scalar_type() == output_dtype,
              "upstream gradient dtype must match the forward output");
  const c10::cuda::CUDAGuard device_guard(ga.device());
  auto packed_sizes = ga.sizes().vec();
  packed_sizes.back() *= 4;
  auto packed = at::empty(packed_sizes, ga.options());
  const auto branch_b_offset = 2 * ga.size(-1);
  const auto stream = at::cuda::getCurrentCUDAStream();
  if (ga.scalar_type() == at::kFloat && mask.scalar_type() == at::kFloat) {
    launch_pair_gate_backward_packed<float, float, float>(
        mask_view, ga_view, pa_view, da_view, packed, 0, stream);
    launch_pair_gate_backward_packed<float, float, float>(
        mask_view, gb_view, pb_view, db_view, packed, branch_b_offset, stream);
  } else if (ga.scalar_type() == at::kFloat) {
    launch_pair_gate_backward_packed<float, at::BFloat16, float>(
        mask_view, ga_view, pa_view, da_view, packed, 0, stream);
    launch_pair_gate_backward_packed<float, at::BFloat16, float>(
        mask_view, gb_view, pb_view, db_view, packed, branch_b_offset, stream);
  } else if (mask.scalar_type() == at::kFloat) {
    launch_pair_gate_backward_packed<at::BFloat16, float, float>(
        mask_view, ga_view, pa_view, da_view, packed, 0, stream);
    launch_pair_gate_backward_packed<at::BFloat16, float, float>(
        mask_view, gb_view, pb_view, db_view, packed, branch_b_offset, stream);
  } else {
    launch_pair_gate_backward_packed<at::BFloat16, at::BFloat16, at::BFloat16>(
        mask_view, ga_view, pa_view, da_view, packed, 0, stream);
    launch_pair_gate_backward_packed<at::BFloat16, at::BFloat16, at::BFloat16>(
        mask_view, gb_view, pb_view, db_view, packed, branch_b_offset, stream);
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return packed;
}
