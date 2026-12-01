// SPDX-License-Identifier: Apache-2.0
// Independent fused load/product implementation. The reduction helper is from
// installed PyTorch (BSD-3-Clause), pinned to v2.7.1 for compatibility.
// Public numerical reference: aten/src/ATen/native/cuda/{SoftMax.cu,
// PersistentSoftmax.cuh}. First-order derivative, original row families.
#include <ATen/ATen.h>
#include <ATen/cuda/CUDAContext.h>
#include <ATen/native/cuda/PersistentSoftmax.cuh>
#include <ATen/native/cuda/block_reduce.cuh>
#include <ATen/native/cuda/MemoryAccess.cuh>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <torch/library.h>

namespace {
struct RowSum {
  __device__ float combine(float a, float b) const { return a + b; }
  __device__ float warp_shfl_down(float x, int offset) const {
    return WARP_SHFL_DOWN(x, offset);
  }
};

template <typename T, bool Cache>
__device__ float product_at(const T* g, const T* p, int col,
                           T* products, T* probabilities) {
  const T probability = p[col];
  const T product = T(__fmul_rn(float(g[col]), float(probability)));
  if constexpr (Cache) {
    products[col] = product;
    probabilities[col] = probability;
  }
  return float(product);
}

template <typename T, bool Cache>
__device__ float product_vector(const T* g, const T* p, int col, float sum,
                               T* products, T* probabilities) {
  constexpr int count = 16 / sizeof(T);
  using Vec = at::native::memory::aligned_vector<T, count>;
  Vec gv, pv, product;
  // In the aligned row family p and the shared rows are vector aligned; an
  // unusual grad storage offset may still require scalar loads, not new math.
  if (reinterpret_cast<uintptr_t>(g + col) % 16 == 0) {
    gv = *reinterpret_cast<const Vec*>(g + col);
  } else {
    #pragma unroll
    for (int i = 0; i < count; ++i) gv.val[i] = g[col+i];
  }
  pv = *reinterpret_cast<const Vec*>(p + col);
  #pragma unroll
  for (int i = 0; i < count; ++i) {
    product.val[i] = T(__fmul_rn(float(gv.val[i]), float(pv.val[i])));
    sum += float(product.val[i]);
  }
  if constexpr (Cache) {
    *reinterpret_cast<Vec*>(products + col) = product;
    *reinterpret_cast<Vec*>(probabilities + col) = pv;
  }
  return sum;
}

// Torch has two different long-row reduction trees. Aligned, shared-memory
// rows use shuffle/block reduction; the general ILP family sums each warp's
// 32 thread-partials serially, then sums those warp-partials serially. Keep
// both trees and the original temporary's row alignment, even without a tmp.
template <typename T, bool ShuffleTree, bool Cache>
__global__ void long_product_backward(const T* grad, const T* probability,
                                     T* result, int n) {
  constexpr int ilp = 16 / sizeof(T);
  extern __shared__ unsigned char storage[];
  float* partial = reinterpret_cast<float*>(storage);
  T* products = reinterpret_cast<T*>(partial + blockDim.x + 32);
  T* probabilities = products + n;
  const int64_t row = int64_t(blockIdx.x) * n;
  const T* g = grad + row;
  const T* p = probability + row;
  float sum = 0;
  int start = 0;
  if constexpr (!ShuffleTree) {
    // Torch materializes grad*probability in a fresh aligned allocation.
    // Its alignment is independent of the input grad's storage offset.
    const int shift = row % ilp;
    if (shift) {
      const int col = int(threadIdx.x) - shift;
      if (col >= 0 && col < n)
        sum += product_at<T,Cache>(g,p,col,products,probabilities);
      start = blockDim.x - shift;
    }
  }
  const int remaining = n - start;
  const int vector_end = start + remaining - remaining % (ilp * blockDim.x);
  for (int col = start + threadIdx.x * ilp; col < vector_end;
       col += blockDim.x * ilp) {
    if constexpr (ShuffleTree) {
      sum = product_vector<T,Cache>(g,p,col,sum,products,probabilities);
    } else {
      #pragma unroll
      for (int j = 0; j < ilp; ++j)
        sum += product_at<T,Cache>(g,p,col+j,products,probabilities);
    }
  }
  // Shared-memory family's final vector still belongs to one thread, whereas
  // the general family's remainder is scalar-strided across all threads.
  if constexpr (ShuffleTree) {
    for (int col = vector_end + threadIdx.x * ilp; col < n;
         col += blockDim.x * ilp) {
      sum = product_vector<T,Cache>(g,p,col,sum,products,probabilities);
    }
    sum = at::native::cuda_utils::BlockReduce(sum, RowSum{}, 0.0f, partial);
    if (threadIdx.x == 0) partial[0] = sum;
    __syncthreads();
  } else {
    for (int col = vector_end + threadIdx.x; col < n; col += blockDim.x)
      sum += product_at<T,Cache>(g,p,col,products,probabilities);
    partial[threadIdx.x] = sum;
    __syncthreads();
    if (threadIdx.x < blockDim.x / 32) {
      float warp_sum = 0;
      for (int i = 0; i < 32; ++i) warp_sum += partial[threadIdx.x * 32 + i];
      partial[blockDim.x + threadIdx.x] = warp_sum;
    }
    __syncthreads();
    if (threadIdx.x == 0) {
      float total = 0;
      for (int i = 0; i < blockDim.x / 32; ++i) total += partial[blockDim.x + i];
      partial[0] = total;
    }
    __syncthreads();
  }
  sum = partial[0];
  for (int col = threadIdx.x; col < n; col += blockDim.x) {
    const float pvalue = Cache ? float(probabilities[col]) : float(p[col]);
    const float product = Cache ? float(products[col])
        : float(T(__fmul_rn(float(g[col]), pvalue)));
    result[row + col] = T(product - pvalue * sum);
  }
}

template <typename T>
void launch_long(const at::Tensor& grad, const at::Tensor& p, at::Tensor& out,
                 bool cache_requested) {
  int n = p.size(-1);
  constexpr int ilp = 16 / sizeof(T);
  int maximum = std::min(n / ilp, 1024) / 2;
  int threads = 32;
  while (threads < maximum) threads *= 2;
  auto properties = at::cuda::getCurrentDeviceProperties();
  size_t native_reduction = (threads / 32) * sizeof(float);
  const bool shuffle = n % ilp == 0 &&
      reinterpret_cast<uintptr_t>(p.const_data_ptr<T>()) % 16 == 0 &&
      size_t(n) < (properties->sharedMemPerBlock - native_reduction) / sizeof(T);
  size_t shared_bytes = (threads + 32) * sizeof(float);
  const bool cache = cache_requested &&
      shared_bytes + 2 * size_t(n) * sizeof(T) <= properties->sharedMemPerBlock;
  if (cache) shared_bytes += 2 * size_t(n) * sizeof(T);
  int64_t rows = p.numel() / n;
  auto stream = at::cuda::getCurrentCUDAStream();
#define LONG(S,C) long_product_backward<T,S,C><<<rows,threads,shared_bytes,stream>>>( \
    grad.const_data_ptr<T>(),p.const_data_ptr<T>(),out.mutable_data_ptr<T>(),n)
  if (shuffle) {
    if (cache) { LONG(true,true); } else { LONG(true,false); }
  } else {
    if (cache) { LONG(false,true); } else { LONG(false,false); }
  }
#undef LONG
}

template <typename T, int LogN>
__global__ void fused_product_backward(const T* grad, const T* probability,
                                      T* result, int64_t rows, int n) {
  constexpr int power = 1 << LogN;
  constexpr int width = power < 32 ? power : 32;
  constexpr int items = power / width;
  constexpr int batch = power <= 128 ? 2 : 1;
  const int64_t first = (int64_t(blockIdx.x) * blockDim.y + threadIdx.y) * batch;
  float products[batch][items], probabilities[batch][items];
  float sums[batch] = {};
  #pragma unroll
  for (int r = 0; r < batch; ++r) {
    #pragma unroll
    for (int k = 0; k < items; ++k) {
      int col = threadIdx.x + k * width;
      float p = 0, product = 0;
      if (first + r < rows && col < n) {
        int64_t i = (first + r) * n + col;
        p = float(probability[i]);
        // Torch first materializes grad*output in the input dtype. Keep that
        // rounding even though this fused path never writes the temporary.
        product = float(T(__fmul_rn(float(grad[i]), p)));
      }
      products[r][k] = product;
      probabilities[r][k] = p;
      sums[r] += product;
    }
  }
  warp_reduce<float, batch, width, Add>(sums);
  #pragma unroll
  for (int r = 0; r < batch; ++r) {
    #pragma unroll
    for (int k = 0; k < items; ++k) {
      int col = threadIdx.x + k * width;
      if (first + r < rows && col < n) {
        result[(first + r) * n + col] = T(
            products[r][k] - probabilities[r][k] * sums[r]);
      }
    }
  }
}

template <typename T>
void launch(const at::Tensor& grad, const at::Tensor& p, at::Tensor& out) {
  int n = p.size(-1), power = 1, log = 0;
  while (power < n) { power *= 2; ++log; }
  int width = std::min(power, 32), batch = power <= 128 ? 2 : 1;
  int64_t rows = p.numel() / n;
  dim3 threads(width, 128 / width);
  int64_t blocks = (rows + threads.y * batch - 1) / (threads.y * batch);
  auto stream = at::cuda::getCurrentCUDAStream();
  switch (log) {
#define CASE(L) case L: fused_product_backward<T,L><<<blocks,threads,0,stream>>>( \
    grad.const_data_ptr<T>(),p.const_data_ptr<T>(),out.mutable_data_ptr<T>(),rows,n); break
    CASE(0); CASE(1); CASE(2); CASE(3); CASE(4); CASE(5);
    CASE(6); CASE(7); CASE(8); CASE(9); CASE(10);
#undef CASE
  }
}

at::Tensor run(const at::Tensor& grad, const at::Tensor& p) {
  TORCH_CHECK(grad.is_cuda() && p.is_cuda() && grad.device() == p.device());
  TORCH_CHECK(grad.sizes() == p.sizes() && grad.scalar_type() == p.scalar_type());
  TORCH_CHECK(grad.is_contiguous() && p.is_contiguous() && p.dim() > 0);
  TORCH_CHECK(p.size(-1) > 0 && p.size(-1) < std::numeric_limits<int>::max());
  TORCH_CHECK(p.scalar_type() == at::kFloat || p.scalar_type() == at::kBFloat16);
  c10::cuda::CUDAGuard guard(p.device());
  auto out = at::empty_like(p);
  if (p.numel() == 0) return out;
  if (p.size(-1) <= 1024) {
    if (p.scalar_type() == at::kFloat) launch<float>(grad,p,out);
    else launch<at::BFloat16>(grad,p,out);
  } else {
    if (p.scalar_type() == at::kFloat) launch_long<float>(grad,p,out,true);
    else launch_long<at::BFloat16>(grad,p,out,true);
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return out;
}

at::Tensor long_probe(const at::Tensor& grad, const at::Tensor& p, bool cache) {
  TORCH_CHECK(grad.is_cuda() && p.is_cuda() && grad.device() == p.device());
  TORCH_CHECK(grad.sizes() == p.sizes() && grad.scalar_type() == p.scalar_type());
  TORCH_CHECK(grad.is_contiguous() && p.is_contiguous() && p.dim() > 0);
  TORCH_CHECK(p.size(-1) > 1024 && p.size(-1) < std::numeric_limits<int>::max());
  TORCH_CHECK(p.scalar_type() == at::kFloat || p.scalar_type() == at::kBFloat16);
  c10::cuda::CUDAGuard guard(p.device());
  auto out = at::empty_like(p);
  if (p.numel() == 0) return out;
  if (p.scalar_type() == at::kFloat) launch_long<float>(grad,p,out,cache);
  else launch_long<at::BFloat16>(grad,p,out,cache);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return out;
}
}

TORCH_LIBRARY_FRAGMENT(lifernel, m) {
  m.def("softmax_backward_fused(Tensor grad, Tensor probability) -> Tensor");
  m.def("softmax_backward_long_probe(Tensor grad, Tensor probability, bool cache) -> Tensor");
}
TORCH_LIBRARY_IMPL(lifernel, CUDA, m) {
  m.impl("softmax_backward_fused", &run);
  m.impl("softmax_backward_long_probe", &long_probe);
}
