// SPDX-License-Identifier: Apache-2.0
// Independent autograd edges over caller-owned converted activation storage.

#include <ATen/ATen.h>
#include <torch/csrc/autograd/custom_function.h>
#include <torch/library.h>

namespace {

class ProjectionCastEdge
    : public torch::autograd::Function<ProjectionCastEdge> {
 public:
  static at::Tensor forward(torch::autograd::AutogradContext* ctx,
                            const at::Tensor& source,
                            const at::Tensor& cached) {
    TORCH_CHECK(source.sizes() == cached.sizes(),
                "projection cast storage shape must match its source");
    TORCH_CHECK(source.device() == cached.device(),
                "projection cast storage must be on the source device");
    ctx->saved_data["source_dtype"] = static_cast<int64_t>(source.scalar_type());
    // A distinct view/edge for each projection; the underlying detached
    // conversion storage is shared. No source/cache is retained by this node.
    return cached.view(cached.sizes());
  }

  static torch::autograd::variable_list backward(
      torch::autograd::AutogradContext* ctx,
      torch::autograd::variable_list grads) {
    const auto dtype = static_cast<at::ScalarType>(
        ctx->saved_data["source_dtype"].toInt());
    return {grads[0].to(dtype), at::Tensor()};
  }
};

at::Tensor projection_cast_edge(const at::Tensor& source,
                               const at::Tensor& cached) {
  return ProjectionCastEdge::apply(source, cached);
}

}  // namespace

TORCH_LIBRARY_FRAGMENT(lifernel, m) {
  m.def("projection_cast_edge(Tensor source, Tensor(a) cached) -> Tensor(a)");
}

TORCH_LIBRARY_IMPL(lifernel, CompositeImplicitAutograd, m) {
  m.impl("projection_cast_edge", &projection_cast_edge);
}
