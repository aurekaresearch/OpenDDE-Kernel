// SPDX-License-Identifier: Apache-2.0

#include <ATen/ATen.h>
#include <torch/library.h>

#include <tuple>

at::Tensor lifernel_bias_softmax_cuda(const at::Tensor&, const at::Tensor&, const at::Tensor&);
at::Tensor lifernel_bias_softmax_split_cuda(const at::Tensor&, const at::Tensor&, const at::Tensor&);
at::Tensor lifernel_mask_bias_softmax_cuda(
    const at::Tensor&, const at::Tensor&, const at::Tensor&, double);
at::Tensor lifernel_mask_bias_softmax_split_cuda(
    const at::Tensor&, const at::Tensor&, const at::Tensor&, double);
at::Tensor lifernel_softmax_pv_bf16_cuda(const at::Tensor&, const at::Tensor&, const at::Tensor&, const at::Tensor&, int64_t);
at::Tensor lifernel_packed_dual_projection_cuda(
    const at::Tensor&, const at::Tensor&, const at::Tensor&);
at::Tensor lifernel_packed_dual_projection_layout_cuda(
    const at::Tensor&, const at::Tensor&, const at::Tensor&, bool);
at::Tensor lifernel_dual_projection_layout_cuda(
    const at::Tensor&, const at::Tensor&, const at::Tensor&,
    const at::Tensor&, bool, bool);

at::Tensor lifernel_sigmoid_multiply_cuda(const at::Tensor& value, const at::Tensor& logits);
std::tuple<at::Tensor, at::Tensor> lifernel_sigmoid_multiply_backward_cuda(
    const at::Tensor& grad, const at::Tensor& value, const at::Tensor& logits);
at::Tensor lifernel_pair_transition_swiglu_cuda(
    const at::Tensor& activation, const at::Tensor& gate);
std::tuple<at::Tensor, at::Tensor>
lifernel_pair_transition_swiglu_backward_cuda(
    const at::Tensor& grad, const at::Tensor& activation, const at::Tensor& gate);
at::Tensor lifernel_pair_transition_packed_swiglu_cuda(
    const at::Tensor& packed);
at::Tensor lifernel_pair_transition_packed_swiglu_backward_cuda(
    const at::Tensor& grad, const at::Tensor& packed);

at::Tensor lifernel_masked_gate_cuda(
    const at::Tensor& mask, const at::Tensor& gate, const at::Tensor& projection);
at::Tensor lifernel_masked_gate_packed_cuda(
    const at::Tensor& mask, const at::Tensor& gate, const at::Tensor& projection, bool swapped);

std::tuple<at::Tensor, at::Tensor> lifernel_pair_gate_cuda(
    const at::Tensor& mask,
    const at::Tensor& gate_a,
    const at::Tensor& projection_a,
    const at::Tensor& gate_b,
    const at::Tensor& projection_b);

std::tuple<at::Tensor, at::Tensor> lifernel_pair_gate_packed_cuda(
    const at::Tensor& mask, const at::Tensor& ga, const at::Tensor& pa,
    const at::Tensor& gb, const at::Tensor& pb, bool incoming);

std::tuple<at::Tensor, at::Tensor, at::Tensor, at::Tensor>
lifernel_pair_gate_backward_cuda(
    const at::Tensor& mask, const at::Tensor& gate_a,
    const at::Tensor& projection_a, const at::Tensor& gate_b,
    const at::Tensor& projection_b, const at::Tensor& grad_a,
    const at::Tensor& grad_b);

at::Tensor
lifernel_pair_gate_backward_packed_cuda(
    const at::Tensor& mask, const at::Tensor& gate_a,
    const at::Tensor& projection_a, const at::Tensor& gate_b,
    const at::Tensor& projection_b, const at::Tensor& grad_a,
    const at::Tensor& grad_b);

std::tuple<at::Tensor, at::Tensor, at::Tensor>
lifernel_channel_major_layer_norm_forward_cuda(
    const at::Tensor& input, const at::Tensor& weight,
    const at::Tensor& bias, double eps);
std::tuple<at::Tensor, at::Tensor, at::Tensor>
lifernel_channel_major_layer_norm_backward_cuda(
    const at::Tensor& grad_output, const at::Tensor& input,
    const at::Tensor& weight, const at::Tensor& mean,
    const at::Tensor& rstd);

TORCH_LIBRARY(lifernel, m) {
  m.def("packed_dual_projection(Tensor x, Tensor packed_weight, Tensor mask) -> Tensor");
  m.def("packed_dual_projection_layout(Tensor x, Tensor packed_weight, Tensor mask, bool swapped) -> Tensor");
  m.def("dual_projection_layout(Tensor x, Tensor gate_weight, Tensor projection_weight, Tensor mask, bool swapped, bool narrow_bf16_output) -> Tensor");
  m.def("softmax_pv_bf16_experimental(Tensor scores, Tensor mask_bias, Tensor triangle_bias, Tensor value, int strategy) -> Tensor");
  m.def("bias_softmax(Tensor scores, Tensor mask_bias, Tensor triangle_bias) -> Tensor");
  m.def("bias_softmax_split(Tensor scores, Tensor mask_bias, Tensor triangle_bias) -> Tensor");
  m.def("mask_bias_softmax(Tensor scores, Tensor mask, Tensor triangle_bias, float inf) -> Tensor");
  m.def("mask_bias_softmax_split(Tensor scores, Tensor mask, Tensor triangle_bias, float inf) -> Tensor");
  m.def("masked_gate_packed(Tensor mask, Tensor gate, Tensor projection, bool swapped) -> Tensor");
  m.def("pair_gate_packed(Tensor mask, Tensor gate_a, Tensor projection_a, Tensor gate_b, Tensor projection_b, bool incoming) -> (Tensor, Tensor)");
  m.def("sigmoid_multiply(Tensor value, Tensor logits) -> Tensor");
  m.def("sigmoid_multiply_backward(Tensor grad, Tensor value, Tensor logits) -> (Tensor, Tensor)");
  m.def("pair_transition_swiglu(Tensor activation, Tensor gate) -> Tensor");
  m.def("pair_transition_swiglu_backward(Tensor grad, Tensor activation, Tensor gate) -> (Tensor, Tensor)");
  m.def("pair_transition_packed_swiglu(Tensor packed) -> Tensor");
  m.def("pair_transition_packed_swiglu_backward(Tensor grad, Tensor packed) -> Tensor");
  m.def("masked_gate(Tensor mask, Tensor gate, Tensor projection) -> Tensor");
  m.def(
      "pair_gate(Tensor mask, Tensor gate_a, Tensor projection_a, "
      "Tensor gate_b, Tensor projection_b) -> (Tensor, Tensor)");
  m.def(
      "pair_gate_backward(Tensor mask, Tensor gate_a, Tensor projection_a, "
      "Tensor gate_b, Tensor projection_b, Tensor grad_a, Tensor grad_b) "
      "-> (Tensor, Tensor, Tensor, Tensor)");
  m.def(
      "pair_gate_backward_packed(Tensor mask, Tensor gate_a, "
      "Tensor projection_a, Tensor gate_b, Tensor projection_b, "
      "Tensor grad_a, Tensor grad_b) -> Tensor");
  m.def(
      "channel_major_layer_norm_forward(Tensor input, Tensor weight, "
      "Tensor bias, float eps) -> (Tensor, Tensor, Tensor)");
  m.def(
      "channel_major_layer_norm_backward(Tensor grad_output, Tensor input, "
      "Tensor weight, Tensor mean, Tensor rstd) -> (Tensor, Tensor, Tensor)");
}

TORCH_LIBRARY_IMPL(lifernel, CUDA, m) {
  m.impl("packed_dual_projection", &lifernel_packed_dual_projection_cuda);
  m.impl("packed_dual_projection_layout", &lifernel_packed_dual_projection_layout_cuda);
  m.impl("dual_projection_layout", &lifernel_dual_projection_layout_cuda);
  m.impl("softmax_pv_bf16_experimental", &lifernel_softmax_pv_bf16_cuda);
  m.impl("bias_softmax", &lifernel_bias_softmax_cuda);
  m.impl("bias_softmax_split", &lifernel_bias_softmax_split_cuda);
  m.impl("mask_bias_softmax", &lifernel_mask_bias_softmax_cuda);
  m.impl("mask_bias_softmax_split", &lifernel_mask_bias_softmax_split_cuda);
  m.impl("masked_gate_packed", &lifernel_masked_gate_packed_cuda);
  m.impl("pair_gate_packed", &lifernel_pair_gate_packed_cuda);
  m.impl("sigmoid_multiply", &lifernel_sigmoid_multiply_cuda);
  m.impl("sigmoid_multiply_backward", &lifernel_sigmoid_multiply_backward_cuda);
  m.impl("pair_transition_swiglu", &lifernel_pair_transition_swiglu_cuda);
  m.impl(
      "pair_transition_swiglu_backward",
      &lifernel_pair_transition_swiglu_backward_cuda);
  m.impl(
      "pair_transition_packed_swiglu",
      &lifernel_pair_transition_packed_swiglu_cuda);
  m.impl(
      "pair_transition_packed_swiglu_backward",
      &lifernel_pair_transition_packed_swiglu_backward_cuda);
  m.impl("masked_gate", &lifernel_masked_gate_cuda);
  m.impl("pair_gate", &lifernel_pair_gate_cuda);
  m.impl("pair_gate_backward", &lifernel_pair_gate_backward_cuda);
  m.impl("pair_gate_backward_packed", &lifernel_pair_gate_backward_packed_cuda);
  m.impl(
      "channel_major_layer_norm_forward",
      &lifernel_channel_major_layer_norm_forward_cuda);
  m.impl(
      "channel_major_layer_norm_backward",
      &lifernel_channel_major_layer_norm_backward_cuda);
}
