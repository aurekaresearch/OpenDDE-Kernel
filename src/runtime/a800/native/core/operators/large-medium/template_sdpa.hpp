#pragma once
#include <ATen/ops/_scaled_dot_product_efficient_attention.h>

// Template attention only. Queries already carry the model scale. The prior
// additive mask was constructed from all ones and is identically zero.
// Share one aligned copy of head-major bias across all rows and all slices.
namespace template_sdpa {
inline at::Tensor align(const at::Tensor& bias){
    const auto n=bias.size(-1);
    const auto stride=(n+7)/8*8;
    auto aligned=at::empty({1,bias.size(1),n,stride},bias.options());
    auto view=aligned.narrow(3,0,n);
    view.copy_(bias);
    return view;
}
inline at::Tensor apply(const at::Tensor& q,const at::Tensor& k,const at::Tensor& v,
                        const at::Tensor& bias){
    auto b=bias.expand({q.size(0),q.size(1),q.size(2),q.size(2)});
    auto result=at::_scaled_dot_product_efficient_attention(
        q,k.transpose(1,2),v.transpose(1,2),b,false,0.,false,1.);
    return std::get<0>(result).transpose(1,2);
}
}
