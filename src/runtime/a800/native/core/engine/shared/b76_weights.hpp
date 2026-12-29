#include "night.hpp"
#pragma once
// Include from the same native/ directory as the extended b47.hpp.
// The immutable mapped release is never handed to ATen as mutable storage.
#include <b47.hpp>
#include <ATen/ATen.h>
#include <ATen/core/grad_mode.h>
#include <bit>
#include <cstdint>
#include <cstring>
#include <limits>
#include <map>
#include <stdexcept>

namespace b76 {
using Weights=std::map<std::string,at::Tensor>;  // identical to b66::Weights
using Keys=std::vector<std::string>;

inline Keys aux_names(const b47::Directory& dir) {
    Keys names;
    for(auto& k:dir.names()) {
        if(k.starts_with("msa_module.") || k.starts_with("template_embedder.") ||
           k.starts_with("relative_position_encoding.") ||
           k.starts_with("linear_no_bias") || k.starts_with("layernorm_"))
            names.push_back(std::move(k));
    }
    if(names.size()!=342) throw std::invalid_argument("A75 auxiliary inventory");
    return names;
}

// Exact full keys, not suffix/regex matches. Resolve every request before
// allocating. The caller can keep the owned CPU results after closing dir.
inline Weights load(const b47::Directory& dir, const Keys& keys) {
    static_assert(std::endian::native==std::endian::little && sizeof(float)==4 &&
                  std::numeric_limits<float>::is_iec559);
    if(keys.empty() || keys.size()>4483 || at::GradMode::is_enabled() ||
       c10::InferenceMode::is_enabled())
        throw std::invalid_argument("B76 inventory or inference policy");
    std::map<std::string,b47::Weight> selected;
    for(const auto& k:keys) {
        auto part=dir.named(k);
        if(part.role!=k || !part.data || uintptr_t(part.data.get())%64 ||
           !selected.emplace(k,std::move(part)).second)
            throw std::invalid_argument("B76 weight contract");
    }
    Weights result;
    for(const auto& [k,part]:selected) {
        std::vector<int64_t> shape(part.shape.begin(),part.shape.end());
        auto x=at::empty(shape, at::TensorOptions().dtype(at::kFloat).device(at::kCPU));
        if(size_t(x.numel())*2!=part.size) throw std::invalid_argument("B76 extent");
        const auto* src=part.data.get();
        auto* dst=x.data_ptr<float>();
        night::widen(dst,src,part.size);
        result.emplace(k,std::move(x));
    }
    return result;
}
inline Weights aux75(const b47::Directory& dir) {
    return load(dir,aux_names(dir));
}
} // namespace b76
