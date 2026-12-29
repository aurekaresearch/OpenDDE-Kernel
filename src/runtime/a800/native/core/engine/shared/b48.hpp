#pragma once
#include <b47.hpp>
#include <cstdint>
#include <string>
#include <vector>

// CPU plan only. No kernel, provider selection, storage allocation or GPU authorization.
// After the caller has independently qualified the CAP24 SM80 P1 current route.
namespace b48 {
using U=std::uint64_t;
using Dims=std::vector<U>;
struct Route {
    bool sm80_p1_frozen_bf16=false, trunk=false, direct61=false, fpf_fast=false,
         grouped_pt=false, reverse_bias=false, implicit_all=false, full_rows=false;
    bool graph=false, capture=false, observed=false, fp8=false, recompute_tm=false;
    U pt_rows=524288;
};
struct Buffer {
    std::string id,type; // effective compute input, not necessarily file dtype
    Dims shape;
    U bytes;
    std::string source; // input, temp, output, packed/<role>, raw/<suffix>
    int first=-1,last=-1; // inclusive logical uses, export is a consumer
    bool operator==(const Buffer&) const=default;
};
struct View {
    std::string id,base;
    Dims shape,stride; // elements; relative to base, NOT file or slab
    U offset=0;
    bool operator==(const View&) const=default;
};
struct Op {
    std::string label,member,math;
    Dims grid; // empty for library/semantic steps
    std::vector<std::string> reads,writes; // view names
    bool operator==(const Op&) const=default;
};
struct Plan {
    U n,layer,pitch,nt;
    bool span;
    double eps,scale64;
    std::vector<Buffer> buffers;
    std::vector<View> views;
    std::vector<Op> ops;
    bool operator==(const Plan&) const=default;
};
struct Binding {
    std::string id;
    b47::Weight source; // owning handle to BF16 file/slab
    bool widen_f32;      // exact expansion required BEFORE use
};
Plan make(U n,U layer,const Route&);
U end_bytes(const View&,const Buffer&); // checked exclusive end
void validate(const Plan&,const Route&);
std::vector<Binding> bind_weights(const Plan&,const Route&,const b47::Layer&); // ordinary37 only
// Absolute byte ranges, all from one execution address space. Address arithmetic
// only: caller still establishes device/stream ownership, dtype and alignment.
struct Region { std::string base; U address,capacity; };
// Returned addresses follow Plan::views order. No dereference, copy or allocation
// of tensor storage. Only ordered private temps with disjoint uses may overlap.
std::vector<U> addresses(const Plan&,const Route&,const std::vector<Region>&);
// Must run both opaque single branches before this boundary is valid.
void connect(const Plan&,const Plan&,const Route&);
}
