#pragma once
#include <b49.hpp>
#include <variant>

// TM/PT command descriptors ONLY. No CUDA, cuBLAS or stream calls.
// Same authorized stream, immutable input/weight buffers, and single ownership
// through the final reader are external preconditions. No math-mode change.
namespace b50b {
using b48::U;
enum class Trans { N, T };
// A,B,C are column-major and in API order, not torch order. All byte addresses
// refer to BF16; ldX and strideX are *elements*. batch=1 means ordinary GemmEx,
// not a strided broadcast. FP32 compute request is not an algorithm witness.
struct Gemm {
    U a,b,c;
    Trans ta,tb;
    int m,n,k,lda,ldb,ldc;
    U stride_a,stride_b,stride_c;
    int batch;
    float alpha=1.0f,beta=0.0f;
    bool operator==(const Gemm&)const=default;
};
struct Zero2D {
    U dst,pitch_bytes,width_bytes,height; // unsigned 8-bit memset, value=0
    bool operator==(const Zero2D&)const=default;
};
struct Add {
    U z,update,out,elements;
    unsigned update_version; // logical cumulative out= writes, not a device parameter
    bool operator==(const Add&)const=default;
};
struct Command {
    unsigned op; // index in B48::ops and B49::Steps; interleave, never concatenate
    std::string label;
    std::string base; // written storage
    unsigned version_before,version_after; // per logical Tensor, not per address
    std::variant<Gemm,Zero2D,Add> payload;
    bool operator==(const Command&)const=default;
};
using Commands=std::vector<Command>;
Commands resolve(const b48::Plan&,const b48::Route&,const std::vector<b48::Region>&,
                 const b49::Library&,b49::Target,const b49::Steps&);
void require(const Commands&,const b48::Plan&,const b48::Route&,const std::vector<b48::Region>&,
             const b49::Library&,b49::Target,const b49::Steps&);
}
