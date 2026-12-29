#pragma once
// Native SM80 forward pair of TA operators within a validated B48 block.
// Caller owns all device storage. No allocation, provider selection or JIT.
#include "b48.hpp"
#include <array>
#include <cstdint>
#include <string>
#include <vector>

namespace ta50 {
using b48::U;
struct Slot {unsigned offset,bytes; bool operator==(const Slot&) const=default;};
struct Image {
    unsigned index;
    std::string name,sha;
    unsigned length,threads,shared;
    std::vector<Slot> slots;
};
const Image& image(unsigned index);
std::string read_image(const std::string& dir,unsigned index);
struct Argument {
    enum Type {ptr,i32,f32,f64} type;
    U bits;
    unsigned width() const {return type==ptr||type==f64?8:4;}
};
struct Step {
    enum Kind {ones,mm,kernel} kind;
    std::string name;
    // mm uses transposed A, direct B, alpha=1, beta=0. shape={m,n,k}.
    // For ones, shape[0] is byte count. Kernel shape is the original grid.
    std::array<unsigned,3> shape;
    unsigned index;
    std::vector<Argument> args;
};
// Preparation can throw before submission. Only validated full-row, BF16,
// implicit mask and the exact current-stream contract are in scope.
std::vector<Step> resolve(const b48::Plan&,const b48::Route&,const std::vector<b48::Region>&);
}
