#pragma once
#include "arena.hpp"
#include <span>

// One host preparation per requested layer. Offsets are in bytes, from a
// 256-byte aligned contiguous allocation. No device access or CPU fallback.
namespace pair53 {
using b48::U;
struct Range {U ptr,bytes;};
struct Inputs {
    Range weights,workspace,s,z,result;
};
class Session {
    b48::Plan p;
    arena::Layout layout;
    std::vector<b48::Region> slots;
    std::vector<unsigned char> data;
public:
    Session(const b47::Directory&,unsigned n,unsigned layer,unsigned compression=0);
    static constexpr b48::Route route(){return {true,true,true,true,true,true,true,true};}
    const b48::Plan& plan()const{return p;}
    std::span<const unsigned char> weights() const & {return data;}
    std::span<const unsigned char> weights() const && = delete;
    const auto& offsets()const & {return slots;}
    U workspace_bytes()const{return layout.bytes+p.n*1024;}
    std::vector<b48::Region> bind(const Inputs&)const;
};
}
