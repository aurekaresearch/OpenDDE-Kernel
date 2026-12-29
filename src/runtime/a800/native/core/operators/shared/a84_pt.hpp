#pragma once
// Private main-stack BF16 PT. A flat [N*N,512] row call has N2=N*N, sx0=0.
// This is a different signature from the APB normalization of [N,N,512].
#include <array>
#include <bit>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <vector>
#include <limits>

namespace a84 {
using U=std::uint64_t;
struct Invocation {
    unsigned index,threads,smem;
    std::array<unsigned,3> grid;
    std::vector<U> args;
    bool operator==(const Invocation&) const=default;
};
struct PTPlan {
    Invocation norm,swi;
    bool operator==(const PTPlan&) const=default;
};
inline void small_size(unsigned n) {
    if(n<4 || n>128 || n%4 || n%16==0)
        throw std::invalid_argument("unsupported small pair signature");
}
inline PTPlan plan_pt(unsigned n,U x,U gamma,U beta,U normalized,U packed,U hidden) {
    small_size(n);
    const unsigned m=n*n;
    const U plane=U(m)*1024;
    const std::array<U,6> pointers={x,gamma,beta,normalized,packed,hidden};
    const std::array<U,6> bytes={plane,1024,1024,plane,4096*1024,plane*4};
    for(unsigned i=0;i<pointers.size();++i) {
        const U lo=pointers[i];
        if(!lo || lo%16 || lo>std::numeric_limits<U>::max()-bytes[i])
            throw std::invalid_argument("PT pointer range");
        for(unsigned j=0;j<i;++j)
            if(lo<pointers[j]+bytes[j] && pointers[j]<lo+bytes[i])
                throw std::invalid_argument("PT overlapping spans");
    }
    // Scale aliases the norm output, unused by the non-FP8 member. Both
    // compiler-generated scratch addresses are null on each kernel.
    return {{9,64,64,{(m+7)/8,1,1},{x,gamma,beta,normalized,normalized,m,m,512,
                    std::bit_cast<unsigned>(1.e-5f),0,512,512,0,0}},
            {2,128,65536,{128,(m+511)/512,1},{normalized,packed,hidden,m,0,0}}};
}
}
