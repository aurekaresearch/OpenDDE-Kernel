#pragma once
#include <array>
#include <bit>
#include <cstdint>
#include <cstring>
#include <future>
#include <stdexcept>
#include <type_traits>
#include <utility>
#if defined(__SSE2__)
#include <emmintrin.h>
#endif

namespace night {
// Never dereference mapped words as unaligned floats. This is integer
// promotion, including signed zero, subnormals, and all NaN payloads.
inline void widen(void* target,const void* source,std::size_t bytes) {
    static_assert(std::endian::native==std::endian::little);
    if (!target || !source || !bytes || bytes%2 || bytes>SIZE_MAX/2)
        throw std::invalid_argument("night: invalid BF16 extent");
    const auto* p=static_cast<const unsigned char*>(source);
    auto* q=static_cast<unsigned char*>(target);
    std::size_t j=0;
#if defined(__SSE2__)
    for(;j+16<=bytes;j+=16){
        __m128i a;
        std::memcpy(&a,p+j,16);
        auto lo=_mm_unpacklo_epi16(_mm_setzero_si128(),a);
        auto hi=_mm_unpackhi_epi16(_mm_setzero_si128(),a);
        std::memcpy(q+2*j,&lo,16);
        std::memcpy(q+2*j+16,&hi,16);
    }
#endif
    for(;j<bytes;j+=2) {
        std::uint16_t x;
        std::memcpy(&x,p+j,2);
        std::uint32_t y=std::uint32_t(x)<<16;
        std::memcpy(q+2*j,&y,4);
    }
}

// CPU-only producers. The invoking thread consumes in exact layer order.
// Refill after consumption: at most three layers in flight including the
// one being copied. std::launch::async futures join on all failure paths.
template<class Prepare,class Consume>
void ordered(unsigned depth,Prepare&& prepare,Consume&& consume) {
    using P=std::invoke_result_t<Prepare&,unsigned>;
    static_assert(!std::is_reference_v<P>);
    if(!depth || depth>48) throw std::invalid_argument("night: depth");
    constexpr unsigned width=3;
    std::array<std::future<P>,width> jobs;
    auto start=[&](unsigned i) {
        jobs[i%width]=std::async(std::launch::async,[&prepare,i]{return prepare(i);});
    };
    for(unsigned i=0;i<depth && i<width;++i) start(i);
    for(unsigned i=0;i<depth;++i) {
        consume(i,jobs[i%width].get());
        if(i+width<depth) start(i+width);
    }
}
} // namespace night
