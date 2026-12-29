#pragma once
#include <algorithm>
#include <array>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <string_view>
#include <optional>
#include <exception>
#include <numeric>
#include "plane_tiles.hpp"

namespace ode_request {
// Single-job, single-worker process. Reject only before entering the predictor.
struct Unsupported : std::runtime_error { using runtime_error::runtime_error; };
inline void domain(bool yes,const char* reason) { if(!yes)throw Unsupported(reason); }

// Derive admission from the actual dense kernels and their index types.
// A single TM plane uses signed 32-bit element offsets. Both planes
// share an allocation, but their channel strides are promoted to i64.
// Main KVQG uses 64-bit matrix offsets and bounded row GEMMs. The
// confidence stack switches to disjoint outer-row bands before overflow.
inline bool residue_capacity(uint64_t n) {
    if (!n || n>INT32_MAX/512/n) return false;
    const uint64_t pitch=(n+15)/16*16;
    return pitch*pitch*512<=INT32_MAX;
}
// Structural attention uses independent slabs. Bound the packed bias
// allocation, the 32-bit element extent and the launch geometry separately.
inline bool refiner_capacity(unsigned width) {
    if (!width || width>UINT32_MAX/256/width) return false;
    const tile_geometry::Square shape(width,128,64);
    return uint64_t(shape.pages)*shape.pages*4096*32<=INT32_MAX &&
           // refiner in/cols and row projections all widen before the
           // channel product. Output launches are separately banded.
           uint64_t(shape.pitch)*shape.pitch*256<=UINT32_MAX &&
           shape.supports_projection();
}

// R2 uses row-major 64-by-64 bias tiles, NOT the direct attention warp layout.
// Only the negative NT specializations are in this bank. The aligned class
// uses the bounded, disjoint ATen body + edge copy in the large worker.
inline bool local_confidence_tiles(unsigned n){
    const unsigned t=(n+63)/64;
    // Guarded R2 consumes the original bias. Its ABI has no tile-count
    // argument. Only the full even-row route needs a packed tile copy.
    if(t%16 || n%2)return false;
    domain(residue_capacity(n) &&
           uint64_t(t)*t*4096*32<=(256ull<<20),"large confidence tile copy");
    return true;
}

// One or two 64-token pages. A partial initial page has its own
// masked KV producer in both attention paths. TM columns use a dynamic
// non-aligned tile count, including a single tile. The padded span14
// variant reconstructs at most one row crossing within each 128-lane tile.
// Possible start residues are multiples of gcd(pitch,128).
inline unsigned compact_pitch(unsigned n){
    if(n<=4 || n>128)return 0;
    // Very short rows use the masked, one-row TM producer and explicit
    // physical edge clears. Do not invent logical rows or attention keys.
    if(n<32)return (n+15)/16*16;
    unsigned pitch=(n+15)/16*16;
    // Widen only physical TM planes when a padded 128-lane span could
    // cross two rows. N, all normalization extents and TA remain unpadded.
    while(pitch!=n && pitch+std::gcd(pitch,128u)<128)pitch+=16;
    const unsigned groups=(n*pitch+127)/128;
    return groups<=n && 2*groups>=pitch*pitch/128 ? pitch : 0;
}
inline bool compact_span(unsigned n){return compact_pitch(n)!=0;}
inline bool short_pair(int n) {
    return n>128 && n<256;
}
// The primary stack and expanded pair plane have independent schedules.
// The logical extent is never rounded to an admitted shape.
inline bool bridge_pair(int n){
    return n>512 && residue_capacity(n) && n*n<=524288;
}
inline bool bridge_refiner(int m){
    return m>128 && m<=1448 && m*m%524288!=1;
}
inline bool warp_refiner(unsigned m){
    // R2 needs a negative inner extent attribute. A final one-row
    // slab likewise cannot use its runtime row signature.
    if(!refiner_capacity(m))throw Unsupported("unsupported expanded extent");
    if(m%16==0 || m>=1342)return true;
    if(m*m<=524288)return false;
    const unsigned slab=std::min(524288u/m,m/4)/64*64;
    return slab && m%slab==1;
}
// N is the logical row count. Index the unaligned image by the true
// row count, never by a rounded-up logical sequence length.
inline bool large_tail(int n){
    if(!residue_capacity(n) || n*n<=524288 || !(n%4))return false;
    const int slab=std::min(524288/n,n/4)/64*64;
    return slab>=32 && uint64_t(slab)*n*2048<=INT32_MAX;
}
inline bool expanded_plane(unsigned m) {
    // Tall row-wise outputs are partitioned by the launch planner.
    return m>128 && refiner_capacity(m);
}
struct Shape {
    int n, m, atoms, chains;
    std::array<uint32_t,2> seeds;
    int windows() const {return (atoms+31)/32;}
    // A, ceil(A/32) are runtime i32s at slots 7 and 8. Never send an
    // aligned scalar to the original negative/negative recipe.
    unsigned atom_image() const {
        if(atoms<=32){
            // One true atom window. The slot-8 value is a nonzero divisor;
            // grid=20, block -> (sample, window=0, head). A includes OXT.
            // Keep both the A-aligned and unaligned image identities.
            domain(n>4 && n<32 && chains==1 && atoms>=4*n+1 && windows()==1,
                   "single atom window");
            return atoms%16==0 ? 150u : 23u;
        }
        domain(atoms<=16384,"atom dispatch extent");
        const unsigned attr=unsigned(atoms%16==0)+2u*unsigned(windows()%16==0);
        return attr ? 149u+attr : 23u;
    }
    int pad() const {return windows()*32-atoms;}
    bool allows(int64_t seed) const {return seed==seeds[0] || seed==seeds[1];}
    unsigned atom_ln() const {return windows()/64 + (windows()%64>=16);}
    struct PairLN { unsigned unaligned=0, aligned=0; };
    PairLN pair_ln_counts() const {
        const int tile=m*m<=524288?m:131072/m/8*8;
        PairLN calls;
        for(int i=0;i<m;i+=tile){
            int rows=std::min(tile,m-i)*m;
            if(rows>=65536){
                // #40 and #120 require a non-aligned last spatial axis.
                // The ATen projection path handles its complement locally.
                if(m%16==0)continue;
                if(rows%16)calls.unaligned+=2;
                else calls.aligned+=2;
            }
        }
        return calls;
    }
    unsigned pair_ln() const {
        const auto calls=pair_ln_counts();
        return calls.unaligned+calls.aligned;
    }
    std::string_view family() const {
        domain(n>4 && residue_capacity(n) && m>=n && m<=2*n && atoms>=4*n && atoms<=16384 &&
               (chains==1 || chains==2),"protein geometry");
        domain(compact_span(n) || short_pair(n) || n%2==0 || (n>256 && n<512) || bridge_pair(n) || large_tail(n),"guarded attention unavailable");
        (void)atom_image();
        if(n<=128){
            domain(compact_span(n),"small graph signature");
            domain(m>4 && m<=256 && atoms<=2048 && windows()>=1,
                   "small refiner and atom cache signature");
            return "small";
        }
        const int p=(n+15)/16*16, groups=(n*p+127)/128;
        const bool span=100*groups<=96*n*((n+127)/128);
        if(span)domain(2*groups>=p*p/128,"confidence span specialization");
        if(n*n<=524288){
            domain(atoms<=8192 && bridge_refiner(m),"medium refiner and atom signature");
            pair_ln();
            return "medium";
        }
        domain(n*n>524288 && residue_capacity(n) && (n%4==0 || large_tail(n)),"no pair launch family");
        (void)local_confidence_tiles(n);
        domain(((n+127)/128)%16,"large TM projection layout");
        for(int limit:{262144,524288})
            domain(n*n%limit==0 || n*n%limit>1,"PT narrow remainder");
        domain(expanded_plane(m) && m>=n && m*m%524288!=1,"large refiner specialization");
        pair_ln();
        return "large";
    }
    unsigned sampled_depth(uint64_t depth) const {
        domain(depth && depth<=16384,"MSA depth specialization");
        // At depth one the small worker uses local ATen MSA normalization.
        return unsigned(std::min<uint64_t>(depth,1280));
    }
    template<class Info> unsigned sampled(const Info& i) const {
        if(i.n!=unsigned(n)||i.m!=unsigned(m)||i.atoms!=unsigned(atoms)||!i.depth)
            throw std::runtime_error("job geometry mismatch");
        return sampled_depth(i.depth);
    }
};

Shape inspect(int argc,char** argv,bool depth_check=false);
void verify_inputs(const Shape& shape,char** argv);
// A worker can run multiple admitted requests, but never concurrently. The
// asynchronous Job constructor borrows only this request via an explicit bind.
inline thread_local const Shape* current20=nullptr;
class Binding20 {
    const Shape* bound;
public:
    explicit Binding20(const Shape* shape):bound(shape){
        if(current20)throw std::logic_error("nested request");
        current20=bound;
    }
    Binding20(const Binding20&)=delete;
    Binding20& operator=(const Binding20&)=delete;
    ~Binding20(){
        if(current20!=bound)std::terminate();
        current20=nullptr;
    }
};
inline const Shape& active(const Shape* first=nullptr){
    if(current20){
        if(first)throw std::logic_error("fixed request inside series");
        return *current20;
    }
    static const std::optional<Shape> fixed=first?std::optional<Shape>(*first):std::nullopt;
    if(!fixed || (first && first->seeds!=fixed->seeds))throw std::logic_error("request lifetime");
    return *fixed;
}
} // namespace ode_request
