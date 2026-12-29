#pragma once
// No Python runtime. Scalar uint32 entropy -> PCG64 via the public
// SeedSequence mixing algorithm. Distributions use installed libnpyrandom.a,
// NOT an alternative Gaussian sampler. Only full 64-bit draws are consumed.
#include <numpy/random/bitgen.h>
#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <stdexcept>
extern "C" double random_standard_normal(bitgen_t*);
namespace b78 {
class PCG {
    using U=uint32_t;
    using L=uint64_t;
    using W=__uint128_t;
    static constexpr W multiplier=(W(0x2360ed051fc65da4ULL)<<64)|0x4385df649fccf645ULL;
    W value,increment;
    void step(){value=value*multiplier+increment;}
    L bits() {
        step();
        return std::rotr(L(value)^L(value>>64),int(value>>122));
    }
    static L raw(void* p){return static_cast<PCG*>(p)->bits();}
    static double uniform(void* p){return double(raw(p)>>11)*0x1p-53;}
    bool invalid=false;
    static U unused(void* p){static_cast<PCG*>(p)->invalid=true;return 0;}
    static std::array<L,4> expand(U entropy) {
        U h=0x43b0d7e5u;
        auto hash=[&](U x,U k) {
            x^=h; h*=k; x*=h;
            return x^(x>>16);
        };
        std::array<U,4> pool{entropy,0,0,0};
        for(auto& x:pool)x=hash(x,0x931e8875u);
        for(auto& x:pool)for(auto& y:pool)if(&x!=&y) {
            U t=0xca01f9ddu*y-0x4973f715u*hash(x,0x931e8875u);
            y=t^(t>>16);
        }
        h=0x8b51f9ddu;
        std::array<L,4> words{};
        for(unsigned i=0;i<8;++i)
            words[i/2]|=L(hash(pool[i%4],0x58f38dedu))<<(32*(i%2));
        return words;
    }
public:
    explicit PCG(U seed) {
        const auto a=expand(seed);
        increment=(((W(a[2])<<64)|a[3])<<1)|1;
        value=increment+((W(a[0])<<64)|a[1]);
        step();
    }
    std::array<L,4> state() const {return {L(value>>64),L(value),L(increment>>64),L(increment)};}
    void rotation(float* target) {
        bitgen_t gen{this,raw,unused,uniform,raw};
        auto norm=[&](){return random_standard_normal(&gen);};
        double x=norm(),y=norm(),z=norm(),w=norm();
        const auto len=std::sqrt(x*x+y*y+z*z+w*w);
        if(invalid || !(len>0.0))throw std::runtime_error("invalid rotation or random ABI");
        x/=len;y/=len;z/=len;w/=len;
        const auto a=x*x,b=y*y,c=z*z,d=w*w;
        // Unit quaternion (x,y,z,w), left multiplication, row-major.
        target[0]=float(a-b-c+d);target[1]=float(2*(x*y-z*w));target[2]=float(2*(x*z+y*w));
        target[3]=float(2*(x*y+z*w));target[4]=float(b-a-c+d);target[5]=float(2*(y*z-x*w));
        target[6]=float(2*(x*z-y*w));target[7]=float(2*(y*z+x*w));target[8]=float(c-a-b+d);
    }
};
} // namespace b78
