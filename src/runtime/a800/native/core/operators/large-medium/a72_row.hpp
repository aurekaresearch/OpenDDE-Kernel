#pragma once
// Exact APB row-LN launch, for the *dense 3-D* output of the pair program.
#include "b47.hpp"
#include <array>
#include <bit>
#include <fstream>
#include <limits>
#include <stdexcept>
#include <utility>

namespace a72 {
using U=uint64_t;
inline void require(bool ok,const char* why){if(!ok)throw std::invalid_argument(why);}

struct Row {
    unsigned n;
    unsigned index;
    size_t bytes;
    const char* digest;
    static constexpr std::array<unsigned,14> offsets={0,8,16,24,32,40,44,48,52,56,60,64,72,80};
    static constexpr unsigned threads=64,shared=64;
    unsigned grid() const {return (n*n+7)/8;}
    static Row make(unsigned n){
        require(n>128 && n<=INT32_MAX/512/n,"row geometry");
        if(n%16==0)return {n,9,64944,"82bc4585fafd3385658ddd0baee86033521feb9b778010c270d503bb26862c7d"};
        if(n*n%16==0)return {n,32,73136,"024eeffa88910fd65a89a092754a1e20784051dea7183404f88fb11219208f1b"};
        return {n,19,74032,"5fdd27069b19934d95fd5dc3eab706e0e1a46bc59078dbd22fe1c715e4170d58"};
    }
    std::string image(const std::string& path) const {
        std::ifstream f(path+"/ta_"+std::to_string(index)+".cubin",std::ios::binary);
        std::string data(bytes,0);
        require(f.read(data.data(),bytes) && f.peek()==std::char_traits<char>::eof() &&
                b47::digest_bytes(data)==digest,"row image");
        return data;
    }
    std::array<U,14> params(U z,U gamma,U beta,U scratch)const{
        static_assert(std::endian::native==std::endian::little);
        const U plane=U(n)*n*1024;
        std::array<U,4> addr{z,gamma,beta,scratch},sizes{plane,1024,1024,plane};
        for(size_t i=0;i<addr.size();++i){
            require(addr[i] && !(addr[i]%16) &&
                    addr[i]<=std::numeric_limits<U>::max()-sizes[i],"row range");
            for(size_t j=0;j<i;++j)
                require(addr[i]+sizes[i]<=addr[j] || addr[j]+sizes[j]<=addr[i],"row alias");
        }
        // BF16 w,b. Scales alias output with OUT_FP8=false.
        // Two ABI scratch pointers must be supplied, both null.
        return {z,gamma,beta,scratch,scratch,n*n,n,512,std::bit_cast<unsigned>(1.e-5f),
                n*512,512,512,0,0};
    }
};
}
