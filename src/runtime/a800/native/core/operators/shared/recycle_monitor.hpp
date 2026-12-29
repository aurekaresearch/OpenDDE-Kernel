#pragma once
#include "recycle.hpp"
#include <ATen/ATen.h>
#include <cstdio>

namespace recycle36 {
// A fresh monitor belongs to exactly one seed. Preserve the final full pass
// after two stable measurements and consume all skipped MSA draws.
class Monitor {
    at::Tensor previous_s, previous_z;
public:
    Monitor() {
        if(options())state.begin();
    }
    void observe(unsigned k,const at::Tensor& s,const at::Tensor& z) {
        if(!options())return;
        double ds=0,dz=0;
        if(adapt() && k>=2){
            const auto n=z.size(0),stride=(n+63)/64;
            auto normalized=[](const at::Tensor& x){
                return at::layer_norm(x.to(at::kFloat),{x.size(-1)},{},{},1e-5);
            };
            auto sn=normalized(s);
            auto zn=normalized(z.slice(0,0,n,stride).slice(1,0,n,stride));
            if(k>=3){
                auto drift=at::stack({(sn-previous_s).square().mean(),(zn-previous_z).square().mean()}).cpu();
                ds=drift[0].item<double>();
                dz=drift[1].item<double>();
            }
            previous_s=std::move(sn);
            previous_z=std::move(zn);
        }
        state.check(k,ds,dz,mode51());
        std::fprintf(stdout,"DRIFT375 %u %u %.17g %.17g %u\n",state.calls,k,ds,dz,rounds());
    }
    template<class Pool> void finish(Pool& pool) const {
        for(unsigned k=rounds();k<10;++k)(void)pool.draw();
    }
};
}
