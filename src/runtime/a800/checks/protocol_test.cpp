#include "../native/core/model/shared/recycle.hpp"
#include <cassert>
#include <algorithm>
#include <iostream>
#include <limits>

int main(int argc,char **argv){
    using namespace recycle36;
    assert(argc==2 && options()==std::stoul(argv[1]));
    for(unsigned l=0;l<48;++l)for(unsigned d=0;d<2;++d){
        int64_t ids[16];
        order(l,d,ids);
        for(int i=0;i<16;++i)
            assert(bool(mask[l][d] & (1u<<ids[i]))==(i<std::popcount(mask[l][d])));
        std::sort(ids,ids+16);
        for(int i=0;i<16;++i)assert(ids[i]==i);
    }
    for(unsigned a=5;a<=10;++a)for(unsigned b=5;b<=10;++b){
        state={};
        unsigned events=0,count=0,shortened=0;
        for(unsigned target:{a,b}){
            state.begin();
            for(unsigned k=1;k<=rounds();++k){
                for(unsigned l=0;l<48;++l){
                    assert(iteration(events++)==k-1);
                    for(unsigned d=0;d<2;++d){
                        auto h=heads(l,d,k-1,rounds());
                        if(k==rounds()||!compress())assert(h==16);
                        count+=h;
                        shortened+=(h<16);
                    }
                }
                // One stable step is insufficient. The final pass may diverge again.
                double z=(k==target-2 || k==target-1)?0.02:0.021;
                state.check(k,0.02,z,mode51());
            }
            assert(rounds()==(adapt()?target:10));
        }
        unsigned n=adapt()?a+b:20;
        assert(events==n*48 && events==blocks() && state.completed==2);
        assert(count==(compress()?3072+(n-2)*1204:n*1536));
        assert(shortened==(compress()?77*(n-2):0));
    }
    state={};state.begin();
    bool failed=false;
    try{state.check(1,0,std::numeric_limits<double>::quiet_NaN(),mode51());}
    catch(const std::runtime_error&){failed=true;}
    assert(failed);
    std::cout<<"mode "<<options()<<" 36 depth pairs OK\n";
}
