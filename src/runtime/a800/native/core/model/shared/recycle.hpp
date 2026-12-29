#pragma once
#include <cstdint>
#include <initializer_list>
#include <bit>
#include <cmath>
#include <cstdlib>
#include <stdexcept>
#include <string_view>
namespace recycle36 {
inline void check375(bool ok) { if(!ok)throw std::runtime_error("invalid optional recycle state"); }
inline unsigned options(){
    static const unsigned choice=[](){
        const char* v=std::getenv("ODE_OPTIONS375");
        if(!v)return 0u;
        check375(v[0]>='1' && v[0]<='3' && !v[1]);
        return unsigned(v[0]-'0');
    }();
    return choice;
}
inline bool compress(){return (options()&1)!=0;}
inline bool adapt(){return (options()&2)!=0;}
enum class Mode { control, adapt };
inline Mode mode51(){return adapt()?Mode::adapt:Mode::control;}
struct Protocol {
    unsigned depth[2]={10,10}, calls=0, count=0, completed=0;
    bool stable=false;
    void begin(){
        check375(calls==completed && calls<2);
        ++calls; count=0; stable=false;
    }
    unsigned current()const{return depth[calls==2];}
    void check(unsigned k,double a,double b,Mode mode){
        check375(calls==completed+1 && ++count==k && k<=current() &&
                 std::isfinite(a) && std::isfinite(b) && a>=0 && b>=0);
        const bool ok=k>=3 && a<=0.02 && b<=0.02;
        if(mode==Mode::adapt && stable && ok && k<current())depth[calls-1]=k+1;
        stable=ok;
        if(k==current())++completed;
    }
};
inline thread_local Protocol state;
inline unsigned rounds(){return state.current();}
inline unsigned blocks(){return 48*(state.depth[0]+state.depth[1]);}
inline unsigned first(){return 48*state.depth[0];}
inline unsigned iteration(unsigned blocks_done){
    return (blocks_done<first()?blocks_done:blocks_done-first())/48;
}
inline constexpr unsigned mask[48][2]={
    {0xe9ef,0xd3fe}, // 0
    {0xdff1,0xfdd5}, // 1
    {0xfadd,0x7f2f}, // 2
    {0xbeed,0xdb6f}, // 3
    {0xfd6d,0x7f9d}, // 4
    {0xedde,0xfed5}, // 5
    {0x7bfa,0xebee}, // 6
    {0xfb73,0xaa8d}, // 7
    {0xddfc,0xdfae}, // 8
    {0xee7e,0xbe6f}, // 9
    {0xbddd,0xcaff}, // 10
    {0x5d7f,0x05ee}, // 11
    {0xfe5e,0x9fde}, // 12
    {0xff78,0xc917}, // 13
    {0xf33f,0x3f7d}, // 14
    {0x57bf,0x615e}, // 15
    {0x2ffd,0x44d7}, // 16
    {0xffb1,0x37df}, // 17
    {0x7fe6,0xf8a4}, // 18
    {0xdcef,0xa7f7}, // 19
    {0xafdd,0xf377}, // 20
    {0xddf9,0xcffc}, // 21
    {0xffff,0xf776}, // 22
    {0xffff,0xfeb3}, // 23
    {0xffff,0xfcd7}, // 24
    {0xfdcd,0xbded}, // 25
    {0x77db,0xcfbe}, // 26
    {0xebf6,0xefb5}, // 27
    {0xffff,0x7f3d}, // 28
    {0xefce,0xdf2f}, // 29
    {0x7aef,0xf577}, // 30
    {0xebbd,0xfdd9}, // 31
    {0xdfea,0xff9c}, // 32
    {0xd7be,0x9bfe}, // 33
    {0xedaf,0xfe2f}, // 34
    {0xffff,0xbbcf}, // 35
    {0xffff,0xff95}, // 36
    {0xffff,0xffff}, // 37
    {0xffff,0xdfd9}, // 38
    {0xffff,0x3fed}, // 39
    {0xffff,0xefa7}, // 40
    {0xffff,0xe5fd}, // 41
    {0xffff,0xcf3f}, // 42
    {0xffff,0xfb37}, // 43
    {0xffff,0xffff}, // 44
    {0xffff,0xe5f7}, // 45
    {0xffff,0xffff}, // 46
    {0x2fbf,0x37fe}, // 47

};
inline unsigned heads(unsigned layer,unsigned d,unsigned r,unsigned cap){
    check375(layer<48 && d<2 && r<cap && cap<=10);
    if(!compress() || r+1==cap)return 16;
    unsigned width=std::popcount(mask[layer][d]);
    check375(width==8 || width==12 || width==16);
    return width;
}
inline void order(unsigned layer,unsigned d,int64_t* ids){
    check375(layer<48 && d<2);
    unsigned p=0;
    for(unsigned kept:{1u,0u})for(unsigned h=0;h<16;++h)
        if(((mask[layer][d]>>h)&1u)==kept)ids[p++]=h;
    check375(p==16);
}
}
