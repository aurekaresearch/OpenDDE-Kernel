#include "night.hpp"
#include "pair_session.hpp"
#include <array>
#include <bit>
#include <cstring>
#include <limits>
#include <stdexcept>
namespace pair53 {
using namespace std;
namespace {
static_assert(endian::native==endian::little);
void need(bool b,const char* what){if(!b)throw invalid_argument(what);}
U aligned(U x){return (x+255)/256*256;}
}
Session::Session(const b47::Directory& ck,unsigned n,unsigned layer,unsigned compression):
    p(b48::make(n,layer,route())),layout(arena::plan(p,route())){
    need(compression==0,"full-width weights only");
    auto items=b48::bind_weights(p,route(),ck.prepare(layer,b47::Layout::ordinary37));
    U bytes=0;
    for(auto& a:items){
        U size=a.source.size*(a.widen_f32?2:1);
        slots.push_back({a.id,bytes,size});
        bytes+=aligned(size);
    }
    need(slots.size()==44 && bytes<=(64ull<<20),"unexpected weight extent");
    data.resize(bytes);
    for(size_t i=0;i<items.size();++i){
        auto& a=items[i];
        auto src=a.source.data.get();
        auto dst=data.data()+slots[i].address;
        if(!a.widen_f32){
            memcpy(dst,src,a.source.size);
            continue;
        }
        // Expand exact BF16 bits into the high half of a little-endian
        // float. No floating-point instruction, FTZ or rounding policy.
        night::widen(dst,src,a.source.size);
    }
}
vector<b48::Region> Session::bind(const Inputs& args)const{
    const U row=p.n*1024,plane=row*p.n;
    const array<Range,5> all{args.weights,args.workspace,args.s,args.z,args.result};
    const array<U,5> sizes{data.size(),workspace_bytes(),row,plane,plane};
    for(size_t i=0;i<all.size();++i){
        auto a=all[i];
        need(a.ptr && !(a.ptr%(i<2?256:16)) && a.bytes==sizes[i] &&
             a.ptr<=numeric_limits<U>::max()-a.bytes,"bad buffer");
        for(size_t j=0;j<i;++j){
            auto b=all[j];
            need(a.ptr+a.bytes<=b.ptr || b.ptr+b.bytes<=a.ptr,"overlapping storage");
        }
    }
    auto regions=slots;
    for(auto& w:regions)w.address+=args.weights.ptr;
    regions.push_back({"s.in",args.s.ptr,row});
    regions.push_back({"z.in",args.z.ptr,plane});
    regions.push_back({"z.out",args.result.ptr,plane});
    // The canonical B48 plan requires s.out. The pair path never writes
    // or exports it. Reserve one disjoint row here to validate that plan.
    regions.push_back({"s.out",args.workspace.ptr+layout.bytes,row});
    return arena::bind(p,route(),layout,args.workspace.ptr,layout.bytes,regions);
}
}
