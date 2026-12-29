#include "arena.hpp"
#include <algorithm>
#include <limits>
#include <map>
#include <stdexcept>
#include <tuple>
namespace arena {
using namespace std;
static void need(bool ok,const char* why){if(!ok)throw invalid_argument(why);}
static U plus_checked(U x,U y){
    need(x<=numeric_limits<U>::max()-y,"arena overflow");
    return x+y;
}
static U aligned(U n){return plus_checked(n,255)&~U(255);}
struct Item {const b48::Buffer* b;U bytes;U pos;};
static bool concurrent(const Item& a,const Item& b){
    return a.b->last>=b.b->first && b.b->last>=a.b->first;
}
// Place in the lowest address hole disjoint from every simultaneously
// live tensor. Each op owns both endpoints until the op has completed.
static Layout place(vector<Item> items,bool wrap,size_t fixed=0){
    Layout l;
    vector<pair<U,U>> busy;
    for(size_t i=0;i<items.size();++i){
        auto& x=items[i];busy.clear();
        for(size_t j=0;i>=fixed && j<i;++j){
            auto& y=items[j];
            // At the block boundary the final two PT reads and the next
            // first TM write are live simultaneously on the same physical arena.
            auto seam=[](const Item& a,const Item& b){
                return a.b->id=="tm.out.xin" &&
                    (b.b->id=="ta.end.res" || b.b->id=="pt.update");
            };
            if(concurrent(x,y) || (wrap && (seam(x,y) || seam(y,x))))
                busy.emplace_back(y.pos,plus_checked(y.pos,y.bytes));
        }
        sort(busy.begin(),busy.end());
        for(auto [start,end]:busy){
            if(plus_checked(x.pos,x.bytes)<=start)break;
            x.pos=max(x.pos,end);
        }
        l.bytes=max(l.bytes,plus_checked(x.pos,x.bytes));
        l.relative.push_back({x.b->id,x.pos,x.bytes});
    }
    return l;
}
static Layout allocate(const b48::Plan& p,const b48::Route& r,vector<b48::Region>* early){
    b48::validate(p,r);
    vector<Item> items;
    vector<U> spans(p.ops.size());
    int last=-1;
    const auto add=find_if(p.ops.begin(),p.ops.end(),[](auto& op){return op.label=="pt.add";});
    for(auto& b:p.buffers)if(b.source=="temp"){
        U bytes=aligned(b.bytes);
        // The fresh result plane is not exposed until the final residual.
        // These whole buffers are disjoint in inclusive operator time. In
        // particular, skip both the transition update and its input.
        if(early && (b.id=="tm.out.res" || b.id=="ta.start.normalized" ||
                     b.id=="ta.start.gated" || b.id=="ta.end.normalized" ||
                     b.id=="ta.end.gated" ||
                     (b.id.starts_with("pt.") && b.id.ends_with(".normalized")))){
            need(b.first>last && add!=p.ops.end() && b.last<add-p.ops.begin() &&
                 bytes<=p.n*p.n*1024,"invalid private output use");
            last=b.last;
            early->push_back({b.id,0,bytes});
            continue;
        }
        items.push_back({&b,bytes,0});
        for(int i=b.first;i<=b.last;++i)spans.at(i)=plus_checked(spans.at(i),bytes);
    }
    const U peak=*max_element(spans.begin(),spans.end());
    auto search=[&](bool wrap){
    Layout best=place(items,wrap);
    auto trial=[&](auto key){
        if(best.bytes==peak)return;
        sort(items.begin(),items.end(),[&](const Item& a,const Item& b){
            if(key(a)!=key(b))return key(a)<key(b);
            return a.b->id<b.b->id;
        });
        auto attempt=place(items,wrap);
        if(attempt.bytes<best.bytes)best=std::move(attempt);
    };
    trial([](Item a){return tuple{~a.bytes,a.b->first};});
    trial([](Item a){return tuple{~a.bytes,-a.b->last};});
    trial([](Item a){return tuple{a.b->first,~a.bytes};});
    trial([](Item a){return tuple{-a.b->last,~a.bytes};});
    trial([](Item a){return tuple{a.b->first-a.b->last,~a.bytes};});
    // Equal-sized planes can straddle a producer/consumer boundary and
    // fragment both following phases. Try each one as the lowest slot.
    // This runs during plan construction only, never inside a forward call.
    for(const auto& b:p.buffers){
        if(best.bytes==peak)break;
        if(b.source!="temp" || aligned(b.bytes)<peak/8)continue;
        trial([&](Item a){return tuple{a.b!=&b,~a.bytes,a.b->first};});
        trial([&](Item a){return tuple{a.b!=&b,~a.bytes,-a.b->last};});
    }
    need(best.bytes>=peak,"overlap");
    return best;
    };
    const auto initial=items;
    auto best=search(false);
    items=initial;
    auto fused=search(true);
    const bool relocate=fused.bytes>best.bytes;
    if(!relocate)best=std::move(fused);
    // Keep the whole single-block placement if the cyclic search costs
    // more. Repack only the four private temporaries of the first product
    // against fixed intervals, including the two residual reads at wrap.
    if(relocate){
        auto trial=initial;
        auto tail=stable_partition(trial.begin(),trial.end(),[](const Item& x){
            return !x.b->id.starts_with("tm.out.") || x.b->id=="tm.out.res";
        });
        need(trial.end()-tail==4,"first product scratch count");
        for(auto i=trial.begin();i!=tail;++i){
            auto loc=find_if(best.relative.begin(),best.relative.end(),
                             [&](auto& r){return r.base==i->b->id;});
            need(loc!=best.relative.end(),"unmapped scratch");
            i->pos=loc->address;
        }
        auto order=[](const Item& a,const Item& b){return a.b->id<b.b->id;};
        sort(tail,trial.end(),order);
        do{
            auto repaired=place(trial,true,size_t(tail-trial.begin()));
            if(repaired.bytes<=best.bytes){best=std::move(repaired);break;}
        }while(next_permutation(tail,trial.end(),order));
    }
    best.peak_live=peak;
    return best;
}
Layout plan(const b48::Plan& p,const b48::Route& r){return allocate(p,r,nullptr);}
Layout private_result(const b48::Plan& p,const b48::Route& r){
    // The extra trailing plane here is virtual. Resolve against a fully
    // disjoint map first, then relocate just this suffix to a caller-owned
    // fresh destination AFTER confirming the whole lifetime constraint.
    vector<b48::Region> early;
    auto layout=allocate(p,r,&early);
    need(early.size()==5+(p.n*p.n+r.pt_rows-1)/r.pt_rows,"early use count");
    for(auto& q:early){
        q.address=layout.bytes;
        layout.relative.push_back(q);
    }
    layout.bytes=plus_checked(layout.bytes,p.n*p.n*1024);
    return layout;
}
vector<b48::Region> bind(const b48::Plan& p,const b48::Route& r,const Layout& l,
                         U base,U bytes,const vector<b48::Region>& external){
    need(base && base%256==0 && l.bytes<=bytes,"scratch range");
    auto end=plus_checked(base,bytes);
    map<string,const b48::Buffer*> registry;
    for(auto& b:p.buffers)registry.emplace(b.id,&b);
    auto out=external;
    for(auto& x:external){
        need(registry.at(x.base)->source!="temp","external temporary");
        need(x.address>=end || plus_checked(x.address,x.capacity)<=base,"external in scratch");
    }
    for(auto& q:l.relative){
        const auto* b=registry.at(q.base);
        need(b->source=="temp" && q.capacity==aligned(b->bytes) && q.address%256==0
             && plus_checked(q.address,q.capacity)<=l.bytes,"wrong interval");
        out.push_back({q.base,plus_checked(base,q.address),q.capacity});
    }
    (void)b48::addresses(p,r,out);
    return out;
}
}
