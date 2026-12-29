#pragma once
#include "b114_plan.hpp"
namespace a105 {
using a84::Invocation;
using a84::U;
using a104::require;
inline const auto& bank(){
    static const std::array<ta50::Image,21> value{{
#include "a105_images.inc"
    }};
    return value;
}
inline const ta50::Image& image(unsigned i){
    if(i>=41 && i<=61 && i!=53)return ta50::image(i);
    for(auto& r:bank())if(r.index==i)return r;
    if(i==12 || i==109 || i==110){
        static const ta50::Image extra[]={
#include "b115_images.inc"
        };
        for(const auto& r:extra)if(r.index==i)return r;
    }
    throw std::invalid_argument("unknown auxiliary image");
}
struct Schedule {
    const unsigned n,depth;
    std::vector<Invocation> commands;
    unsigned template_end=0;
    explicit Schedule(unsigned tokens,unsigned rows):n(tokens),depth(rows){
        b114::Geo geo(n);
        require(depth>=1 && depth<=1280,"large sampled depth");
        const U x=1ull<<34,w=x*2,b=x*3,y=x*4,r=x*5,s=x*6;
        auto add=[&](Invocation v){
            auto& record=image(v.index);
            require(v.args.size()==record.slots.size() && v.threads==record.threads &&
                v.smem==record.shared,"inconsistent auxiliary image");
            commands.emplace_back(std::move(v));
        };
        const auto rows_plan=a104::plan(n,depth);
        add(rows_plan[1].invoke(x,w,b,y)); // z_cycle
        auto row=[&](unsigned c,bool flat,unsigned rows,bool ta=false){
            add(geo.row(c,flat,rows,x,w,b,y,ta));
        };
        row(512,false,geo.m);
        for(int i=0;i<2;++i){
            for(int j=0;j<4;++j)row(64,false,geo.m);
            geo.slices(geo.m,262144,[&](unsigned,unsigned count){row(64,true,count);});
        }
        row(64,false,geo.m);
        template_end=commands.size();
        for(unsigned l=0;l<4;++l){
            for(auto& row:rows_plan)if(row.image())add(row.invoke(x,w,b,y));
            for(unsigned dir=0;dir<2;++dir){
                add(geo.tm(0,{x,w,b,y}));
                add(geo.tm(1,{x,w,b,y}));
                add(geo.tm(0,{x,w,b,y}));
                add(geo.tm(2,{x,w,b,y}));
                add(geo.tm(3,{x,w,b,y,r,s}));
            }
            for(unsigned dir=0;dir<2;++dir){
                row(512,false,geo.m,true);
                if(geo.guarded()){
                    if(geo.tiled_msa())add(geo.tiled_pack(w,s));
                    geo.bands([&](unsigned first,unsigned count){
                        if(geo.tiled_msa() && first+count<n){
                            geo.paired(first,count,x,s,b+U(first)*n,r,add);
                            return;
                        }
                        add(geo.guarded_core(count,x,w,b+U(first)*n,y));
                        add(geo.guarded_gate(count,y,x,r));
                    });
                }else{
                    add(geo.pack(x,w));
                    geo.slices(n,geo.slab,[&](unsigned first,unsigned){add(geo.gate(first,x,w,b));});
                }
            }
            geo.slices(geo.m,524288,[&](unsigned,unsigned count){
                row(512,true,count);
                add(geo.swi(count,x,w,b));
            });
        }
    }
    void check(unsigned i,const Invocation& v)const{
        const auto& t=commands.at(i);
        auto& record=image(t.index);
        require(t.index==v.index && t.grid==v.grid && t.smem==v.smem &&
             t.threads==v.threads && v.args.size()==t.args.size(),"unexpected auxiliary operation");
        if(v.index==0){
            const auto& a=v.args;
            require(v==b114::Geo(n).tiled_pack(a[0],a[1]),"MSA bias tile");
        }else if(v.index==1){
            const auto& a=v.args;
            require(v==b114::Geo(n).tiled_core(t.args[27],a[0],a[3],a[4],a[5]),"MSA pairs");
        }else if(v.index==109 || v.index==110){
            const auto& a=v.args;
            require(v==b114::Geo(n).guarded_core(t.args[26],a[0],a[3],a[4],a[5]),"MSA guarded projection");
        }else if(v.index==12){
            const auto& a=v.args;
            require(a[1]>=3072 && v==b114::Geo(n).guarded_gate(t.args[3]/(n*512),a[0],a[1]-3072,a[2]),
                    "MSA guarded gate");
        }
        for(size_t k=0;k<t.args.size();++k){
            auto value=v.args[k];
            if(record.slots[k].bytes==4 || t.args[k]==0 || (v.index==61 && k==5))require(value==t.args[k],"auxiliary scalar");
            else require(value && !(value%16),"auxiliary alignment");
        }
    }
};

} // a105
