#pragma once
#include <geometry.hpp>
#include "a105_tm.hpp"
#include "a104_msa.hpp"
#include "b103_template.hpp"
#include "b106.hpp"
#include "ta_launch.hpp"

namespace a105 {
inline const auto& bank(){
    static const std::array<ta50::Image,21> value{{
#include "a105_images.inc"
    }};
    return value;
}
inline const ta50::Image& image(unsigned i){
    if(auto* record=dense_images::lookup(i))return *record;
    if(i==110 || i==12)return b109::member(i);
    for(auto& r:bank())if(r.index==i)return r;
    throw std::invalid_argument("unknown auxiliary image");
}
struct Schedule {
    const unsigned n,depth;
    std::vector<Invocation> commands;
    explicit Schedule(unsigned tokens,unsigned rows):n(tokens),depth(rows){
        need(n>128 && (n<=512 || ode_request::bridge_pair(n)) && depth && depth<=1280,"auxiliary geometry");
        const U x=1ull<<34,w=x*2,b=x*3,y=x*4,r=x*5,s=x*6;
        auto add=[&](Invocation v){
            auto& record=image(v.index);
            need(v.args.size()==record.slots.size() && v.threads==record.threads &&
                v.smem==record.shared,"inconsistent auxiliary image");
            commands.emplace_back(std::move(v));
        };
        const auto rows_plan=a104::plan(n,depth);
        add(rows_plan[1].invoke(x,w,b,y)); // z_cycle
        for(unsigned i=0;i<12;i++)add(b103::plan(n,i,x,w,b,y,105));
        Shape tm(n);
        for(unsigned l=0;l<4;++l){
            for(auto& row:rows_plan)if(row.image())add(row.invoke(x,w,b,y));
            for(unsigned dir=0;dir<2;++dir){
                add(tm.call(0,{x,w,b,y}));
                add(tm.call(1,{x,w,b,y}));
                add(tm.call(2,{x,w,b,y}));
                add(tm.call(3,{x,w,b,y,r,s}));
            }
            for(unsigned dir=0;dir<2;++dir){
                add(b106::detail::norm(n,false,x,w,b,y));
                if(n%2){
                    add(b106::detail::guarded_core(n,x,w,b,y));
                    add(b106::detail::apply_gate(n,y,x,r));
                }else{
                    add(b106::detail::pack(n,x,w));
                    add(b106::detail::gate(n,x,w,b,y));
                }
            }
            add(b106::detail::norm(n,true,x,w,b,y));
            add(b106::detail::swi(n,x,w,b));
        }
    }
    void check(unsigned i,const Invocation& v)const{
        const auto& t=commands.at(i);
        auto& record=image(t.index);
        need(t.index==v.index && t.grid==v.grid && t.smem==v.smem &&
             t.threads==v.threads && v.args.size()==t.args.size(),"unexpected auxiliary operation");
        for(size_t k=0;k<t.args.size();++k){
            auto value=v.args[k];
            if(record.slots[k].bytes==4 || t.args[k]==0)need(value==t.args[k],"auxiliary scalar");
            else need(value && !(value%16),"auxiliary alignment");
        }
    }
};

// Driver launch is synchronous on the host, queued on a single device stream.
// A failed submission invalidates the trial. No retries or hidden alternate dispatch.
template<class Submit> struct Cycle {
    const Schedule& plan;
    Submit& launch;
    unsigned pos=0;
    T dummy_projection{};
    const Weights* immutable_source=nullptr;
    unsigned reused_projection=0;
    void issue(const Invocation& v){
        plan.check(pos,v);
        launch(v);
        ++pos;
    }
    T norm_z(const Weights& w,const T& z){
        need(!pos && z.is_cuda(),"start auxiliary cycle");
        const auto n=plan.n;
        dense(z,{n,n,512},z.device(),bf);
        auto g=Group{w,"layernorm_z_cycle.",z.device()};
        auto gamma=g.get("weight",{512}).to(bf),beta=g.get("bias",{512}).to(bf);
        auto dst=at::empty_like(z);
        issue(a104::Row{a104::Step::Pair,0,n*n,n,512}.invoke(ptr(z),ptr(gamma),ptr(beta),ptr(dst)));
        return dst;
    }
    T templates(const Weights& w,const Weights& f,const T& z){
        need(pos==1 && z.size(0)==plan.n,"template order");
        auto checked=[&](const Invocation& v){
            b103::validate(v,plan.n,pos-1,105);
            issue(v);
        };
        if(!immutable_source)immutable_source=&f;
        need(immutable_source==&f,"template seed boundary");
        if(dummy_projection.defined())++reused_projection;
        return b103::templates(w,f,z,dummy_projection,checked,105);
    }
    T msa(const Weights& w,T m,T z){
        need(pos==13 && z.size(0)==plan.n && m.size(0)==plan.depth,"MSA order");
        auto emit=[&](const Invocation& v){issue(v);};
        for(unsigned i=0;i<4;++i){
            Group block{w,"msa_module.blocks."+std::to_string(i)+".",z.device()};
            std::tie(m,z)=a104::msa(block,m,z,emit);
            auto pair=block.sub("pair_stack");
            z=both(pair,z,emit);
            Weights local;
            for(auto it=w.lower_bound(pair.p);it!=w.end() && it->first.starts_with(pair.p);++it){
                auto key=it->first.substr(pair.p.size());
                if(!key.starts_with("tri_mul_"))local.emplace(key,it->second);
            }
            need(local.size()==21,"MSA suffix roles");
            z=b106::run(local,z,emit);
        }
        need(pos==plan.commands.size(),"auxiliary cycle incomplete");
        return z;
    }
};
} // a105
