#pragma once
#include "a105_tm.hpp"
#include "a104_msa.hpp"
#include "b103_template.hpp"
#include "b106.hpp"
#include "ta_launch.hpp"

#include "b114_schedule.hpp"
namespace a105 {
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
            issue(v);
        };
        if(!immutable_source)immutable_source=&f;
        need(immutable_source==&f,"template seed boundary");
        if(dummy_projection.defined())++reused_projection;
        return b103::templates(w,f,z,dummy_projection,checked);
    }
    T msa(const Weights& w,T m,T z){
        need(pos==plan.template_end && z.size(0)==plan.n && m.size(0)==plan.depth,"MSA order");
        auto emit=[&](const Invocation& v){issue(v);};
        for(unsigned i=0;i<4;++i){
            Group block{w,"msa_module.blocks."+std::to_string(i)+".",z.device()};
            std::tie(m,z)=a104::msa(block,m,z,emit);
            auto pair=block.sub("pair_stack");
            z=both(pair,std::move(z),emit,i);
            Weights local;
            for(auto it=w.lower_bound(pair.p);it!=w.end() && it->first.starts_with(pair.p);++it){
                auto key=it->first.substr(pair.p.size());
                if(!key.starts_with("tri_mul_"))local.emplace(key,it->second);
            }
            need(local.size()==21,"MSA suffix roles");
            z=b106::run(local,std::move(z),emit,i);
        }
        need(pos==plan.commands.size(),"auxiliary cycle incomplete");
        return z;
    }
};
} // a105
