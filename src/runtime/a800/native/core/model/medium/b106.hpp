#pragma once
#include <geometry.hpp>
// MSA post-TM only. Requires current P1 full-row head-write=reverse,
// implicit mask, no external bias, one qualified SM80 stream and no capture.
// Derivation: A39 CAP24, B88, project p1_ta_r2_gate and p1_pt_group.
#include <b88_aux.hpp>
#include "b109_bind.hpp"

namespace b106 {
using b66::T;
using b66::Weights;
using b66::D;
using b66::need;
using a84::Invocation;
using a84::U;
using I=int64_t;
using Seq=std::array<unsigned,8>;

inline Seq sequence(I n){
    // No forced full rows: only geometry admitted for this dense bridge.
    // The *caller* must establish the actual device, selector and memory admission.
    need(n>0 && (n<=512 || ode_request::bridge_pair(n)) && n*n*1024>(16<<20),
         "MSA full rows, single flat PT");
    const bool aligned=(n*n)%16==0;
    if(n%16==0)return {51,115,116,51,115,116,9,2};
    unsigned ta=aligned?7:18;
    if(n%2)return {ta,110,12,ta,110,12,19,53};
    return {ta,0,1,ta,0,1,aligned?9u:19u,aligned?2u:53u};
}
namespace detail {
using b88::detail::bf;
using b88::detail::ptr;
using b88::detail::dense;
using b88::detail::Exclude;
using b88::detail::Group;

inline void separate(std::initializer_list<std::pair<U,U>> spans){
    for(auto it=spans.begin();it!=spans.end();++it){
        const auto [a,len]=*it;
        need(a && a%16==0 && len && a<=UINT64_MAX-len,"MSA operand range");
        for(auto prior=spans.begin();prior!=it;++prior)
            need(a+len<=prior->first || prior->first+prior->second<=a,"MSA overlap");
    }
}
inline Invocation norm(unsigned n,bool flat,U x,U w,U b,U y){
    auto id=sequence(n)[flat?6:0];
    const U m=U(n)*n, width=flat?1024:2048;
    separate({{x,m*1024},{w,width},{b,width},{y,m*1024}});
    return {id,64,flat?64u:2048u,{unsigned((m+7)/8),1,1},
        {x,w,b,y,y,m,flat?m:n,512,std::bit_cast<unsigned>(1.e-5f),flat?0:n*512,512,512,0,0}};
}
// #1 removes the predicate on both rows. For an unpaired final row
// use the masked R2 launch (#110) and then the original BF16 gate (#12).
// The bias is head-major, contiguous, unpadded. All rows are real.
inline Invocation guarded_core(unsigned n,U q,U bias,U mask,U raw){
    need(n>128 && n<=724 && n%2==1,"guarded row domain");
    const U r=U(n)*n,s=U(n)*2048;
    separate({{q,r*4096},{bias,r*32},{mask,r},{raw,r*1024}});
    return {110,128,49152,{(n+63)/64,16,(n+1)/2},
        {q,q+1024,q+2048,bias,mask,raw,raw,n,s,32,2048,s,32,2048,s,32,2048,
         r,n,n,n*512,32,512,0,0,0x3e8293eeu,n,0,0}};
}
inline Invocation apply_gate(unsigned n,U raw,U q,U dst){
    need(n>128 && n<=724 && n%2==1,"guarded gate domain");
    const U r=U(n)*n;
    separate({{raw,r*1024},{q,r*4096},{dst,r*1024}});
    return {12,128,0,{unsigned((r+1)/2),1,1},
        {raw,q+3072,dst,r*512,512,2048,512,0,0}};
}
inline Invocation pack(unsigned n,U bias,U tiled){
    need(n%2==0,"uniform packing requires paired rows");
    const unsigned k=(n+63)/64;
    separate({{bias,U(n)*n*32},{tiled,U(k)*k*4096*32}});
    return {sequence(n)[1],128,0,{k,k,16},{bias,tiled,n,k,0,0}};
}
inline Invocation gate(unsigned n,U q,U tiled,U mask,U out){
    need(n%2==0,"uniform gate requires paired rows");
    const unsigned k=(n+63)/64;
    const U m=U(n)*n,r=U(n)*2048,pitch=k*64;
    separate({{q,m*4096},{tiled,pitch*pitch*32},{mask,m},{out,m*1024}});
    // sb_k=1 is constexpr here (NOT sb_h like B88); G is the fourth view.
    return {sequence(n)[2],128,57344,{k,n*2,4},
        {q,q+1024,q+2048,tiled,mask,out,out,n,q+3072,
         r,32,2048,r,32,2048,r,32,2048,pitch*pitch,pitch,n,
         n*512,32,512,0,0,0x3e8293eeu,n,0,0}};
}
inline Invocation swi(unsigned n,U x,U ab,U h){
    const unsigned id=sequence(n)[7];
    const U m=U(n)*n;
    separate({{x,m*1024},{ab,4096*1024},{h,m*4096}});
    return {id,128,65536,{128,unsigned((m+511)/512),1},{x,ab,h,m,0,0}};
}
} // detail

inline void validate(const Invocation& v,unsigned n,unsigned ordinal){
    const auto ids=sequence(n);
    const auto& a=v.args;
    need(ordinal<ids.size() && v.index==ids[ordinal],"MSA command order");
    if(v.index==110)
        need(a.size()==29 && v==detail::guarded_core(n,a[0],a[3],a[4],a[5]),"MSA masked core");
    else if(v.index==12)
        need(a.size()==9 && a[1]>=3072 && v==detail::apply_gate(n,a[0],a[1]-3072,a[2]),"MSA gate");
    else if(ordinal==1 || ordinal==4)
        need(a.size()==6 && v==detail::pack(n,a[0],a[1]),"MSA tile pack");
    else if(ordinal==2 || ordinal==5)
        need(a.size()==30 && v==detail::gate(n,a[0],a[3],a[4],a[5]),"MSA uniform gate");
    else if(ordinal==7)
        need(a.size()==6 && v==detail::swi(n,a[0],a[1],a[2]),"MSA PT");
    else need(a.size()==14 && v==detail::norm(n,ordinal==6,a[0],a[1],a[2],a[3]),"MSA norm");
}

namespace detail {
template<class Issue> struct Steps {
    Issue& launch;
    unsigned n;
    unsigned pos=0;
    void issue(const Invocation& v){
        static_assert(std::is_same_v<std::invoke_result_t<Issue&,const Invocation&>,void>);
        validate(v,n,pos);
        launch(v);
        ++pos;
    }
    T row(const Group& g,const T& x,bool flat){
        dense(x,flat?D{I(n)*n,512}:D{n,n,512},g.dev,bf);
        const auto& gamma=g.get("weight",{512});
        const auto& beta=g.get("bias",{512});
        // The projected TA path supplies FP32 affine; OpenFold PT rounds both.
        auto w=flat?gamma.to(bf):gamma;
        auto b=flat?beta.to(bf):beta;
        auto out=at::empty_like(x);
        issue(norm(n,flat,ptr(x),ptr(w),ptr(b),ptr(out)));
        return out;
    }
    T attention(const Group& g,const T& x){
        auto mask=at::ones({n,n},x.options().dtype(at::kBool));
        const I m=I(n)*n,pitch=((n+63)/64)*64;
        auto output=[&](){
            auto packed=at::cat({g.get("mha.linear_q.weight",{512,512}),g.get("mha.linear_k.weight",{512,512}),
                                 g.get("mha.linear_v.weight",{512,512}),g.get("mha.linear_g.weight",{512,512})},0);
            auto y=row(g.sub("layer_norm"),x,false);
            auto bias=[&](){
                Exclude disable(x);
                return at::mm(g.get("linear.weight",{16,512}).to(bf),y.view({m,512}).t()).view({16,n,n});
            }();
            auto qkvg=at::linear(y,packed);
            y.reset();
            dense(bias,{16,n,n},g.dev,bf);
            dense(qkvg,{n,n,2048},g.dev,bf);
            auto out=at::empty_like(x);
            if(n%2){
                auto raw=at::empty_like(x);
                issue(guarded_core(n,ptr(qkvg),ptr(bias),ptr(mask.view(at::kByte)),ptr(raw)));
                issue(apply_gate(n,ptr(raw),ptr(qkvg),ptr(out)));
                return out;
            }
            auto tiles=at::empty({16,pitch,pitch},x.options());
            issue(pack(n,ptr(bias),ptr(tiles)));
            issue(gate(n,ptr(qkvg),ptr(tiles),ptr(mask.view(at::kByte)),ptr(out)));
            return out; // #1 has already gated; release all other views before O
        }();
        return g.linear(output,"mha.linear_o",512);
    }
    T transition(const Group& g,const T& z){
        const I m=I(n)*n;
        auto ab=at::stack({g.get("linear_no_bias_a.weight",{2048,512}).to(bf),
                           g.get("linear_no_bias_b.weight",{2048,512}).to(bf)},1).view({4096,512});
        auto dst=at::empty({m,512},z.options());
        auto wo=g.get("linear_no_bias.weight",{512,2048}).to(bf);
        auto y=row(g.sub("layernorm1"),z.view({m,512}),true);
        auto h=at::empty({m,2048},z.options());
        issue(swi(n,ptr(y),ptr(ab),ptr(h)));
        y.reset();
        auto slice=dst.narrow(0,0,m);
        at::matmul_out(slice,h,wo.t());
        need(dst._version()==1,"MSA PT version");
        return dst.view_as(z);
    }
    T execute(const Weights& w,T z){
        Group local{w,"",z.device()};
        for(auto name:{"tri_att_start","tri_att_end"}){
            auto delta=attention(local.sub(name),z);
            z=(z+delta).transpose(0,1).contiguous();
        }
        auto out=z+transition(local.sub("pair_transition"),z);
        dense(out,{n,n,512},local.dev,bf);
        need(pos==8 && !out._version(),"MSA completion");
        return out;
    }
};
} // detail

template<class Issue> T run(const Weights& w,const T& z,Issue&& issue){
    need(z.defined() && z.dim()==3 && z.device()==at::Device(at::kCUDA,0) &&
         !at::GradMode::is_enabled() && !c10::InferenceMode::is_enabled() &&
         at::autocast::is_autocast_enabled(at::kCUDA) &&
         at::autocast::get_autocast_dtype(at::kCUDA)==detail::bf,"MSA P1 CUDA context");
    const I n=z.size(0);
    sequence(n);
    detail::dense(z,{n,n,512},z.device(),detail::bf);
    return detail::Steps<Issue>{issue,unsigned(n)}.execute(w,z);
}
} // b106
