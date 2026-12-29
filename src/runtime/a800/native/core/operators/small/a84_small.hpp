#pragma once
// Inference-only small route. Device ownership, immutable weights, frozen member
// selection and stream policy belong to the enclosing session.
#include "a84_pt.hpp"
#include "a70_pair.hpp"
#include "b72.hpp"

namespace a84 {
using b66::T;
using b66::D;
using b66::Weights;
using b66::need;
using I=std::int64_t;

inline void dense(const T& x,const D& shape,at::ScalarType dtype,at::Device device) {
    need(x.defined() && x.device()==device && x.scalar_type()==dtype &&
         x.sizes().equals(shape) && x.is_contiguous() && !x.is_view() &&
         !x.requires_grad() && !x.is_conj() && !x.is_neg() && !x.is_inference() &&
         x.storage_offset()==0 && x.storage().nbytes()==x.nbytes() &&
         reinterpret_cast<U>(x.const_data_ptr())%16==0,"small tensor layout");
}

inline U ptr(const T& x){return reinterpret_cast<U>(x.const_data_ptr());}

// Same projection, contraction layouts and two separate BF16 residuals as
// the small Torch branch. Disable CUDA AMP since the source casts explicitly.
inline T triangles(const a70::Block& layer,const T& z,const a70::Trace& trace) {
    c10::impl::ExcludeDispatchKeyGuard disabled(c10::DispatchKey::AutocastCUDA);
    T x=z;
    for(bool incoming:{false,true}) {
        auto delta=layer.multiply(x,incoming);
        if(trace)trace(layer.plan.layer,incoming?"tm_in":"tm_out",delta);
        x=x+delta;
    }
    return x;
}

// Small APB uses native LN rather than the 3-D row kernel. Keep the caller's
// BF16 autocast around linear and SDPA; only LN excludes CUDA autocast.
template<class BlockLike> inline b66::Result suffix(const BlockLike& block,const T& s,const T& z) {
    const auto& p=block.plan;
    const auto& w=block.single;
    need(!p.device_z_row_kernel && w.size()==16 && z._version()==0,"small suffix");
    const std::string a="attention_pair_bias.",g=a+"attention.linear_",f="single_transition.";
    auto norm=[&](const T& t,const std::string& key) {
        return b72::detail::norm(t,w.at(key+".weight"),w.at(key+".bias"));
    };
    auto linear=[&](const T& t,const std::string& key) {
        return at::linear(t,w.at(key+".weight"));
    };
    auto attention=[&]{
        auto u=norm(s,a+"layernorm_a");
        auto bias=linear(norm(z,a+"layernorm_z"),a+"linear_nobias_z").permute({2,0,1});
        auto heads=[&](const T& x){return x.view({p.n,16,32}).transpose(0,1);};
        auto q=at::div(heads(at::linear(u,w.at(g+"q.weight"),w.at(g+"q.bias"))),std::sqrt(32.));
        auto k=heads(linear(u,g+"k"));
        auto v=heads(linear(u,g+"v"));
        for(const auto& t:{q,k,v})
            need(t.strides().equals(p.head_stride) && t.scalar_type()==at::kBFloat16,"QKV");
        need(bias.strides().equals(p.bias_stride) && bias.scalar_type()==at::kBFloat16,"pair bias");
        auto qf=q.to(at::kFloat),kf=k.to(at::kFloat),vf=v.to(at::kFloat),bf=bias.to(at::kFloat);
        auto value=at::scaled_dot_product_attention(qf,kf,vf,bf,0.0,false,1.0,false).to(at::kBFloat16);
        auto gate=at::sigmoid(linear(u,g+"g")).view({p.n,16,32});
        return linear((value.transpose(0,1)*gate).reshape(p.s),g+"o");
    };
    auto apb=attention(),mid=s+apb;
    auto ff=at::empty(p.s,s.options());
    auto y=norm(mid.reshape(p.s),f+"layernorm1");
    auto lhs=linear(y,f+"linear_no_bias_a");
    at::silu_(lhs);
    auto rhs=linear(y,f+"linear_no_bias_b");
    rhs.mul_(lhs);
    ff.narrow(0,0,p.n).copy_(linear(rhs,f+"linear_no_bias"));
    ff=ff.reshape(p.s);
    auto out=mid+ff;
    need(apb._version()==0 && mid._version()==0 && ff._version()==1 &&
         out._version()==0 && !out.is_alias_of(s),"small suffix residuals");
    return {apb,mid,ff,out,z};
}

class Block {
    a70::Block layer;
    T packed;
    const at::Device device;
    static constexpr auto bf=at::kBFloat16;
public:
    Block(a70::Block&& ready,int i,unsigned n,at::Device dev):
        layer(std::move(ready)),device(dev) {
        need(layer.plan.n==n && layer.plan.layer==i,"prepared block identity");
        small_size(n);
        need(!at::GradMode::is_enabled() && !c10::InferenceMode::is_enabled(),"small weight mode");
        // TA takes FP32. LN and linear consume the original BF16 values.
        for(auto& r:layer.plan.roles)dense(layer.single.at(r.suffix),r.shape,bf,dev);
        auto& w=layer.pair;
        unsigned tm=0,pt=0;
        for(auto& [key,t]:w){
            const bool attn=key.starts_with("tri_att_");
            need(t.device()==device && t.scalar_type()==(attn?at::kFloat:bf) &&
                 t.is_contiguous() && !t.requires_grad(),"pair weight");
            tm+=key.starts_with("tri_mul_");
            pt+=key.starts_with("pair_transition.");
        }
        c10::impl::ExcludeDispatchKeyGuard disable(c10::DispatchKey::AutocastCUDA);
        need(tm==20 && pt==5 && w.size()==41,"compact role counts");
        const std::string root="pair_transition.linear_no_bias";
        packed=at::stack({w.at(root+"_a.weight"),w.at(root+"_b.weight")},1).view({4096,512});
        need(packed.is_contiguous() && packed.nbytes()==4194304,"PT interleave");
        // The private PT operator now consumes only this interleaved copy.
        need(w.erase(root+"_a.weight")==1 && w.erase(root+"_b.weight")==1 &&
             w.size()==39,"exclusive PT weights");
        for(const std::string root: {"tri_mul_out.linear_", "tri_mul_in.linear_"})
            for(const auto role: {"a_g.weight","b_g.weight","a_p.weight","b_p.weight"})
                dense(w.at(root+role),{512,512},bf,dev);
    }
    template<class Backend>
    T transition(Backend& backend,const T& x)const {
        const auto& w=layer.pair;
        const I n=layer.plan.n,m=n*n;
        const std::string key="pair_transition.";
        const auto wo=w.at(key+"linear_no_bias.weight").to(bf);
        const auto g=w.at(key+"layernorm1.weight").to(bf);
        const auto b=w.at(key+"layernorm1.bias").to(bf);
        auto flat=x.view({m,512});
        auto dst=at::empty_like(flat);
        auto normalized=at::empty_like(flat);
        auto hidden=at::empty({m,2048},x.options());
        auto plan=plan_pt(n,ptr(x),ptr(g),ptr(b),ptr(normalized),ptr(packed),ptr(hidden));
        backend.project(plan,flat,g,b,normalized,packed,hidden);
        auto rows=dst.narrow(0,0,m);
        at::matmul_out(rows,hidden,wo.t());
        need(dst._version()==1,"PT write count");
        return dst.view(layer.plan.z);
    }
    template<class Backend>
    std::pair<T,T> run(Backend& backend,const T& s,const T& z,const a70::Trace& trace={})const {
        auto& p=layer.plan;
        need(!at::GradMode::is_enabled() && !c10::InferenceMode::is_enabled() &&
             at::autocast::is_autocast_enabled(device.type()) &&
             at::autocast::get_autocast_dtype(device.type())==bf,"small inference mode");
        dense(s,p.s,bf,device);dense(z,p.z,bf,device);
        need(!s.is_alias_of(z),"input alias");
        auto x=backend.tm19.run(layer,z,trace);
        auto ta=backend.attend(layer,x,trace);
        dense(ta,p.z,bf,device);
        need(!ta.is_alias_of(x) && !ta.is_alias_of(z),"TA ownership");
        auto delta=transition(backend,ta);
        auto out=ta+delta;
        auto r=suffix(layer,s,out);
        if(trace) {
            trace(p.layer,"pt",delta);trace(p.layer,"z",out);
            trace(p.layer,"apb",r.apb);trace(p.layer,"ff",r.ff);trace(p.layer,"s",r.out);
        }
        dense(out,p.z,bf,device);dense(r.out,p.s,bf,device);
        return {r.out,out};
    }
};
}
