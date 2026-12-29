#include "geometry.hpp"
#pragma once
// A39 SM80, B=5 M=ode_request::active().m, 24 self-attention blocks. No cross attention, no
// checkpoint/training/hooks. Caller owns the immutable deployment and stream.
#include <b66_single.hpp>
#include <ATen/SDPBackend.h>
#include <ATen/ops/_fused_sdp_choice.h>
#include <c10/core/impl/LocalDispatchKeySet.h>
#include "b94_images.hpp"
#include <memory>

namespace b94 {
using b66::T;
using b66::Weights;
using b66::D;
using b66::need;
using K=std::string;
using I=int64_t;
constexpr auto bf=at::kBFloat16, fp=at::kFloat;
namespace detail {
inline void policy(at::Device d) {
    need((d==at::Device(at::kCUDA,0)||d.is_cpu()) && !at::GradMode::is_enabled()
         && !c10::InferenceMode::is_enabled() && at::autocast::is_autocast_enabled(d.type())
         && at::autocast::get_autocast_dtype(d.type())==bf,"B94 BF16 eager/captured");
}
inline void check(const T& v,at::Device d,const D& shape,at::ScalarType dt){
    need(v.defined() && v.layout()==at::kStrided && v.device()==d && v.is_contiguous() &&
         v.scalar_type()==dt && v.sizes().equals(shape) && !v.is_inference() &&
         !v.requires_grad() && !v.is_neg() && !v.is_conj(),"B94 tensor");
}
struct NoAmp {
    c10::impl::ExcludeDispatchKeyGuard off;
    explicit NoAmp(at::Device d):off(d.is_cuda()?c10::DispatchKey::AutocastCUDA:c10::DispatchKey::AutocastCPU){}
};
struct Stamp {
    T t;
    uint32_t version;
    const void* ptr;
    explicit Stamp(const T& x):t(x),version(x._version()),ptr(x.const_data_ptr()){}
    void valid()const{
        need(t._version()==version && ptr==t.const_data_ptr() && !t.requires_grad(),"B94 changed source");
    }
};
struct Ada {T gamma,w,b;};
struct Block {Ada first,second;T qkvg,qbias,wo,gate,gb,ff,ffo;};
struct Builder {
    const Weights& src;
    at::Device dev;
    std::vector<Stamp>& refs;
    K path;
    T get(const K& role,const D& shape)const{
        const auto& t=src.at(path+role);
        check(t,dev,shape,fp);refs.emplace_back(t);return t;
    }
    T zeros(I count)const{return at::zeros({count},at::TensorOptions().device(dev).dtype(fp));}
    Ada ada(const K& path0)const{
        return {get(path0+"layernorm_s.weight",{512}),
          at::cat({get(path0+"linear_s.weight",{768,512}),get(path0+"linear_nobias_s.weight",{768,512})}).to(bf),
          at::cat({get(path0+"linear_s.bias",{768}),zeros(768)}).to(bf)};
    }
    Block block(std::vector<T>& fold)const{
        const K ap="attention_pair_bias.",att=ap+"attention.",ff="conditioned_transition_block.";
        fold.push_back(get(ap+"linear_nobias_z.weight",{16,256})*get(ap+"layernorm_z.weight",{256}).unsqueeze(0));
        auto matrix=[&](K tag){return get(att+"linear_"+tag+".weight",{768,768});};
        return {ada(ap+"layernorm_a."),ada(ff+"adaln."),
          at::cat({matrix("q"),matrix("k"),matrix("v"),matrix("g")}).to(bf),
          at::cat({get(att+"linear_q.bias",{768}),zeros(2304)}).to(bf),matrix("o").to(bf),
          at::cat({get(ap+"linear_a_last.weight",{768,512}),get(ff+"linear_s.weight",{768,512})}).to(bf),
          at::cat({get(ap+"linear_a_last.bias",{768}),get(ff+"linear_s.bias",{768})}).to(bf),
          at::cat({get(ff+"linear_nobias_a1.weight",{1536,768}),get(ff+"linear_nobias_a2.weight",{1536,768})}).to(bf),
          get(ff+"linear_nobias_b.weight",{768,1536}).to(bf)};
    }
};
} // detail
class Epoch;
class Packed {
    friend class Epoch;
    std::vector<detail::Stamp> refs_;
    std::vector<detail::Block> blocks_;
    T folded_;
public:
    explicit Packed(const Weights& w){
        need(w.size()==552,"B94 token inventory");
        const auto dev=w.begin()->second.device();
        detail::policy(dev);
        std::vector<T> fold;
        refs_.reserve(552);blocks_.reserve(24);
        for(I i=0;i<24;++i){
            detail::Builder b{w,dev,refs_,"diffusion_module.diffusion_transformer.blocks."+std::to_string(i)+"."};
            blocks_.push_back(b.block(fold));
            need(refs_.size()==size_t(23*(i+1)),"B94 layer inventory");
        }
        folded_=at::cat(fold).to(bf);
    }
    void valid()const{
        detail::policy(folded_.device());
        for(auto& r:refs_)r.valid();
    }
    Packed(const Packed&)=delete;Packed& operator=(const Packed&)=delete;
};
// One immutable pair + scalar structural bias for exactly one sampling pass.
// Never construct from a pre-normalized CHW tensor; z is B93's pair_z.
class Epoch {
    std::shared_ptr<const Packed> w_;
    detail::Stamp pair_,extra_;
    T bias_;
public:
    Epoch(std::shared_ptr<const Packed> w,const T& pair,const T& extra):
        w_(std::move(w)),pair_(pair),extra_(extra){
        need(bool(w_),"B94 missing owner");
        w_->valid();auto d=w_->folded_.device();
        detail::check(pair,d,{ode_request::active().m,ode_request::active().m,256},bf);
        detail::check(extra,d,{ode_request::active().m,ode_request::active().m},bf);
        auto norm=at::layer_norm(pair.to(fp),{256}).permute({2,0,1}).contiguous();
        detail::NoAmp disable(d);
        bias_=at::mm(w_->folded_,norm.view({256,ode_request::active().m*ode_request::active().m}).to(bf)).view({24,16,ode_request::active().m,ode_request::active().m});
        bias_.add_(extra.view({1,1,ode_request::active().m,ode_request::active().m}));
    }
    Epoch(const Epoch&)=delete;Epoch& operator=(const Epoch&)=delete;
    void valid(const T& a,const T& s)const{
        w_->valid();pair_.valid();extra_.valid();
        detail::check(a,bias_.device(),{5,ode_request::active().m,768},fp);
        detail::check(s,bias_.device(),{5,ode_request::active().m,512},fp);
    }
    const detail::Block& layer(unsigned i)const{return w_->blocks_.at(i);}
    T mask(unsigned i)const{return bias_.select(0,i).unsqueeze(0);}
};
namespace detail {
struct Ignore {void operator()(I,const T&,const T&,const T&,const T&,const T&)const{}};
inline U addr(const T& t){return reinterpret_cast<U>(t.const_data_ptr());}
template<class Issue> struct Engine {
    Issue& issue;
    T ada(const Ada& w,const T& a,const T& s)const{
        T ln;
        if(a.is_cuda()){
            ln=at::empty_like(s,s.options().dtype(bf));
            issue(plan(27,addr(s),addr(w.gamma),addr(ln)));
        }else ln=at::layer_norm(s,{512},w.gamma).to(bf);
        auto y=at::linear(ln,w.w,w.b);
        if(!a.is_cuda())
            return (at::sigmoid(y.narrow(2,0,768))*at::layer_norm(a,{768})+y.narrow(2,768,768)).to(bf);
        check(y,a.device(),{5,ode_request::active().m,1536},bf);
        auto o=at::empty_like(a,a.options().dtype(bf));
        issue(plan(28,addr(a),addr(y),addr(o)));
        return o;
    }
    T gate(T o,const T& g)const{
        if(!o.is_cuda())return o*at::sigmoid(g);
        check(o,o.device(),{5,ode_request::active().m,768},bf);
        need(g.stride(1)==3072 && g.stride(2)==1,"B94 packed G stride");
        auto result=at::empty_like(o);
        issue(plan(29,addr(o),addr(g),addr(result)));
        return result;
    }
    T residual(const T& g,const T& u,const T& a)const{
        if(!a.is_cuda())return at::sigmoid(g)*u+a;
        check(u,a.device(),{5,ode_request::active().m,768},bf);
        need(g.stride(1)==1536 && g.stride(2)==1,"B94 residual gate stride");
        auto result=at::empty_like(a);
        issue(plan(30,addr(g),addr(u),addr(result),addr(a)));
        return result;
    }
    T swiglu(const T& ff)const{
        if(!ff.is_cuda())return at::silu(ff.narrow(2,0,1536))*ff.narrow(2,1536,1536);
        check(ff,ff.device(),{5,ode_request::active().m,3072},bf);
        auto out=at::empty({5,ode_request::active().m,1536},ff.options());
        issue(plan(31,addr(ff),0,addr(out)));
        return out;
    }
};
template<class Issue,class Trace>
T execute(const Epoch& epoch,T a,const T& s,Issue& issue,Trace observe){
    epoch.valid(a,s);
    Engine<Issue> e{issue};
    for(I i=0;i<24;++i){
        const auto& w=epoch.layer(i);
        auto qkvg=at::linear(e.ada(w.first,a,s),w.qkvg,w.qbias);
        check(qkvg,a.device(),{5,ode_request::active().m,3072},bf);
        auto part=[&](I n){return qkvg.narrow(2,n*768,768);};
        auto heads=[&](I n){return part(n).view({5,ode_request::active().m,16,48}).transpose(1,2);};
        auto q=heads(0)/std::sqrt(48.);
        auto k=heads(1),v=heads(2),mask=epoch.mask(i);
        if(a.is_cuda())need(at::_fused_sdp_choice(q,k,v,mask,0.,false,1.,false)==
                            int64_t(at::SDPBackend::efficient_attention),"B94 unexpected SDPA");
        auto o=at::scaled_dot_product_attention(q,k,v,mask,0.,false,1.,false)
                       .transpose(1,2).reshape({5,ode_request::active().m,768});
        auto gates=at::linear(s.to(bf),w.gate,w.gb);
        check(gates,a.device(),{5,ode_request::active().m,1536},bf);
        auto first=e.residual(gates.narrow(2,0,768),at::linear(e.gate(o,part(3)),w.wo),a);
        auto ff=at::linear(e.ada(w.second,first,s),w.ff);
        a=e.residual(gates.narrow(2,768,768),at::linear(e.swiglu(ff),w.ffo),first);
        observe(i,mask,qkvg,o,first,a);
    }
    return a;
}
} // detail

// a is assembled FP32 post-encoder input, s is B93::single output. Returns
// FP32 token transformer output, before outer diffusion_module.layernorm_a.
template<class Issue>
T run(const Epoch& epoch,T a,const T& s,Issue& issue){
    return detail::execute(epoch,std::move(a),s,issue,detail::Ignore{});
}
} // b94
