#pragma once
// Single-track suffix only. Requires frozen, verified weights and a completed
// post-PT z (NOT z.in). The caller owns the pair route, layer order and stream.
#include "b47.hpp"
#include <cstdint>
#include <stdexcept>
#include <string>
#include <vector>
#include <map>
#include <set>
#include <cmath>
#include <ATen/ATen.h>
#include <ATen/autocast_mode.h>

namespace b66 {
using D = std::vector<int64_t>;
using T = at::Tensor;
using Weights = std::map<std::string,T>;
struct Role { std::string suffix; D shape; bool operator==(const Role&) const=default; };
struct Plan {
    int layer;
    int64_t n;
    D s,z,heads,head_stride,bias,bias_stride,ff;
    bool device_z_row_kernel; // prediction for frozen current A39, NOT CPU
    std::vector<Role> roles;
    bool operator==(const Plan&) const=default;
};
inline void need(bool ok, const char* why) {
    if (!ok) throw std::invalid_argument(why);
}
inline Plan plan(int layer, int64_t n) {
    need(layer>=0 && layer<48 && n>=2 && n<=2147483647/512/n, "single geometry");
    Plan p{layer,n,{n,512},{n,n,512},{16,n,32},{32,512,1},
           {16,n,n},{1,n*16,16},{n,2048},n*n>=65536 || (n>128 && n<256),{}};
    auto add=[&](std::string s,D d){p.roles.push_back({s,d});};
    const std::string a="attention_pair_bias.", f="single_transition.";
    for (auto h:{"a","z"}) for(auto k:{"weight","bias"})
        add(a+"layernorm_"+h+"."+k,{512});
    add(a+"linear_nobias_z.weight",{16,512});
    for(char h:std::string("qkvog")) add(a+"attention.linear_"+h+".weight",{512,512});
    add(a+"attention.linear_q.bias",{512});
    for(auto k:{"weight","bias"}) add(f+"layernorm1."+k,{512});
    for(auto k:{"a","b"}) add(f+"linear_no_bias_"+k+".weight",{2048,512});
    add(f+"linear_no_bias.weight",{512,2048});
    return p;
}
// Widen immediately into owned memory. No B47 input address escapes; the
// BF16 view is read-only by contract. No packing or fused linear arithmetic.
inline Weights bind_cpu(const Plan& p,const b47::Layer& l) {
    need(p==plan(p.layer,p.n) && l.index==unsigned(p.layer),"wrong layer");
    Weights out;
    for(auto &r:p.roles) {
        const b47::Weight* w=nullptr;
        for(auto& v:l.retained) if(v.role==r.suffix){
            need(!w,"duplicate role"); w=&v;
        }
        need(w && w->data && w->shape==std::vector<unsigned>(r.shape.begin(),r.shape.end()),
             "missing/shape");
        int64_t size=2;
        for(auto d:r.shape) size*=d;
        need(w->size==size_t(size) && uintptr_t(w->data.get())%2==0,"BF16 extent");
        auto v=at::from_blob(const_cast<char*>(w->data.get()),r.shape,at::kBFloat16);
        out.emplace(r.suffix,v.to(at::kFloat));
    }
    return out;
}
struct Result { T apb, mid, ff, out, z_same; };

inline void check(const T& x,const D& shape,at::ScalarType dtype) {
    need(x.device().is_cpu() && !x.requires_grad() && !x.is_inference()
         && x.scalar_type()==dtype && x.sizes().vec()==shape
         && x.is_contiguous() && !x.is_view() && x.storage_offset()==0
         && x.storage().nbytes()==x.nbytes() && !x.is_neg() && !x.is_conj(),"dense input");
}
inline Result run_cpu(const Plan& p,const Weights& w,const T& s,const T& z){
    need(p==plan(p.layer,p.n),"plan drift");
    const auto t=s.scalar_type();
    bool amp=at::autocast::is_autocast_enabled(at::kCPU);
    need(!at::GradMode::is_enabled() && !c10::InferenceMode::is_enabled()
        && ((t==at::kBFloat16 && amp && at::autocast::get_autocast_dtype(at::kCPU)==t)
             || (t==at::kFloat && !amp)), "CPU AMP policy");
    check(s,p.s,t);check(z,p.z,t);
    need(z._version()==0 && !s.is_alias_of(z) && w.size()==16, "post PT / weights");
    for(auto& r:p.roles) check(w.at(r.suffix),r.shape,at::kFloat);
    const std::string a="attention_pair_bias.",g=a+"attention.linear_",f="single_transition.";
    auto norm=[&](const T& x,const std::string& id) {
        return at::layer_norm(x,{512},w.at(id+".weight").to(t),w.at(id+".bias").to(t),1e-5);
    };
    auto lin=[&](const T& x,const std::string& id) {
        return at::linear(x,w.at(id+".weight"));
    };
    auto h=[&](const T& x) {return x.view({p.n,16,32}).transpose(0,1);};
    auto u=norm(s,a+"layernorm_a");
    auto bias=lin(norm(z,a+"layernorm_z"),a+"linear_nobias_z").permute({2,0,1});
    auto q=h(at::linear(u,w.at(g+"q.weight"),w.at(g+"q.bias")));
    auto k=h(lin(u,g+"k"));
    auto v=h(lin(u,g+"v"));
    q=at::div(q,std::sqrt(32.0));
    for(const auto& y:{q,k,v})
        need(y.sizes().vec()==p.heads && y.strides().vec()==p.head_stride
             && y.scalar_type()==t,"QKV layout");
    need(bias.sizes().vec()==p.bias && bias.strides().vec()==p.bias_stride
         && bias.scalar_type()==t,"bias layout");
    auto qf=q.to(at::kFloat);auto kf=k.to(at::kFloat);
    auto vf=v.to(at::kFloat);auto bf=bias.to(at::kFloat);
    // Keep ambient AMP and the original SDPA dispatcher (scale is explicitly 1).
    auto value=at::scaled_dot_product_attention(qf,kf,vf,bf,0.0,false,1.0,false).to(t);
    auto gate=at::sigmoid(lin(u,g+"g")).view({p.n,16,32});
    auto apb=lin((value.transpose(0,1)*gate).reshape(p.s),g+"o");
    auto mid=s+apb;
    auto ff=at::empty(p.s,s.options());
    auto y=norm(mid.reshape(p.s),f+"layernorm1");
    auto lhs=lin(y,f+"linear_no_bias_a");
    at::silu_(lhs);
    auto rhs=lin(y,f+"linear_no_bias_b");
    rhs.mul_(lhs);
    ff.narrow(0,0,p.n).copy_(lin(rhs,f+"linear_no_bias"));
    ff=ff.reshape(p.s);
    auto out=mid+ff;
    check(mid,p.s,t);check(out,p.s,t);
    need(apb._version()==0 && mid._version()==0 && ff._version()==1
         && out._version()==0 && !out.is_alias_of(s),"residual/version");
    return {apb,mid,ff,out,z};
}
} // namespace b66
