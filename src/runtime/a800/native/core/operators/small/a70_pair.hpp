#include "bulk70.hpp"
#include "night.hpp"
#pragma once
// Dense small-protein CPU inference. No onehot weights, GPU dispatch or Python callbacks.
#include "b66_single.hpp"
#include <string_view>
#include <functional>

namespace a70 {
using b66::D;
using b66::T;
using b66::Weights;
using b66::need;
using Trace = std::function<void(int, std::string_view, const T&)>;

struct Block {
    b66::Plan plan;
    Weights pair, single;

    Block(int idx,int64_t n,Weights weights):plan(b66::plan(idx,n)){
        need(n>=2&&n<=128,"small full-width geometry");
        for(auto& [name,t]:weights)
            (bulk70::single(name)?single:pair).emplace(name,std::move(t));
        need(pair.size()==41&&single.size()==16,"small full-width inventory");
    }
    Block(const b47::Directory& dir, int layer, int64_t n) : plan(b66::plan(layer,n)) {
        need(n>=2 && n<=128,"A70 dense small geometry");
        auto raw=dir.original(layer);
        for (auto& part:raw) {
            const auto& name=part.role;
            D shape(part.shape.begin(),part.shape.end());
            int64_t bytes=2;
            for(auto j:shape) bytes*=j;
            need(size_t(bytes)==part.size && part.data && uintptr_t(part.data.get())%64==0,"weight extent");
            auto v=at::empty(shape,at::TensorOptions().device(at::kCPU).dtype(at::kFloat));
            night::widen(v.data_ptr<float>(),part.data.get(),part.size);
            bool suffix=name.starts_with("attention_pair_bias.") || name.starts_with("single_transition.");
            auto& table=suffix?single:pair;
            need(table.emplace(name,std::move(v)).second,"weight duplicate");
        }
        need(pair.size()==41 && single.size()==16,"layer weights");
    }

    T norm(const T& x,const std::string& root) const {
        return at::layer_norm(x,{512},pair.at(root+".weight").to(x.scalar_type()),
                              pair.at(root+".bias").to(x.scalar_type()),1e-5);
    }
    T linear(const T& x,const std::string& root) const {
        auto& w=pair.at(root+".weight");
        return at::linear(x,w.to(x.scalar_type()));
    }

    T multiply(const T& x,bool incoming) const {
        std::string path=incoming?"tri_mul_in.":"tri_mul_out.";
        auto u=norm(x,path+"layer_norm_in");
        T product;
        {
            auto branch=[&](const std::string& name) {
                auto prefix=path+"linear_"+name;
                auto gate=at::sigmoid(linear(u,prefix+"_g"));
                return gate*linear(u,prefix+"_p");
            };
            auto a=branch("a").permute({2,0,1}).contiguous();
            auto b=branch("b").permute({2,0,1}).contiguous();
            if(incoming) a=a.transpose(1,2);
            else b=b.transpose(1,2);
            product=at::bmm(a,b).permute({1,2,0});
        }
        auto projection=linear(norm(product,path+"layer_norm_out"),path+"linear_z");
        return projection*at::sigmoid(linear(u,path+"linear_g"));
    }

    T attend(const T& x,bool ending) const {
        auto n=plan.n;
        std::string name=ending?"tri_att_end.":"tri_att_start.";
        auto u=norm(x,name+"layer_norm");
        auto bias=linear(u,name+"linear").permute({2,0,1}).unsqueeze(0);
        auto mask=((at::ones({n,n},x.options())-1)*1.e9).view({n,1,1,n});
        auto project=[&](const std::string& part) {
            return linear(u,name+"mha.linear_"+part).view({n,n,16,32});
        };
        T values;
        {
            auto q=project("q").transpose(1,2);
            auto k=project("k").transpose(1,2);
            auto v=project("v").transpose(1,2);
            q.div_(std::sqrt(32.0));
            auto logits=at::matmul(q,k.transpose(2,3));
            logits.add_(mask);
            logits.add_(bias);
            auto p=at::softmax(logits,-1);
            logits.reset();
            values=at::matmul(p,v).transpose(1,2);
        }
        auto fused=values*at::sigmoid(project("g"));
        return linear(fused.flatten(2),name+"mha.linear_o");
    }

    T transition(const T& x) const {
        const std::string key="pair_transition.";
        const auto n=plan.n;
        // n<=128 gives one flat slice under stock's 262144-row partition.
        auto tmp=norm(x.view({n*n,512}),key+"layernorm1");
        auto project=[&](const T& u,const std::string& part) {
            return at::linear(u,pair.at(key+"linear_no_bias"+part+".weight"));
        };
        auto a=project(tmp,"_a");
        at::silu_(a);
        auto b=project(tmp,"_b");
        b.mul_(a);
        auto out=at::empty({n*n,512},x.options());
        out.copy_(project(b,""));
        return out.view(plan.z);
    }

    std::pair<T,T> step(const T& s,const T& z,const Trace& trace={}) const {
        const auto n=plan.n;
        auto t=s.scalar_type();
        bool amp=at::autocast::is_autocast_enabled(at::kCPU);
        need(!at::GradMode::is_enabled() && !c10::InferenceMode::is_enabled() &&
              ((t==at::kFloat && !amp) || (t==at::kBFloat16 && amp &&
               at::autocast::get_autocast_dtype(at::kCPU)==t)), "inference dtype");
        b66::check(s,{n,512},t);
        b66::check(z,{n,n,512},t);
        need(!s.is_alias_of(z),"shared input");
        auto emit=[&](std::string_view tag,const T& val) {
            if(trace) trace(plan.layer,tag,val);
        };
        auto x=z;
        for(bool reverse:{false,true}) {
            auto change=multiply(x,reverse);
            emit(reverse?"tm_in":"tm_out",change);
            x=x+change;
        }
        for(bool reverse:{false,true}) {
            auto change=attend(x,reverse);
            emit(reverse?"ta_end":"ta_start",change);
            x=(x+change).transpose(0,1).contiguous();
        }
        auto update=transition(x);
        emit("pt",update);
        auto y=x+update;
        emit("z",y);
        auto r=b66::run_cpu(plan,single,s,y);
        need(r.z_same.is_same(y),"post-PT handoff");
        emit("apb",r.apb);
        emit("ff",r.ff);
        emit("s",r.out);
        return {r.out,y};
    }
};

// Carry both actual outputs to the next block. Keep only one layer of
// widened weights alive per iteration. The directory is reusable.
inline std::pair<T,T> run(const b47::Directory& dir,T s,T z,int depth,const Trace& trace={}) {
    need(depth>0 && depth<=48 && s.dim()==2,"depth or rank");
    const auto n=s.size(0);
    for(int i=0;i<depth;i++) {
        Block block(dir,i,n);
        std::tie(s,z)=block.step(s,z,trace);
    }
    return {s,z};
}
} // namespace a70
