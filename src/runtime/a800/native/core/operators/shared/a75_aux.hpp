#pragma once
// CPU reference implementation for small dense auxiliary blocks. ATen operators
// retain the project's normalization, reduction, rounding and sampling order.
#include "b66_single.hpp"

namespace a75 {
using b66::T;
using b66::Weights;
using b66::D;
using b66::need;
using Key=std::string;
using I=int64_t;

struct Group {
    const Weights& w;
    Key path;
    Group sub(const Key& name)const{return {w,path+name+"."};}
    T ln(const T& x,const Key& name)const {
        return at::layer_norm(x,{x.size(-1)},w.at(path+name+".weight"),w.at(path+name+".bias"),1e-5);
    }
    T linear(const T& x,const Key& name)const {
        return at::linear(x,w.at(path+name+".weight"));
    }
    T transition(const T& x)const {
        const I width=x.size(-1);
        T flat=x.reshape({-1,width});
        // One dense slice for this geometry, including all 1280 MSA rows.
        need(flat.size(0)<=262144 && x.size(-2)<3200,"transition chunk");
        auto y=ln(flat,"layernorm1");
        auto a=linear(y,"linear_no_bias_a");
        at::silu_(a);
        auto b=linear(y,"linear_no_bias_b");
        y.reset();
        b.mul_(a);
        a.reset();
        auto out=at::empty_like(flat);
        out.copy_(linear(b,"linear_no_bias"));
        return out.reshape(x.sizes());
    }
    T tm(const T& x,bool incoming)const {
        auto u=ln(x,"layer_norm_in");
        auto mask=at::ones({x.size(0),x.size(1),1},x.options());
        auto branch=[&](const Key& part){
            auto gate=at::sigmoid(linear(u,"linear_"+part+"_g"));
            return ((mask*gate)*linear(u,"linear_"+part+"_p")).permute({2,0,1});
        };
        auto a=branch("a"),b=branch("b");
        auto mat=(incoming ? at::matmul(a.transpose(1,2),b) : at::matmul(a,b.transpose(1,2)));
        auto z=linear(ln(mat.permute({1,2,0}),"layer_norm_out"),"linear_z");
        return z*at::sigmoid(linear(u,"linear_g"));
    }
    T ta(const T& x)const {
        const I n=x.size(0),heads=x.size(2)/32;
        auto u=ln(x,"layer_norm");
        auto bias=linear(u,"linear").permute({2,0,1}).unsqueeze(0);
        auto mask=((at::ones({n,n},x.options())-1)*1.e9).view({n,1,1,n});
        auto project=[&](const Key& key){
            return linear(u,"mha.linear_"+key).view({n,n,heads,32});
        };
        auto q=project("q").transpose(1,2);
        q.div_(std::sqrt(32.0));
        auto scores=at::matmul(q,project("k").transpose(1,2).transpose(2,3));
        scores.add_(mask);
        scores.add_(bias);
        auto p=at::softmax(scores,-1);
        scores.reset();
        auto values=at::matmul(p,project("v").transpose(1,2)).transpose(1,2);
        return linear((values*at::sigmoid(project("g"))).flatten(2),"mha.linear_o");
    }
    T pair(T z)const {
        need(z.dim()==3 && z.size(0)==z.size(1) && (z.size(2)==64 || z.size(2)==512),
             "auxiliary pair shape");
        z=z+sub("tri_mul_out").tm(z,false);
        z=z+sub("tri_mul_in").tm(z,true);
        z=(z+sub("tri_att_start").ta(z)).transpose(0,1).contiguous();
        z=(z+sub("tri_att_end").ta(z)).transpose(0,1).contiguous();
        return z+sub("pair_transition").transition(z);
    }
    T weighted(const T& m,const T& z)const {
        I rows=m.size(0), n=m.size(1);
        auto u=ln(m,"layernorm_m");
        auto v=linear(u,"linear_no_bias_mv").reshape({rows,n,8,8});
        auto g=at::sigmoid(linear(u,"linear_no_bias_mg")).reshape({rows,n,8,8});
        auto p=at::softmax(linear(ln(z,"layernorm_z"),"linear_no_bias_z"),-2);
        auto values=at::einsum("...ijh,...mjhc->...mihc",{p,v});
        return linear((g*values).reshape({rows,n,64}),"linear_no_bias_out");
    }
    T opm(const T& m)const {
        I n=m.size(1);
        auto mask=at::ones({m.size(0),n,1},m.options());
        auto x=ln(m,"layer_norm");
        auto a=(linear(x,"linear_1")*mask).transpose(0,1);
        auto b=(linear(x,"linear_2")*mask).transpose(0,1);
        x.reset();
        auto outer=at::einsum("...bac,...dae->...bdce",{a,b}).reshape({n,n,1024});
        auto result=at::linear(outer,w.at(path+"linear_out.weight"),w.at(path+"linear_out.bias"));
        return result/(at::einsum("...abc,...adc->...bdc",{mask,mask})+1e-3);
    }
    T msa(T m,T z)const {
        need(m.size(0)>0 && m.size(0)<=1280 && m.size(2)==128,"MSA depth");
        for(I i=0;i<4;++i){
            auto block=sub("blocks."+std::to_string(i));
            auto stack=block.sub("msa_stack");
            m=m+stack.sub("msa_pair_weighted_averaging").weighted(m,z);
            auto next=m+stack.sub("transition_m").transition(m);
            // Preserve stock's concatenation even with a single chunk.
            m=at::cat({next},0);
            z=z+block.sub("outer_product_mean_msa").opm(m);
            z=block.sub("pair_stack").pair(z);
        }
        return z;
    }
};

inline T draw(const T& msa,const T& mask) {
    need(msa.device().is_cpu() && mask.device().is_cpu() && msa.dim()==2 &&
         msa.sizes()==mask.sizes() && msa.scalar_type()==at::kLong &&
         mask.scalar_type()==at::kBool && msa.size(0)>0 && msa.size(0)<=16384,"row metadata");
    auto valid=mask.any(-1);
    if(valid.all().item<bool>())valid=msa.ne(31).any(-1);
    I left=std::min<I>(1280,msa.size(0));
    std::vector<T> parts;
    for(bool yes:{true,false}){
        if(!left)break;
        auto rows=at::nonzero(yes?valid:valid.logical_not()).squeeze(-1);
        const I count=std::min(left,rows.numel());
        if(!count)continue;
        auto order=at::randperm(rows.numel(),msa.options());
        parts.push_back(rows.index_select(0,order).narrow(0,0,count));
        left-=count;
    }
    need(!left,"sample size");
    return at::cat(parts,0);
}

inline T sample(const Group& g,const Weights& f,const T& inputs,const T& ids){
    auto gather=[&](const Key& name){return f.at(name).index_select(0,ids);};
    auto rows=at::one_hot(gather("msa"),32);
    auto m=at::cat({rows,gather("has_deletion").unsqueeze(-1),
                    gather("deletion_value").unsqueeze(-1)},-1);
    return g.linear(m,"linear_no_bias_m")+g.linear(inputs,"linear_no_bias_s");
}
}
