#pragma once
// Template only. Project B88, A75, stock 35fe + CAP24 row_layer_norm.
// Caller owns verified SM80 images, one default stream, eligibility and inventory.
// This is the dummy, unchunked, no-hook/observer route; no retry after issue.
#include <b88_aux.hpp>
#include "template_sdpa.hpp"
#include "b114_plan.hpp"
namespace b103 {
using b66::T;
using b66::Weights;
using b66::need;
using a84::Invocation;
using a84::U;
using I=int64_t;
namespace detail {
using b88::detail::Group;
using b88::detail::Exclude;
using b88::detail::dense;
using b88::detail::ptr;
using b88::detail::bf;
using K=std::string;
using b66::D;
template<class Fn> struct Rows{
    Fn& issue;
    I n;
    unsigned ordinal=0;
    T operator()(const Group& g,const T& x,const K& key){
        const bool flat=x.dim()==2;
        const I c=ordinal?64:512;
        need(!flat || key=="layernorm1","template flatten");
        const I count=x.numel()/c;
        if(!flat)dense(x,{n,n,c},g.dev,bf);
        else need(x.sizes().equals(D{count,c}) && x.is_contiguous() &&
                  x.scalar_type()==bf && x.device()==g.dev &&
                  x.storage_offset()%(262144*c)==0 && x.storage_offset()+x.numel()<=n*n*c,
                  "template PT slice");
        auto w=g.get(key+".weight",{c}).to(bf);
        auto b=g.get(key+".bias",{c}).to(bf);
        auto out=at::empty_like(x);
        issue(b114::Geo(n).row(c,flat,count,ptr(x),ptr(w),ptr(b),ptr(out)));
        ++ordinal;
        return out;
    }
};

template<class Norm>
T stack(const Group& root,T z,Norm& norm){
    const I n=z.size(0);
    Exclude disable(z);
    const b114::Geo geo(n);
    for(int layer=0;layer<2;++layer){
        auto block=root.sub("pairformer_stack.blocks."+std::to_string(layer));
        // Keep A75 operation order; change ONLY input normalization dispatch.
        auto mul=[&](bool incoming){
            auto g=block.sub(incoming?"tri_mul_in":"tri_mul_out");
            auto u=norm(g,z,"layer_norm_in");
            auto mask=at::ones({n,n,1},z.options());
            auto proj=[&](const T& v,const K& k){
                return at::linear(v,g.get(k+".weight",{64,64}).to(bf));
            };
            auto branch=[&](const K& p){
                auto gate=at::sigmoid(proj(u,"linear_"+p+"_g"));
                return ((mask*gate)*proj(u,"linear_"+p+"_p")).permute({2,0,1});
            };
            auto a=branch("a"),b=branch("b");
            auto mat=(incoming?at::matmul(a.transpose(1,2),b):at::matmul(a,b.transpose(1,2)));
            auto v=mat.permute({1,2,0});
            need(v.stride(2)!=1,"template TM post-LN layout");
            auto post=proj(g.ln(v,"layer_norm_out"),"linear_z");
            return post*at::sigmoid(proj(u,"linear_g"));
        };
        z=z+mul(false);
        z=z+mul(true);
        auto attention=[&](const K& name){
            auto g=block.sub(name);
            auto u=norm(g,z,"layer_norm");
            auto linear=[&](const T& v,const K& k,I width=64){
                return at::linear(v,g.get(k+".weight",{width,64}).to(bf));
            };
            auto bias=linear(u,"linear",2).permute({2,0,1}).unsqueeze(0);
            auto aligned=template_sdpa::align(bias);
            T result;
            geo.slices(n,geo.chunk,[&](I first,I length){
                auto ui=u.narrow(0,first,length);
                auto part=[&](const K& k){
                    return linear(ui,"mha.linear_"+k).view({length,n,2,32});
                };
                auto q=part("q").transpose(1,2);
                q.div_(std::sqrt(32.0));
                auto k=part("k"),v=part("v");
                auto values=template_sdpa::apply(q,k,v,aligned);
                auto piece=linear((values*at::sigmoid(part("g"))).flatten(2),"mha.linear_o");
                if(!first)result=piece.new_zeros({n,n,64});
                result.narrow(0,first,length).copy_(piece);
            });
            return result;
        };
        z=(z+attention("tri_att_start")).transpose(0,1).contiguous();
        z=(z+attention("tri_att_end")).transpose(0,1).contiguous();
        auto pt=block.sub("pair_transition");
        auto flat=z.view({n*n,64});
        auto dst=at::empty_like(flat);
        geo.slices(n*n,262144,[&](I first,I length){
            auto u=norm(pt,flat.narrow(0,first,length),"layernorm1");
            auto a=at::linear(u,pt.get("linear_no_bias_a.weight",{128,64}).to(bf));
            at::silu_(a);
            auto b=at::linear(u,pt.get("linear_no_bias_b.weight",{128,64}).to(bf));
            u.reset();
            b.mul_(a);
            a.reset();
            dst.narrow(0,first,length).copy_(at::linear(b,pt.get("linear_no_bias.weight",{64,128}).to(bf)));
        });
        z=z+dst.view_as(z);
        dense(z,{n,n,64},root.dev,bf);
    }
    return z;
}
template<class Norm>
T run(const Weights& w,const Weights& f,const T& z,Norm& row,T& constant){
    // Only the P1 dummy-template contract: prove it from all seven fields
    // before sharing. Do not infer "dummy" merely from a zero visibility mask.
    I n=z.size(0);
    Group g{w,"template_embedder.",z.device()};
    // Cycle owns one immutable input map per seed. The template stack
    // still consumes a different pair activation on every iteration.
    if(!constant.defined()){
    auto field=[&](const K& k,D d,at::ScalarType dt=at::kFloat)->const T&{
        auto& t=f.at("template_"+k);
        dense(t,d,g.dev,dt);
        return t;
    };
    auto& aa=field("aatype",{4,n},at::kLong);
    auto& vis=field("visibility_id",{4,n},at::kLong);
    auto& token=field("token_mask",{4,n},at::kBool);
    auto& dist=field("distogram",{4,n,n,39});
    auto& beta=field("pseudo_beta_mask",{4,n,n});
    auto& unit=field("unit_vector",{4,n,n,3});
    auto& back=field("backbone_frame_mask",{4,n,n});
    auto zero=[](const T& x){return at::count_nonzero(x.view(at::kInt)).eq(0);};
    need(at::stack({aa.eq(31).all(),vis.lt(0).all(),token.any().logical_not(),
            zero(dist),zero(beta),zero(unit),zero(back)}).all().template item<bool>(),"non-dummy template");
    auto mask=at::ones({n,n},z.options());

    auto id=vis[0],ok=token[0];
    auto geo=(id.unsqueeze(1).eq(id.unsqueeze(0)) & ok.unsqueeze(1) & ok.unsqueeze(0)).to(bf);
    auto oh=at::one_hot(aa[0],32);
    auto features=at::cat({dist[0]*geo.unsqueeze(-1)*mask.unsqueeze(-1),
        (beta[0]*geo*mask).unsqueeze(-1),oh.unsqueeze(0).expand({n,n,32}),
        oh.unsqueeze(1).expand({n,n,32}),unit[0]*geo.unsqueeze(-1)*mask.unsqueeze(-1),
        (back[0]*geo*mask).unsqueeze(-1)},-1);
        auto a=g.linear(features,"linear_no_bias_a",64);
        auto one=a[0][0].clone();
        need(a.scalar_type()==bf && a.view(at::kShort).eq(one.view(at::kShort)).all().template item<bool>(),
             "validated dummy projection not uniform");
        constant=std::move(one);
    }
    dense(constant,{64},g.dev,bf);
    auto norm=row(g,z,"layernorm_z");
    auto v=g.linear(norm,"linear_no_bias_z",64);
    v=v+constant;
    auto y=row(g,stack(g,v,row),"layernorm_v");
    auto sum=at::add(y,0);
    for(unsigned i=1;i<4;i++)sum=sum+y;
    return g.linear(at::relu(at::div(sum,4.+1e-7)),"linear_no_bias_u",512);
}

} // detail

// Returns the contribution, not z + contribution. Only call with a validated
// stock chunked template pair stack, no external mask and the current P1 policy.
template<class Fn> T templates(const Weights& w,const Weights& fields,const T& z,T& constant,Fn&& issue){
    need(z.defined() && z.dim()==3 && z.device()==at::Device(at::kCUDA,0) &&
         !at::GradMode::is_enabled() && !c10::InferenceMode::is_enabled() &&
         at::autocast::is_autocast_enabled(at::kCUDA) &&
         at::autocast::get_autocast_dtype(at::kCUDA)==detail::bf,"template execution context");
    const I n=z.size(0);
    detail::dense(z,{n,n,512},z.device(),detail::bf);
    const b114::Geo geo(n);
    detail::Rows<Fn> row{issue,n};
    auto result=detail::run(w,fields,z,row,constant);
    need(row.ordinal==10+2*b114::ceildiv(geo.m,262144),"template incomplete");
    detail::dense(result,{n,n,512},z.device(),detail::bf);
    return result;
}
} // b103
