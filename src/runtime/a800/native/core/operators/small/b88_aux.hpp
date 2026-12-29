#include "geometry.hpp"
#pragma once
// A39 small-P1 auxiliary stacks only. Caller owns fixed stock module/policies,
// immutable weights, one CUDA stream, no capture or hooks, and validated images.
// Source: project stock35fe, A75/A84 and the OWN CAP24 operators; no foreign code.
#include <a75_aux.hpp>
#include <a84_pt.hpp>
#include <a88_launch.hpp>
#include <c10/core/impl/LocalDispatchKeySet.h>
#include <type_traits>

namespace b88 {
using b66::T;
using b66::Weights;
using b66::need;
using b66::D;
using a84::Invocation;
using a84::U;
using I=int64_t;
using K=std::string;
namespace detail {
constexpr auto bf=at::kBFloat16;
inline U ptr(const T& t){return reinterpret_cast<U>(t.const_data_ptr());}
inline void dense(const T& v,const D& shape,at::Device dev,at::ScalarType dt){
    need(v.defined() && v.device()==dev && v.layout()==at::kStrided && v.scalar_type()==dt &&
         v.sizes().equals(shape) && !v.requires_grad() && !v.is_inference() && v.is_contiguous() &&
         !v.is_neg() && !v.is_conj() && !v.storage_offset() && ptr(v) && !(ptr(v)%16),"aux tensor");
}
inline void qualify(const T& z){
    need(z.defined() && z.device()==at::Device(at::kCUDA,0) &&
         !at::GradMode::is_enabled() && !c10::InferenceMode::is_enabled() &&
         at::autocast::is_autocast_enabled(at::kCUDA) &&
         at::autocast::get_autocast_dtype(at::kCUDA)==bf,"A39 CUDA BF16 eager inference");
    dense(z,{ode_request::active().n,ode_request::active().n,512},z.device(),bf);
}
struct Exclude {
    c10::impl::ExcludeDispatchKeyGuard guard;
    explicit Exclude(const T& v):guard(v.is_cuda()?c10::DispatchKey::AutocastCUDA:c10::DispatchKey::AutocastCPU){}
};
struct Group {
    const Weights& w;
    K p;
    at::Device dev;
    Group sub(const K& s)const{return {w,p+s+".",dev};}
    const T& get(const K& k,D d)const{
        const auto& t=w.at(p+k);
        dense(t,d,dev,at::kFloat);
        return t;
    }
    T linear(const T& x,const K& name,I width,bool bias=false)const{
        auto& weight=get(name+".weight",{width,x.size(-1)});
        T y=bias?at::linear(x,weight,get(name+".bias",{width})):at::linear(x,weight);
        need(y.scalar_type()==bf,"aux linear AMP");
        return y;
    }
    T ln(const T& x,const K& name)const{
        Exclude disable(x);
        I c=x.size(-1);
        return at::layer_norm(x,{c},get(name+".weight",{c}).to(bf),get(name+".bias",{c}).to(bf),1e-5);
    }
    // Local BF16 copies only for the unadapted stock math. No accidental
    // BF16 cast of the C512 attention affine (image 7 requires FP32).
    Weights cast(const K& prefix,unsigned count)const{
        Weights out;
        const K path=p+prefix;
        for(auto it=w.lower_bound(path);it!=w.end() && it->first.starts_with(path);++it){
            auto& t=it->second;
            dense(t,t.sizes().vec(),dev,at::kFloat);
            out.emplace(it->first,t.to(bf));
        }
        need(out.size()==count,"aux stock roles");
        return out;
    }
};
// The pair suffix only: both TM updates have already run. Always all
// residues, all heads, both directions and one whole PT. No AMP promotion
// of the original BF16 Q scaling, score, probability or attention product.
inline T local_tail(const Group& block,T z,const std::array<T,2>* cached=nullptr,
                    const T* cached_ab=nullptr){
    const I n=z.size(0);
    need(a88::launch::local_pair(unsigned(n)) && bool(cached)==bool(cached_ab),"compact local contract");
    dense(z,{n,n,512},block.dev,bf);
    for(unsigned dir=0;dir<2;++dir){
        auto g=block.sub(dir?"tri_att_end":"tri_att_start");
        auto u=g.ln(z,"layer_norm");
        auto bias=g.linear(u,"linear",16).permute({2,0,1}).unsqueeze(0);
        auto mha=g.sub("mha");
        auto w=[&](K k){return mha.get("linear_"+k+".weight",{512,512});};
        auto packed=cached?cached->at(dir):at::cat({w("q"),w("k"),w("v"),w("g")},0);
        dense(packed,{2048,512},block.dev,at::kFloat);
        auto qkvg=at::linear(u,packed);
        dense(qkvg,{n,n,2048},block.dev,bf);
        auto h=[&]{
            Exclude no_amp(z);
            auto part=[&](I j){return qkvg.narrow(-1,j*512,512).view({n,n,16,32});};
            auto q=part(0).transpose(1,2)/std::sqrt(32.);
            auto logits=at::matmul(q,part(1).permute({0,2,3,1}));
            auto mask=((at::ones({n,n},z.options())-1)*1.e9).view({n,1,1,n});
            logits.add_(mask);logits.add_(bias);
            auto p=at::softmax(logits,-1);
            logits.reset();
            auto v=at::matmul(p,part(2).transpose(1,2)).transpose(1,2);
            return (v*at::sigmoid(part(3))).flatten(2);
        }();
        z=(z+mha.linear(h,"linear_o",512)).transpose(0,1).contiguous();
    }
    auto pt=block.sub("pair_transition");
    auto y=pt.ln(z.view({n*n,512}),"layernorm1");
    auto ab=[&](K k){return pt.get("linear_no_bias_"+k+".weight",{2048,512}).to(bf);};
    auto weight=cached_ab?*cached_ab:at::stack({ab("a"),ab("b")},1).view({4096,512});
    dense(weight,{4096,512},block.dev,bf);
    auto proj=at::linear(y,weight).view({n*n,2048,2});
    auto hidden=at::silu(proj.select(2,0))*proj.select(2,1);
    auto output=z+pt.linear(hidden,"linear_no_bias",512).view_as(z);
    dense(output,{n,n,512},block.dev,bf);
    return output;
}
inline T template_pair(const Group& group,T v){
    // With explicit all-one pair_mask, the transposed mask of the second
    // direction is also entirely ones. Keep both physical z transposes.
    Exclude disable(v); // OpenFold LN, BF16 softmax_no_cast, BF16 linear
    for(int i=0;i<2;++i){
        auto g=group.sub("pairformer_stack.blocks."+std::to_string(i));
        auto bank=g.cast("",41);
        v=a75::Group{bank,g.p}.pair(v);
        dense(v,{v.size(0),v.size(0),64},g.dev,bf);
    }
    return v;
}
inline T templates(const Weights& w,const Weights& f,const T& z){
    // Only the P1 dummy-template contract: prove it from all seven fields
    // before sharing. Do not infer "dummy" merely from a zero visibility mask.
    I n=z.size(0);
    Group g{w,"template_embedder.",z.device()};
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
            zero(dist),zero(beta),zero(unit),zero(back)}).all().item<bool>(),"non-dummy template");
    auto mask=at::ones({n,n},z.options());
    auto norm=g.ln(z,"layernorm_z");
    auto id=vis[0],ok=token[0];
    auto geo=(id.unsqueeze(1).eq(id.unsqueeze(0)) & ok.unsqueeze(1) & ok.unsqueeze(0)).to(bf);
    auto oh=at::one_hot(aa[0],32);
    auto features=at::cat({dist[0]*geo.unsqueeze(-1)*mask.unsqueeze(-1),
        (beta[0]*geo*mask).unsqueeze(-1),oh.unsqueeze(0).expand({n,n,32}),
        oh.unsqueeze(1).expand({n,n,32}),unit[0]*geo.unsqueeze(-1)*mask.unsqueeze(-1),
        (back[0]*geo*mask).unsqueeze(-1)},-1);
    auto v=g.linear(norm,"linear_no_bias_z",64);
    v=v+g.linear(features,"linear_no_bias_a",64);
    auto y=g.ln(template_pair(g,v),"layernorm_v");
    auto sum=at::add(y,0);
    for(unsigned i=1;i<4;i++)sum=sum+y;
    return g.linear(at::relu(at::div(sum,4.+1e-7)),"linear_no_bias_u",512);
}

inline Invocation row_plan(unsigned id,unsigned n,unsigned rows,U x,U w,U b,U y){
    const bool small=id==5 || id==6, flat=id==6 || id==9;
    need(small || id==7 || id==9,"row image");
    if(small)(void)a88::launch::local_pair(n);
    else a84::small_size(n);
    need(rows && rows%n==0 && (small?rows>=65536 && rows<=1280*n:rows==n*n),"row extent");
    unsigned c=small?128:512, bm=small?16:8;
    // For a partial C128 tile, both rows and N2 are nonmultiples of 16.
    const unsigned image=small?(rows%16?104u:(n%16? id:6u)):id;
    return {image,64,small?256u:(flat?64u:2048u),{(rows+bm-1)/bm,1,1},
        {x,w,b,y,y,rows,flat?rows:n,c,std::bit_cast<unsigned>(1.e-5f),flat?0:n*c,c,c,0,0}};
}
inline Invocation gate_plan(unsigned n,U pack,U bias,U mask,U out){
    a84::small_size(n);
    const U r=2048*n;
    // sb_h=1 is constexpr. LSE aliases Out (HAS_LSE=false); G uses Q strides.
    // Offsets are bytes here, all pitches are elements. Two trailing scratch slots.
    return {8,128,49152,{(n+63)/64,16,n/2},
        {pack,pack+1024,pack+2048,bias,mask,out,out,n,pack+3072,
         r,32,2048,r,32,2048,r,32,2048,n*16,16,n,n*512,32,512,0,0,0x3e8293eeu,n,0,0}};
}
template<class F>
struct Steps {
    F& launch;
    unsigned n;
    void issue(const Invocation& v)const{
        launch.issue(v); // must submit immediately or throw; never retry a partial block
    }
    T row(const Group& g,const T& x,unsigned id)const{
        I c=(id==5||id==6)?128:512;
        const bool flat=id==6||id==9;
        I rows=x.numel()/c;
        dense(x,flat?D{rows,c}:D{rows/n,n,c},g.dev,bf);
        auto type=id==7?at::kFloat:bf;
        auto gamma=g.get("weight",{c}).to(type), beta=g.get("bias",{c}).to(type);
        if(c==128){
            const auto& sample=launch.progress.sample;
            need(rows==sample.rows && n==sample.n,"MSA depth drift");
            if(sample.local()){
                launch.progress.check_local(id);
                Exclude off(x);
                auto result=at::layer_norm(x,{128},gamma,beta,1e-5);
                dense(result,x.sizes().vec(),g.dev,bf);
                ++launch.progress.aten;
                return result;
            }
        }
        auto y=at::empty(x.sizes(),x.options());
        issue(row_plan(id,n,rows,ptr(x),ptr(gamma),ptr(beta),ptr(y)));
        return y;
    }
    T update(const Group& block,T m,const T& z)const{
        auto a=block.sub("msa_stack.msa_pair_weighted_averaging");
        I depth=m.size(0);
        auto u=row(a.sub("layernorm_m"),m,5);
        auto v=a.linear(u,"linear_no_bias_mv",64).view({depth,n,8,8});
        auto gate=at::sigmoid(a.linear(u,"linear_no_bias_mg",64)).view_as(v);
        auto scores=a.linear(a.ln(z,"layernorm_z"),"linear_no_bias_z",8);
        // A39: FP32 spatial softmax on dim -2, followed by BF16 cast for bmm.
        auto p=at::softmax(scores.to(at::kFloat),-2).to(bf);
        auto values=at::einsum("...ijh,...mjhc->...mihc",{p,v});
        m=m+a.linear((gate*values).reshape({depth,n,64}),"linear_no_bias_out",128);
        auto t=block.sub("msa_stack.transition_m");
        auto y=row(t.sub("layernorm1"),m.view({depth*n,128}),6);
        auto l=t.linear(y,"linear_no_bias_a",512);
        at::silu_(l);
        auto r=t.linear(y,"linear_no_bias_b",512);
        r.mul_(l);
        auto dst=at::empty({depth*n,128},m.options());
        dst.copy_(t.linear(r,"linear_no_bias",128));
        return at::cat({m+dst.view_as(m)},0);
    }
    T opm(const Group& g,const T& m)const{
        auto mask=at::ones({m.size(0),n,1},m.options());
        auto y=row(g.sub("layer_norm"),m,5);
        auto a=(g.linear(y,"linear_1",32)*mask).transpose(0,1);
        auto b=(g.linear(y,"linear_2",32)*mask).transpose(0,1);
        auto outer=at::einsum("...bac,...dae->...bdce",{a,b}).reshape({n,n,1024});
        auto out=g.linear(outer,"linear_out",512,true);
        return out/(at::einsum("...abc,...adc->...bdc",{mask,mask})+1e-3);
    }
    T attention(const Group& g,const T& x)const{
        auto mask=at::ones({n,n},x.options().dtype(at::kBool));
        auto packed=at::cat({g.get("mha.linear_q.weight",{512,512}),g.get("mha.linear_k.weight",{512,512}),
                             g.get("mha.linear_v.weight",{512,512}),g.get("mha.linear_g.weight",{512,512})},0);
        auto y=row(g.sub("layer_norm"),x,7);
        auto bias=g.linear(y,"linear",16);
        auto qkvg=at::linear(y,packed);
        dense(bias,{n,n,16},g.dev,bf);
        dense(qkvg,{n,n,2048},g.dev,bf);
        auto out=at::empty({n,n,512},x.options());
        issue(gate_plan(n,ptr(qkvg),ptr(bias),ptr(mask.view(at::kByte)),ptr(out)));
        // Already gated. Unlike the main stack there is NO fused residual here.
        return g.linear(out,"mha.linear_o",512);
    }
    T pt(const Group& g,const T& z)const{
        const I rows=I(n)*n;
        auto a=g.get("linear_no_bias_a.weight",{2048,512}).to(bf);
        auto b=g.get("linear_no_bias_b.weight",{2048,512}).to(bf);
        auto packed=at::stack({a,b},1).view({4096,512});
        auto w=g.get("linear_no_bias.weight",{512,2048}).to(bf);
        auto y=row(g.sub("layernorm1"),z.view({rows,512}),9);
        auto hidden=at::empty({rows,2048},z.options());
        issue({2,128,65536,{128,unsigned((rows+511)/512),1},{ptr(y),ptr(packed),ptr(hidden),U(rows),0,0}});
        auto dst=at::empty_like(y);
        auto slice=dst.narrow(0,0,rows);
        at::matmul_out(slice,hidden,w.t());
        need(dst._version()==1,"PT write count");
        return dst.view_as(z);
    }
    T pair(const Group& g,T z)const{
        {
            Exclude disable(z);
            auto bank=g.cast("tri_mul_",20);
            auto a=a75::Group{bank,g.p};
            z=z+a.sub("tri_mul_out").tm(z,false);
            z=z+a.sub("tri_mul_in").tm(z,true);
        }
        if(a88::launch::local_pair(n)){
            launch.progress.check_pair();
            auto result=local_tail(g,z);
            ++launch.progress.local_pairs;
            return result;
        }
        for(auto name:{"tri_att_start","tri_att_end"}){
            auto delta=attention(g.sub(name),z);
            z=(z+delta).transpose(0,1).contiguous();
        }
        return z+pt(g.sub("pair_transition"),z);
    }
    T run(const Weights& w,T m,T z)const{
        for(int i=0;i<4;++i){
            Group block{w,"msa_module.blocks."+std::to_string(i)+".",z.device()};
            m=update(block,m,z);
            z=z+opm(block.sub("outer_product_mean_msa"),m);
            z=pair(block.sub("pair_stack"),z);
        }
        return z;
    }
};
}
inline T templates(const Weights& w,const Weights& feat,const T& z){
    detail::qualify(z);
    return detail::templates(w,feat,z);
}
template<class Launch> T msa(const Weights& w,T m,T z,Launch& launch){
    detail::qualify(z);
    detail::dense(m,{launch.progress.sample.depth,ode_request::active().n,128},z.device(),detail::bf);
    need(!m.is_alias_of(z),"MSA input alias");
    return detail::Steps<Launch>{launch,unsigned(ode_request::active().n)}.run(w,std::move(m),std::move(z));
}
}
