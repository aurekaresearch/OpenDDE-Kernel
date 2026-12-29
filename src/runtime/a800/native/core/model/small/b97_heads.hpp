#include "geometry.hpp"
#pragma once
// A39 N100 residue confidence, stock35fe + CAP24. Fixed admitted session;
// not a graph, no policy changes, no fallback after partial submission.
#include <b88_aux.hpp>
#include "b97_launch.hpp"
namespace b97 {
using b88::T;
using b88::D;
using b88::Weights;
using b88::need;
using b88::K;
using b88::I;
namespace detail {
using b88::detail::Group;
using b88::detail::Exclude;
using b88::detail::ptr;
using b88::detail::bf;
using b88::detail::dense;
constexpr auto fp=at::kFloat;
using at::indexing::Slice;
struct Stamp {
    const T* t; U p; uint32_t version;
    void check()const{
        need(ptr(*t)==p && t->_version()==version && !t->requires_grad(),"B97 stale weights");
    }
};
struct Packed { std::array<T,2> qkvg;T ab; };
inline void policy(at::Device d){
    need((d.is_cpu()||d==at::Device(at::kCUDA,0)) && !at::GradMode::is_enabled()
        && !c10::InferenceMode::is_enabled() && at::autocast::is_autocast_enabled(d.type())
        && at::autocast::get_autocast_dtype(d.type())==bf,"B97 policy");
}
inline Group group(const Weights& w,at::Device d,I idx){
    return {w,"confidence_head.pairformer_stack.blocks."+std::to_string(idx)+".",d};
}
inline Packed pack(const Group& g){
    Packed packed;
    for(unsigned k=0;k<2;++k){
        auto h=g.sub(k?"tri_att_end.mha":"tri_att_start.mha");
        std::vector<T> q;
        for(auto name:{"linear_q","linear_k","linear_v","linear_g"})
            q.push_back(h.get(K(name)+".weight",{512,512}));
        // A39: cached concatenation is still FP32; AMP casts at each GEMM.
        packed.qkvg[k]=at::cat(q);
        dense(packed.qkvg[k],{2048,512},g.dev,fp);
    }
    auto pt=g.sub("pair_transition");
    auto w=[&](K key){return pt.get("linear_no_bias_"+key+".weight",{2048,512}).to(bf);};
    packed.ab=at::stack({w("a"),w("b")},1).view({4096,512});
    dense(packed.ab,{4096,512},g.dev,bf);
    return packed;
}
inline T contact(const Weights& w,const T& pair){
    Exclude off(pair);
    auto z=pair.to(fp);
    const Group g{w,"distogram_head.",z.device()};
    auto logits=at::linear(z,g.get("linear.weight",{96,512}),g.get("linear.bias",{96}));
    auto p=at::softmax(logits+logits.transpose(0,1),-1);
    auto cuts=at::linspace(2.25,25.75,95,z.options());
    auto inf=at::full({1},std::numeric_limits<float>::infinity(),z.options());
    return p.index({Slice(),Slice(),at::cat({cuts,inf}).le(8.)}).sum(-1);
}
inline T suffix(const Group& block,T s,const T& z){
    auto g=block.sub("attention_pair_bias"),a=g.sub("attention");
    auto u=g.ln(s,"layernorm_a");
    auto bias=g.linear(g.ln(z,"layernorm_z"),"linear_nobias_z",16).permute({2,0,1});
    auto heads=[](const T& x){return x.view({ode_request::active().n,16,32}).transpose(0,1);};
    auto q=heads(a.linear(u,"linear_q",512,true));
    auto k=heads(a.linear(u,"linear_k",512));
    auto v=heads(a.linear(u,"linear_v",512));
    q=q/std::sqrt(32.);
    auto qf=q.to(fp),kf=k.to(fp),vf=v.to(fp),b=bias.to(fp);
    // As for A84, leave the outer AMP policy active around the SDPA call.
    auto out=at::scaled_dot_product_attention(qf,kf,vf,b,0.,false,1.,false).to(bf);
    auto gate=at::sigmoid(a.linear(u,"linear_g",512)).view({ode_request::active().n,16,32});
    s=s+a.linear((out.transpose(0,1)*gate).reshape({ode_request::active().n,512}),"linear_o",512);
    auto f=block.sub("single_transition");
    auto h=f.ln(s,"layernorm1");
    auto l=f.linear(h,"linear_no_bias_a",2048);
    at::silu_(l);
    auto r=f.linear(h,"linear_no_bias_b",2048);
    r.mul_(l);
    auto delta=at::empty_like(s);
    delta.copy_(f.linear(r,"linear_no_bias",512));
    return s+delta;
}
template<class F>struct Steps {
    F& launch;
    unsigned count=0;
    void issue(const Invocation& op){
        b97::validate(op,count);
        launch(op); // Synchronous submission on current stream; may not retain pointers.
        ++count;
    }
    T ta(const Group& g,const T& packed,const T& base,bool ending){
        dense(base,{ode_request::active().n,ode_request::active().n,512},g.dev,bf);
        auto x=ending?base.transpose(0,1):base;
        auto mask=at::ones({ode_request::active().n,ode_request::active().n},base.options().dtype(at::kBool));
        auto y=at::empty_like(base);
        auto norm=g.sub("layer_norm");
        auto row=b88::detail::row_plan(7,ode_request::active().n,ode_request::active().n*ode_request::active().n,ptr(x),ptr(norm.get("weight",{512})),
                                      ptr(norm.get("bias",{512})),ptr(y));
        if(ending)std::swap(row.args[9],row.args[10]);
        issue(row);
        auto bias=g.linear(y,"linear",16);
        auto q=at::linear(y,packed);
        dense(bias,{ode_request::active().n,ode_request::active().n,16},g.dev,bf);
        dense(q,{ode_request::active().n,ode_request::active().n,2048},g.dev,bf);
        auto h=at::empty_like(base);
        issue(b88::detail::gate_plan(ode_request::active().n,ptr(q),ptr(bias),ptr(mask.view(at::kByte)),ptr(h)));
        auto wo=g.get("mha.linear_o.weight",{512,512}).to(bf);
        auto output=at::empty_like(base);
        // Both residual and destination have transposed logical strides in direction 1.
        // Return the underlying dense allocation, not another transpose/add.
        issue(projection(ptr(h),ptr(wo),ptr(x),ptr(output),ending));
        return output;
    }
    T pair(const Group& g,const Packed& packed,T z){
        {
            Exclude off(z);
            auto cast=g.cast("tri_mul_",20);
            a75::Group mod{cast,g.p};
            z=z+mod.sub("tri_mul_out").tm(z,false);
            z=z+mod.sub("tri_mul_in").tm(z,true);
        }
        if(a88::launch::local_pair(unsigned(z.size(0)))){
            auto result=b88::detail::local_tail(g,z,&packed.qkvg,&packed.ab);
            launch.local_done(count);
            ++count;
            return result;
        }
        z=ta(g.sub("tri_att_start"),packed.qkvg[0],z,false);
        z=ta(g.sub("tri_att_end"),packed.qkvg[1],z,true);
        auto pt=g.sub("pair_transition");
        auto wo=pt.get("linear_no_bias.weight",{512,2048}).to(bf);
        auto gain=pt.get("layernorm1.weight",{512}).to(bf);
        auto beta=pt.get("layernorm1.bias",{512}).to(bf);
        auto flat=z.view({ode_request::active().n*ode_request::active().n,512}),y=at::empty_like(flat);
        auto h=at::empty({ode_request::active().n*ode_request::active().n,2048},z.options());
        auto plan=a84::plan_pt(ode_request::active().n,ptr(z),ptr(gain),ptr(beta),ptr(y),ptr(packed.ab),ptr(h));
        issue(plan.norm);issue(plan.swi);
        auto delta=at::empty_like(flat);
        auto rows=delta.narrow(0,0,ode_request::active().n*ode_request::active().n);
        at::matmul_out(rows,h,wo.t());
        need(delta._version()==1,"B97 PT write count");
        return z+delta.view_as(z);
    }
};
struct Silent {void operator()(I,I,const T&,const T&)const{}};
} // detail

class Model {
    Weights w;
    at::Device d;
    std::vector<detail::Stamp> refs;
    std::array<detail::Packed,4> stacks;
public:
    Model(const Model&)=delete;
    Model& operator=(const Model&)=delete;
    explicit Model(const Weights& src):w(src),d(src.at("distogram_head.linear.weight").device()){
        using namespace detail;
        policy(d);need(w.size()==250,"B97 inventory");
        for(const auto& [k,t]:w){
            need(k.starts_with("confidence_head.")||k.starts_with("distogram_head."),"B97 prefix");
            dense(t,t.sizes().vec(),d,fp);
            refs.push_back({&t,ptr(t),uint32_t(t._version())});
        }
        for(unsigned i=0;i<4;++i)stacks[i]=pack(group(w,d,i));
    }
    template<class F,class Watch=detail::Silent>
    Weights run(const Weights& f,const T& embedded,const T& s,const T& z,const T& coords,
                F& launch,Watch watch={})const{
        using namespace detail;
        policy(d);
        for(auto& r:refs)r.check();
        dense(embedded,{ode_request::active().n,449},d,fp);
        dense(s,{ode_request::active().n,512},d,bf);dense(z,{ode_request::active().n,ode_request::active().n,512},d,bf);
        dense(coords,{5,ode_request::active().atoms,3},d,fp);
        need(!f.contains("structural_pair_attn_bias")&&!f.contains("residue_level_token_index"),"B97 residue fields");
        auto index=[&](const K& key){
            auto t=f.at(key);
            dense(t,{ode_request::active().atoms},d,at::kLong);
            return t;
        };
        auto token=index("atom_to_token_idx"),slot=index("atom_to_tokatom_idx");
        auto rep=index("distogram_rep_atom_mask");
        if(f.contains("structural_distogram_rep_atom_mask")){
            auto candidate=index("structural_distogram_rep_atom_mask");
            if(candidate.sum().template item<I>()==ode_request::active().n)rep=candidate;
        }
        auto selected=rep.to(at::kBool);
        auto ok=(selected.sum()==ode_request::active().n)&token.ge(0).all()&token.lt(ode_request::active().n).all()&slot.ge(0).all()&slot.lt(24).all();
        need(ok.template item<bool>(),"B97 indices");
        Group c{w,"confidence_head.",d};
        Weights pred;
        pred.emplace("contact_probs",contact(w,z));
        auto single=c.ln(s.clamp(-512.,512.),"input_strunk_ln");
        auto xyz=coords.index({Slice(),selected,Slice()});
        auto l=c.linear(embedded,"linear_no_bias_s1",512).unsqueeze(0);
        auto r=c.linear(embedded,"linear_no_bias_s2",512).unsqueeze(1);
        auto base=(l+r)+z;
        Steps<F> op{launch};
        std::vector<T> ld,ae,de,res;
        auto lower=c.get("lower_bins",{39}),upper=c.get("upper_bins",{39});
        auto ld_w=c.get("plddt_weight",{24,512,50}),res_w=c.get("resolved_weight",{24,512,2});
        for(I sample=0;sample<5;++sample){
            T distance;
            {
                Exclude off(coords);
                auto pos=xyz[sample];
                distance=at::cdist(pos,pos).unsqueeze(-1);
            }
            auto bins=distance.gt(lower)*distance.lt(upper).to(fp);
            auto zi=base+c.linear(bins,"linear_no_bias_d",512);
            zi=zi+c.linear(distance,"linear_no_bias_d_wo_onehot",512);
            auto si=single;
            for(I i=0;i<4;++i){
                auto g=group(w,d,i);
                zi=op.pair(g,stacks[i],zi);
                si=suffix(g,si,zi);
                watch(sample,i,si,zi);
            }
            auto zu=zi.to(fp),su=si.to(fp);
            Exclude off(zu);
            const a75::Group post{w,c.p};
            ae.push_back(post.linear(post.ln(zu,"pae_ln"),"linear_no_bias_pae"));
            de.push_back(post.linear(post.ln(zu+zu.transpose(0,1),"pde_ln"),"linear_no_bias_pde"));
            auto atom=su.index({token,Slice()});
            ld.push_back(at::einsum("...nc,ncb->...nb",{post.ln(atom,"plddt_ln"),ld_w.index({slot})}));
            res.push_back(at::einsum("...nc,ncb->...nb",{post.ln(atom,"resolved_ln"),res_w.index({slot})}));
        }
        need(op.count==(a88::launch::local_pair(unsigned(z.size(0)))?20u:160u),"B97 launches");
        pred.emplace("plddt",at::stack(ld));pred.emplace("pae",at::stack(ae));
        pred.emplace("pde",at::stack(de));pred.emplace("resolved",at::stack(res));
        return pred;
    }
};
template<class F>
Weights run(const Weights& w,const Weights& f,const T& embedded,const T& s,const T& z,const T& coords,F& issue){
    return Model(w).run(f,embedded,s,z,coords,issue);
}
} // b97
