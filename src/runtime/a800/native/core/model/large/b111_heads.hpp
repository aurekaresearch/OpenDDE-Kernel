#include "geometry.hpp"
#pragma once
// A39 large residue confidence, stock35fe + CAP24. Fixed admitted session;
// not a graph, no policy changes, no fallback after partial submission.
#include <b88_aux.hpp>
#include "b111_launch.hpp"
#include <limits>
#include <iostream>
namespace b111 {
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
        need(ptr(*t)==p && t->_version()==version && !t->requires_grad(),"B111 stale weights");
    }
};
struct Packed { std::array<T,2> qkvg;T ab; };
inline void policy(at::Device d){
    need((d.is_cpu()||d==at::Device(at::kCUDA,0)) && !at::GradMode::is_enabled()
        && !c10::InferenceMode::is_enabled() && at::autocast::is_autocast_enabled(d.type())
        && at::autocast::get_autocast_dtype(d.type())==bf,"B111 policy");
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
inline T suffix(const Group& block,T s,const T& norm_z){
    const I n=s.size(0);
    auto g=block.sub("attention_pair_bias"),a=g.sub("attention");
    auto u=g.ln(s,"layernorm_a");
    auto bias=g.linear(norm_z,"linear_nobias_z",16).permute({2,0,1});
    auto heads=[n](const T& x){return x.view({n,16,32}).transpose(0,1);};
    auto q=heads(a.linear(u,"linear_q",512,true));
    auto k=heads(a.linear(u,"linear_k",512));
    auto v=heads(a.linear(u,"linear_v",512));
    q=q/std::sqrt(32.);
    auto qf=q.to(fp),kf=k.to(fp),vf=v.to(fp),b=bias.to(fp);
    // As for A84, leave the outer AMP policy active around the SDPA call.
    auto out=at::scaled_dot_product_attention(qf,kf,vf,b,0.,false,1.,false).to(bf);
    auto gate=at::sigmoid(a.linear(u,"linear_g",512)).view({n,16,32});
    s=s+a.linear((out.transpose(0,1)*gate).reshape({n,512}),"linear_o",512);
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
// Same BF16 bit layout as p1_bias64_bf16, without a padded plane temporary.
// Each rectangle splits two axes; no flattening of non-contiguous dimensions.
inline void pack_tiles(const Plan& p,const T& bias,T& dst){
    const I n=p.tm.n,t=p.tm.t,full=t-1,last=n-full*64;
    need(p.local_tiles && t%16==0 && full>0 && last>0 && last<=64,"aligned pack domain");
    dense(bias,{16,n,n},bias.device(),bf);
    dense(dst,{16,t*64,t*64},bias.device(),bf);
    p.tm.spans({{ptr(bias),U(n*n)*32},{ptr(dst),U(t*t)*4096*32}});
    auto tiles=dst.view({16,t,t,64,64});
    tiles.fill_(-std::numeric_limits<float>::infinity());
    for(int y=0;y<2;++y)for(int x=0;x<2;++x){
        const I h=y?last:64,w=x?last:64,ny=y?1:full,nx=x?1:full;
        const I i=y?full:0,j=x?full:0;
        auto src=bias.narrow(1,64*i,ny*h).narrow(2,64*j,nx*w);
        auto out=tiles.narrow(1,i,ny).narrow(2,j,nx).narrow(3,0,h).narrow(4,0,w);
        out.copy_(src.view({16,ny,h,nx,w}).transpose(2,3));
    }
}
template<class F>struct Steps {
    F& launch;
    const Plan plan;
    unsigned count=0,local_packs=0;
    void issue(std::initializer_list<U> operands){
        static_assert(std::is_same_v<std::invoke_result_t<F&,const Invocation&>,void>);
        const auto op=plan.call(count,operands);
        plan.check(op,count);
        launch(op);
        ++count;
    }
    T tm(const Group& g,const T& z,bool incoming){
        const I n=plan.tm.n,p=plan.tm.p;
        dense(z,{n,n,512},g.dev,bf);
        // Keep every submit under owner AMP; scope exclusions to the ATen math.
        auto matrix=[&](K key){return g.get(key+".weight",{512,512}).to(bf);};
        auto affine=[&](K key){return ptr(g.get("layer_norm_"+key,{512}));};
        auto xin=at::empty({p*p,512},z.options());
        T xo;
        {
            auto x=at::empty({512,p,p},z.options());
            {
                auto ab=at::empty({1024,p,p},z.options());
                if(!plan.span){
                    ab.narrow(1,n,p-n).zero_();
                    ab.narrow(2,n,p-n).zero_();
                }
                issue({ptr(z),affine("in.weight"),affine("in.bias"),ptr(xin)});
                auto packed=[&](){
                    Exclude guard(z);
                    auto pg=at::stack({matrix("linear_a_p"),matrix("linear_a_g"),
                                       matrix("linear_b_p"),matrix("linear_b_g")},1);
                    return pg.view({512,2,2,512}).transpose(0,1).contiguous().view({2048,512});
                }();
                issue({ptr(xin),ptr(packed),ptr(plan.span?xin:z),ptr(ab)});
                auto a=ab.narrow(0,0,512),b=ab.narrow(0,512,512);
                Exclude guard(z);
                if(incoming)at::matmul_out(x,a.transpose(1,2),b);
                else at::matmul_out(x,a,b.transpose(1,2));
            }
            xo=at::empty_like(xin);
            issue({ptr(x),affine("out.weight"),affine("out.bias"),ptr(xo)});
        }
        auto wo=matrix("linear_z"),wg=matrix("linear_g");
        auto out=at::empty_like(z);
        issue({ptr(xo),ptr(xin),ptr(z),ptr(wo),ptr(wg),ptr(out)});
        return out; // RESIDUAL=true: no separate z + update
    }
    T ta(const Group& g,const T& packed,const T& base,bool ending){
        const I n=plan.tm.n,pitch=plan.tm.t*64;
        dense(base,{n,n,512},g.dev,bf);
        auto x=ending?base.transpose(0,1):base;
        auto h=[&](){
            auto mask=at::ones({n,n},base.options().dtype(at::kBool));
            auto y=at::empty_like(base);
            auto norm=g.sub("layer_norm");
            issue({ptr(x),ptr(norm.get("weight",{512})),ptr(norm.get("bias",{512})),ptr(y)});
            auto bias=[&](){
                Exclude guard(x);
                return at::mm(g.get("linear.weight",{16,512}).to(bf),y.view({n*n,512}).t()).view({16,n,n});
            }();
            if(plan.tm.split_confidence()){
                dense(y,{n,n,512},g.dev,bf);
                dense(bias,{16,n,n},g.dev,bf);
                auto joined=at::empty_like(base);
                auto tiled=at::empty({16,pitch,pitch},base.options());
                issue({ptr(bias),ptr(tiled)});
                plan.tm.bands([&](I first,I rows){
                    auto q=at::linear(y.narrow(0,first,rows),packed);
                    dense(q,{rows,n,2048},g.dev,bf);
                    auto valid=mask.narrow(0,first,rows).view(at::kByte);
                    auto dst=joined.narrow(0,first,rows);
                    need(valid.is_contiguous() && ptr(valid)==ptr(mask)+first*n &&
                         dst.is_contiguous() && ptr(dst)==ptr(joined)+first*n*1024 &&
                         U(rows)==plan.batches(count),"confidence band pointers");
                    if(first+rows<n || plan.tm.wide_aligned()){
                        plan.tm.paired(first,rows,ptr(q),ptr(tiled),ptr(valid),ptr(dst),
                            [&](const Invocation& v){
                                const auto& a=v.args;
                                need(plan.tiled(count) && plan.batches(count)==rows &&
                                     a[27]==plan.tm.half_rows(rows,plan.lane(count)%2),"confidence pair");
                                issue({a[0],a[3],a[4],a[5]});
                            });
                        return;
                    }
                    tiled.reset();
                    auto raw=at::empty({rows,n,512},base.options());
                    issue({ptr(q),ptr(bias),ptr(valid),ptr(raw)});
                    issue({ptr(raw),ptr(q),ptr(dst)});
                });
                return joined; // single contiguous O input, no extra assembly copy
            }
            auto q=at::linear(y,packed);
            y.reset();
            dense(bias,{16,n,n},g.dev,bf);
            dense(q,{n,n,2048},g.dev,bf);
            auto output=at::empty_like(base);
            if(plan.tm.guarded()){
                auto raw=at::empty_like(output);
                issue({ptr(q),ptr(bias),ptr(mask.view(at::kByte)),ptr(raw)});
                issue({ptr(raw),ptr(q),ptr(output)});
                return output;
            }
            auto tiles=at::empty({16,pitch,pitch},base.options());
            if(plan.local_tiles){
                need(plan.logical_slot(count)==(ending?14u:10u) &&
                     local_packs==2*(count/plan.per_block)+unsigned(ending),"confidence tile order");
                pack_tiles(plan,bias,tiles);
                ++local_packs;
            }else issue({ptr(bias),ptr(tiles)});
            issue({ptr(q),ptr(tiles),ptr(mask.view(at::kByte)),ptr(output)});
            return output;
        }();
        auto wo=g.get("mha.linear_o.weight",{512,512}).to(bf);
        auto output=at::empty_like(base);
        issue({ptr(h),ptr(wo),ptr(x),ptr(output)});
        return output;
    }
    T pair(const Group& g,const Packed& packed,T z){
        const I m=plan.tm.m;
        z=tm(g.sub("tri_mul_out"),z,false);
        z=tm(g.sub("tri_mul_in"),z,true);
        z=ta(g.sub("tri_att_start"),packed.qkvg[0],z,false);
        z=ta(g.sub("tri_att_end"),packed.qkvg[1],z,true);
        auto pt=g.sub("pair_transition");
        auto wo=pt.get("linear_no_bias.weight",{512,2048}).to(bf);
        auto gain=pt.get("layernorm1.weight",{512}).to(bf);
        auto beta=pt.get("layernorm1.bias",{512}).to(bf);
        auto flat=z.view({m,512}),delta=at::empty_like(flat);
        plan.tm.slices(plan.tm.m,524288,[&](I start,I len){
            auto sub=flat.narrow(0,start,len);
            auto y=at::empty_like(sub);
            auto h=at::empty({len,2048},z.options());
            issue({ptr(sub),ptr(gain),ptr(beta),ptr(y)});
            issue({ptr(y),ptr(packed.ab),ptr(h)});
            y.reset();
            auto rows=delta.narrow(0,start,len);
            at::matmul_out(rows,h,wo.t());
        });
        need(unsigned(delta._version())==b114::ceildiv(plan.tm.m,524288),"confidence PT write count");
        return z+delta.view_as(z);
    }
    T row_z(const Group& g,const T& z){
        auto a=g.sub("attention_pair_bias.layernorm_z");
        auto gamma=a.get("weight",{512}).to(bf),beta=a.get("bias",{512}).to(bf);
        auto out=at::empty_like(z);
        issue({ptr(z),ptr(gamma),ptr(beta),ptr(out)});
        return out;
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
        policy(d);need(w.size()==250,"B111 inventory");
        for(const auto& [k,t]:w){
            need(k.starts_with("confidence_head.")||k.starts_with("distogram_head."),"B111 prefix");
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
        need(s.dim()==2 && s.size(0)>0 && ode_request::residue_capacity(s.size(0)) && coords.dim()==3 &&
             coords.size(1)>=s.size(0) && coords.size(1)<=16384,"B111 geometry");
        const I n=s.size(0),atoms=coords.size(1);
        const Plan plan{unsigned(n)};
        dense(embedded,{n,449},d,fp);
        dense(s,{n,512},d,bf);dense(z,{n,n,512},d,bf);
        dense(coords,{5,atoms,3},d,fp);
        need(!f.contains("structural_pair_attn_bias")&&!f.contains("residue_level_token_index"),"B111 residue fields");
        auto index=[&](const K& key){
            auto t=f.at(key);
            dense(t,{atoms},d,at::kLong);
            return t;
        };
        auto token=index("atom_to_token_idx"),slot=index("atom_to_tokatom_idx");
        auto rep=index("distogram_rep_atom_mask");
        if(f.contains("structural_distogram_rep_atom_mask")){
            auto candidate=index("structural_distogram_rep_atom_mask");
            if(candidate.sum().template item<I>()==n)rep=candidate;
        }
        auto selected=rep.to(at::kBool);
        auto ok=(selected.sum()==n)&token.ge(0).all()&token.lt(n).all()&slot.ge(0).all()&slot.lt(24).all();
        need(ok.template item<bool>(),"B111 indices");
        Group c{w,"confidence_head.",d};
        Weights pred;
        pred.emplace("contact_probs",contact(w,z));
        auto single=c.ln(s.clamp(-512.,512.),"input_strunk_ln");
        auto xyz=coords.index({Slice(),selected,Slice()});
        auto l=c.linear(embedded,"linear_no_bias_s1",512).unsqueeze(0);
        auto r=c.linear(embedded,"linear_no_bias_s2",512).unsqueeze(1);
        auto base=(l+r)+z;
        Steps<F> op{launch,plan};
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
                si=suffix(g,si,op.row_z(g,zi));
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
        need(op.count==plan.per_seed && op.local_packs==(plan.local_tiles?40u:0u),"B111 launches");
        if(plan.local_tiles)std::cout<<"CONFIDENCE_TILE_COPY "<<op.local_packs<<" "<<op.count<<"\n";
        pred.emplace("plddt",at::stack(ld));pred.emplace("pae",at::stack(ae));
        pred.emplace("pde",at::stack(de));pred.emplace("resolved",at::stack(res));
        return pred;
    }
};
template<class F>
Weights run(const Weights& w,const Weights& f,const T& embedded,const T& s,const T& z,const T& coords,F& issue){
    return Model(w).run(f,embedded,s,z,coords,issue);
}
} // b111
