#pragma once
// Project CPU input embedding, with original local-window attention order.
#include <a75_aux.hpp>
#include <b75_template.hpp>
namespace host76 {
using namespace a75;
using Trace=std::map<Key,Key>;
inline Key bits(const T& t) {
    auto x=t.contiguous();
    return b47::digest_bytes({static_cast<const char*>(x.const_data_ptr()),x.nbytes()});
}
inline T positions(const Weights& f){
    auto equal=[&](Key k){auto x=f.at(k);return x.unsqueeze(1).eq(x.unsqueeze(0));};
    auto code=[&](Key k,I bound,const T& valid){
        auto x=f.at(k);
        auto delta=(x.unsqueeze(1)-x.unsqueeze(0)+bound).clamp(0,bound*2);
        return at::one_hot(delta.masked_fill(valid.logical_not(),bound*2+1),bound*2+2);
    };
    auto chain=equal("asym_id"),entity=equal("entity_id");
    return at::cat({code("residue_index",32,chain),
                    code("token_index",32,chain.logical_and(equal("residue_index"))),
                    entity.unsqueeze(2).to(at::kLong),code("sym_id",2,entity)},2).to(at::kFloat);
}
inline T bias_linear(const Group& g,const T& x,const Key& k) {
    return at::linear(x,g.w.at(g.path+k+".weight"),g.w.at(g.path+k+".bias"));
}
inline T adaptive(const Group& g,const T& x,const T& c) {
    auto norm=at::layer_norm(x,{128});
    auto control=at::layer_norm(c,{128},g.w.at(g.path+"layernorm_s.weight"));
    return at::sigmoid(bias_linear(g,control,"linear_s"))*norm+g.linear(control,"linear_nobias_s");
}
struct Slabs {
    I count,groups,extra;
    explicit Slabs(I n):count(n),groups((n+31)/32),extra(groups*32-n) {}
    T q(const T& x)const {
        auto v=at::constant_pad_nd(x,{0,0,0,extra});
        return v.unflatten(-2,{groups,32});
    }
    T k(const T& x)const {
        return at::constant_pad_nd(x,{0,0,48,48+extra}).unfold(-2,128,32).transpose(-2,-1);
    }
    T layer(const Group& g,const T& prev,const T& c,const T& pair,const T& padding)const {
        auto block=g.sub("attention_pair_bias");
        auto a=adaptive(block.sub("layernorm_a"),prev,c);
        auto kv=adaptive(block.sub("layernorm_kv"),a,c);
        auto z=at::layer_norm(pair,{16},block.w.at(block.path+"layernorm_z.weight"));
        auto bias=block.linear(z,"linear_nobias_z").permute({3,0,1,2});
        auto att=block.sub("attention");
        auto heads=[&](T v){return v.view({count,4,32}).transpose(0,1);};
        T queries=q(heads(bias_linear(att,a,"linear_q"))/std::sqrt(32.0));
        T keys=k(heads(att.linear(kv,"linear_k")));
        T values=k(heads(att.linear(kv,"linear_v")));
        auto out=at::scaled_dot_product_attention(queries,keys,values,padding+bias,0.,false,1.,false);
        out=out.reshape({4,-1,32}).narrow(1,0,count).transpose(0,1);
        auto gated=out*at::sigmoid(att.linear(a,"linear_g")).view({count,4,32});
        auto y=at::sigmoid(bias_linear(block,c,"linear_a_last"))*
               att.linear(gated.flatten(1),"linear_o")+prev;
        auto ff=g.sub("conditioned_transition_block");
        auto u=adaptive(ff.sub("adaln"),y,c);
        auto hidden=at::silu(ff.linear(u,"linear_nobias_a1"))*ff.linear(u,"linear_nobias_a2");
        return at::sigmoid(bias_linear(ff,c,"linear_s"))*ff.linear(hidden,"linear_nobias_b")+y;
    }
};
inline T embed(const Weights& w,const Weights& f,I n,Trace& tr){
    b75::policy();
    const auto& ids=f.at("atom_to_token_idx");
    const I a=ids.numel();
    need(n>=2 && n<=128 && a>=n && a<=2048,"input bounds");
    const Slabs windows(a);
    auto field=[&](const Key& name,D shape,at::ScalarType type=at::kLong){
        auto t=f.at(name);
        b75::tensor(t,shape,type);
        return t;
    };
    field("atom_to_token_idx",{a});
    need(ids.min().item<I>()==0 && ids.max().item<I>()==n-1,"atom assignment");
    Group g{w,"input_embedder.atom_attention_encoder."};
    auto mask=field("ref_mask",{a}).view({a,1});
    auto tags=at::cat({mask,field("ref_element",{a,128}),
                      field("ref_atom_name_chars",{a,4,64}).flatten(1)},1).to(at::kFloat);
    auto c=g.linear(field("ref_pos",{a,3},at::kFloat),"linear_no_bias_ref_pos")+
           g.linear(at::asinh(field("ref_charge",{a})).view({a,1}),"linear_no_bias_ref_charge");
    c=(c+g.linear(tags,"linear_no_bias_f"))*mask;
    auto valid=field("pad_info.mask_trunked",{32,windows.groups,128},at::kBool).transpose(0,1);
    auto d=field("d_lm",{windows.groups,32,128,3},at::kFloat);
    auto v=field("v_lm",{windows.groups,32,128,1},at::kBool);
    auto p=g.linear(d,"linear_no_bias_d")*v*valid.unsqueeze(-1);
    p=p+g.linear(at::reciprocal(d.pow(2).sum(-1,true)+1),"linear_no_bias_invd")*v;
    p=p+g.linear(v.to(at::kFloat),"linear_no_bias_v");
    auto ctx=p+g.linear(at::relu(windows.q(c).unsqueeze(-2)),"linear_no_bias_cl")+
               g.linear(at::relu(windows.k(c).unsqueeze(-3)),"linear_no_bias_cm");
    auto h=ctx;
    for(int i:{1,3,5})h=g.linear(at::relu(h),"small_mlp."+std::to_string(i));
    auto pair=at::empty_like(p);
    pair.copy_(ctx+h);
    T q=c.clone();
    tr["condition"]=bits(c); tr["q0"]=bits(q); tr["pair"]=bits(pair);
    auto pad=at::zeros_like(valid,at::TensorOptions().dtype(at::kFloat))
                   .masked_fill(valid.logical_not(),-1.e10).unsqueeze(0);
    for(int i=0;i<3;++i){
        auto m=g.sub("atom_transformer.diffusion_transformer.blocks."+std::to_string(i));
        q=windows.layer(m,q,c,pair,pad);
        tr["block"+std::to_string(i)]=bits(q);
    }
    auto projected=at::relu(g.linear(q,"linear_no_bias_q"));
    auto denom=at::zeros({n},q.options());
    denom.scatter_add_(0,ids,at::ones({a},q.options()));
    need(denom.min().item<float>()>=1,"empty group");
    auto token=at::zeros({n,384},q.options());
    token.scatter_add_(0,ids.unsqueeze(1).expand({a,384}),projected);
    token.div_(denom.unsqueeze(1));
    tr["tokens"]=bits(token);
    auto s=at::cat({token,field("restype",{n,32},at::kFloat),field("profile",{n,32},at::kFloat),
                    field("deletion_mean",{n},at::kFloat).reshape({n,1})},1);
    need(at::isfinite(s).all().item<bool>(),"embedding finite");
    tr["embedded"]=bits(s);
    return s;
}
}
