#pragma once
// MSA post-TM only. Requires current P1 split KVQG head-write=reverse,
// implicit mask, no external bias, one qualified SM80 stream and no capture.
// Derivation: A39 CAP24, B88, project p1_ta_system and p1_pt_group.
#include <b88_aux.hpp>
#include "b114_plan.hpp"

namespace b106 {
using b66::T;
using b66::Weights;
using b66::D;
using b66::need;
using a84::Invocation;
using a84::U;
using I=int64_t;
namespace detail {
using b88::detail::bf;
using b88::detail::ptr;
using b88::detail::dense;
using b88::detail::Exclude;
using b88::detail::Group;

template<class Issue> struct Steps {
    Issue& issue;
    unsigned n;
    b114::Geo geo;
    T row(const Group& g,const T& x,bool flat){
        I r=x.numel()/512;
        if(flat)need(x.dim()==2 && x.sizes().equals(D{r,512}) &&
            x.storage_offset()%(524288ll*512)==0 && x.storage_offset()+x.numel()<=I(n)*n*512 &&
            x.device()==g.dev && x.scalar_type()==bf && x.is_contiguous(),"PT interval");
        else dense(x,{n,n,512},g.dev,bf);
        auto w=g.get("weight",{512}),b=g.get("bias",{512});
        if(flat){w=w.to(bf);b=b.to(bf);}
        auto out=at::empty_like(x);
        issue(geo.row(512,flat,r,ptr(x),ptr(w),ptr(b),ptr(out),!flat));
        return out;
    }
    T attention(const Group& g,const T& x){
        auto mask=at::ones({n,n},x.options().dtype(at::kBool));
        const I m=geo.m,pitch=geo.t*64;
        auto part=[&](const char* key){
            return g.get(key,{512,512}).view({16,32,512});
        };
        auto packed=geo.guarded()?
            at::cat({part("mha.linear_q.weight"),part("mha.linear_k.weight"),
                     part("mha.linear_v.weight"),part("mha.linear_g.weight")},0).view({2048,512}):
            at::stack({part("mha.linear_k.weight"),part("mha.linear_v.weight"),
                              part("mha.linear_q.weight"),part("mha.linear_g.weight")},1)
                         .view({2048,512});
        auto y=row(g.sub("layer_norm"),x,false);
        auto bias=[&](){
            Exclude disable(x);
            return at::mm(g.get("linear.weight",{16,512}).to(bf),y.view({m,512}).t()).view({16,n,n});
        }();
        dense(bias,{16,n,n},g.dev,bf);
        T tiles,dst;
        geo.bands([&](I first,I r){
            auto mat=at::linear(y.narrow(0,first,r),packed);
            dense(mat,{r,n,2048},g.dev,bf);
            need(mat.storage().nbytes()==size_t(r*n)*4096,"KVQG slab allocation");
            auto out=at::empty({r,n,512},x.options());
            auto valid=mask.narrow(0,first,r).view(at::kByte);
            need(valid.is_contiguous() && ptr(valid)==ptr(mask)+first*n,"implicit ones rows");
            if(geo.tiled_msa() && first+r<n){
                if(!first){
                    tiles=at::empty({16,pitch,pitch},x.options());
                    issue(geo.tiled_pack(ptr(bias),ptr(tiles)));
                }
                geo.paired(first,r,ptr(mat),ptr(tiles),ptr(valid),ptr(out),
                    [&](const Invocation& v){issue(v);});
            }else if(geo.guarded()){
                if(geo.tiled_msa())tiles.reset();
                auto raw=at::empty_like(out);
                issue(geo.guarded_core(r,ptr(mat),ptr(bias),ptr(valid),ptr(raw)));
                issue(geo.guarded_gate(r,ptr(raw),ptr(mat),ptr(out)));
            }else{
                if(!first){
                    tiles=at::empty({16,pitch,pitch},x.options());
                    issue(geo.pack(ptr(bias),ptr(tiles)));
                }
                // Issued only for the admitted implicit-ones direct61 path.
                // The original member also takes packed K/base, tile, out; no mask pointer.
                issue(geo.gate(first,ptr(mat),ptr(tiles),ptr(out)));
            }
            mat.reset();
            auto piece=g.linear(out,"mha.linear_o",512);
            if(!first)dst=piece.new_empty({n,n,512});
            dst.narrow(0,first,r).copy_(piece);
        });
        need(unsigned(dst._version())==b114::ceildiv(n,geo.slab),"TA assembly version");
        return dst;
    }
    T transition(const Group& g,const T& z){
        const I m=geo.m;
        auto ab=at::stack({g.get("linear_no_bias_a.weight",{2048,512}).to(bf),
                           g.get("linear_no_bias_b.weight",{2048,512}).to(bf)},1).view({4096,512});
        auto dst=at::empty({m,512},z.options());
        auto wo=g.get("linear_no_bias.weight",{512,2048}).to(bf);
        geo.slices(geo.m,524288,[&](I first,I length){
            auto y=row(g.sub("layernorm1"),z.view({m,512}).narrow(0,first,length),true);
            auto h=at::empty({length,2048},z.options());
            issue(geo.swi(length,ptr(y),ptr(ab),ptr(h)));
            y.reset();
            auto slice=dst.narrow(0,first,length);
            at::matmul_out(slice,h,wo.t());
        });
        need(unsigned(dst._version())==b114::ceildiv(geo.m,524288),"MSA PT version");
        return dst.view_as(z);
    }
    T execute(const Weights& w,T z,unsigned block){
        Group local{w,"",z.device()};
        for(auto name:{"tri_att_start","tri_att_end"}){
            auto delta=attention(local.sub(name),z);
            z=(z+delta).transpose(0,1).contiguous();
        }
        need(block<4,"MSA PT block");
        auto out=z+transition(local.sub("pair_transition"),z);
        dense(out,{n,n,512},local.dev,bf);
        need(!out._version(),"MSA completion");
        return out;
    }
};
} // detail

template<class Issue> T run(const Weights& w,T z,Issue&& issue,unsigned block){
    need(z.defined() && z.dim()==3 && z.device()==at::Device(at::kCUDA,0) &&
         !at::GradMode::is_enabled() && !c10::InferenceMode::is_enabled() &&
         at::autocast::is_autocast_enabled(at::kCUDA) &&
         at::autocast::get_autocast_dtype(at::kCUDA)==detail::bf,"MSA P1 CUDA context");
    const I n=z.size(0);
    b114::Geo geo(n);
    detail::dense(z,{n,n,512},z.device(),detail::bf);
    return detail::Steps<Issue>{issue,unsigned(n),geo}.execute(w,std::move(z),block);
}
} // b106
