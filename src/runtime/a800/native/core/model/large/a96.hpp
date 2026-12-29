#include "geometry.hpp"
#include <ATen/DeviceAccelerator.h>
#pragma once
#include "a93_sample.hpp"
#include "b77_expand.hpp"
#ifdef ODE91_CUDA
#include "a96_local.hpp"
#include "b93_device.hpp"
#include "b94_outer.hpp"
#else
#include "denoiser.hpp"
#endif
namespace a96 {
using b66::need;
using b66::Weights;
using b66::T;
using Key=std::string;
using I=int64_t;
#ifdef ODE91_CUDA
namespace {
// This private process has one admitted device, two consecutive seeds and no
// recovery. Keep all graph modules and packed weights alive until synchronized.
[[noreturn]] inline void fatal(){
    try{throw;}
    catch(const std::exception& x){std::cerr<<"denoiser failed "<<x.what()<<std::endl;}
    catch(...){std::cerr<<"denoiser failed"<<std::endl;}
    std::_Exit(3);
}
struct Net {
    Weights w,outer;
    b93::Device conditioning;
    std::shared_ptr<b94::Device> dev;
    Images images;
    std::vector<a95::Pack> local;
    std::shared_ptr<const b94::Packed> packed;
    const bool reduce;
    unsigned seeds=0;
    Net(Weights params,const Key& dir):w(std::move(params)),conditioning(dir),
        dev(std::make_shared<b94::Device>(dir)),images(dir),reduce(a84::device_policy()){
        Weights token;
        for(const auto& [k,v]:w){
            if(k.starts_with("diffusion_module.diffusion_transformer."))token.emplace(k,v);
            else if(!k.starts_with("diffusion_module.atom_attention_") &&
                    !k.starts_with("diffusion_module.diffusion_conditioning."))outer.emplace(k,v);
        }
        need(w.size()==768 && token.size()==552 && outer.size()==3,"network scope");
        local=a95::prepare(w,at::Device(at::kCUDA,0));
        packed=std::make_shared<const b94::Packed>(token);
    }
    void close(){
        try{
            need(seeds==2 && reduce==a84::device_policy(),"sampling coverage");
            dev->close();
            conditioning.close();
            images.close();
        }catch(...){fatal();}
    }
};
struct Active {
    Net& net;
    const b77::Result& y;
    b93::Cache cache;
    b94::Session token;
    Side enc,dec;

    static b93::Cache consume(Net& n,b77::Result& post) {
        auto result=b93::detail::prepare(n.w,post.fields,post.z,n.conditioning,false,true);
        // The application owns this fresh result. Its last reader and any
        // later reuse of the freed allocation are on the default stream.
        auto& z=post.z;
        auto before=at::accelerator::getDeviceStats(0);
        const bool exclusive=z.use_count()==1 && z.storage().unique() &&
            !z.is_view() && z.is_contiguous() && z.storage_offset()==0 &&
            z.nbytes()==z.storage().nbytes() && z.is_cuda() && !z.requires_grad() &&
            z.scalar_type()==at::kBFloat16 && z.dim()==3 &&
            z.size(0)==z.size(1) && z.size(2)==512;
        const auto bytes=z.nbytes();
        const bool retire=exclusive && true;
        if(retire)z.reset();
        auto after=at::accelerator::getDeviceStats(0);
        std::fprintf(stderr,"LIFE20 %d %d %llu %lld %lld %lld %lld\n",
            int(exclusive),int(retire),(unsigned long long)bytes,
            (long long)before.allocated_bytes[0].current,
            (long long)after.allocated_bytes[0].current,
            (long long)after.allocated_bytes[0].peak,
            (long long)after.reserved_bytes[0].peak);
        return result;
    }
    Active(Net& n,b77::Result& post):net(n),y(post),
        cache(consume(n,post)),
        token(n.dev,n.packed,cache.pair_z,y.fields.at("structural_pair_attn_bias")),
        enc(n.local,n.images,0),dec(n.local,n.images,3){}
    T step(const T& noisy,const T& sigma){
        const auto& ids=y.fields.at("atom_to_token_idx");
        auto scaled=noisy/at::sqrt(256.+sigma.pow(2)).view({5,1,1});
        auto single=b93::single(net.w,sigma,y.s_inputs,y.s);
        auto skip=a95::encode(net.w,ids,cache,y.s,scaled,enc);
        auto act=b94::assemble(net.outer,skip.tokens,single);
        auto final=b94::finish(net.outer,token.step(act,single));
        auto update=a95::decode(net.w,ids,skip,final,dec);
        auto denom=1.+(sigma/16.).view({5,1,1}).pow(2);
        return at::reciprocal(denom)*noisy+(sigma.view({5,1,1})/at::sqrt(denom))*update;
    }
    void close(){
        auto c=token.counts();
        need(c.eager==1 && c.warm==2 && c.capture==1 && c.replay==24,"token graph counts");
        enc.close();token.close();dec.close();
        unsigned pass=++net.seeds;
        const auto pair=ode_request::active().pair_ln_counts();
        const auto issued=net.conditioning.submitted();
        need(pass<=2 && net.images.launches==192*pass &&
             issued[21]==ode_request::active().atom_ln()*pass &&
             issued[40]==pair.unaligned*pass && issued[120]==pair.aligned*pass,"sampling atom and cache submissions");
        auto counts=net.dev->submitted();
        for(unsigned i=27;i<=31;i++){
            const auto per=(i==27 || i==28 || i==30)?2u:1u;
            need(counts[i]==96*per*pass,"token submission counts");
        }
        std::cout<<"GRAPH "<<pass<<" 1 2 1 24 192 768 "<<(ode_request::active().atom_ln()+ode_request::active().pair_ln())<<"\n";
    }
};
}
#else
using Net=host79::Network;
struct Active {
    const Net& net;
    const b77::Result& y;
    host79::Cache store;
    struct Planes {T pair_z,p_lm,c_l;} cache;
    Active(Net& n,const b77::Result& post):net(n),y(post),store(n,y.fields,y.z),
        cache{store.pair,store.atom.pair,store.atom.cond}{}
    T step(const T& noisy,const T& sigma){
        return host79::denoise(net,store,y.fields,y.s_inputs,y.s,noisy,sigma);
    }
    void close(){}
};
#endif
template<class Hash>
T run(Net& net,b77::Result& post,Hash hash,bool proof){
    // In case of a device error the Active object must outlive the catch.
    std::unique_ptr<Active> active;
    try{
        active=std::make_unique<Active>(net,post);
        const auto& c=active->cache;
        auto fingerprint=[&](){
            return std::map<Key,Key>{{"inputs",hash(post.s_inputs)},{"s",hash(post.s)},
                     {"bias",hash(post.fields.at("structural_pair_attn_bias"))},{"pair",hash(c.pair_z)},
                     {"p",hash(c.p_lm)},{"c",hash(c.c_l)}};
        };
        auto before=proof?fingerprint():std::map<Key,Key>{};
        for(const auto& [k,v]:before)std::cout<<"CACHE "<<k<<" "<<v<<"\n";
        int steps=0,observations=0;
        auto call=[&](const T& noisy,const T& sigma){
            need(steps<25 && steps==observations,"denoiser order");
            auto clean=active->step(noisy,sigma);
            if(proof)std::cout<<"STEP "<<steps<<" "<<hash(noisy)<<" "<<hash(sigma)<<" "<<hash(clean)<<"\n";
            ++steps;
            return clean;
        };
        auto observe=[&](I i,const T&,const T&,const T&,const T&,const T&,const T&,const T&,const T&,
                         const T& result,const at::Generator& gen,const b78::PCG& pcg){
            need(i==observations && i+1==steps,"sampling order");
            if(!proof){++observations;return;}
            std::cout<<"DRAW "<<i<<" "<<hash(result)<<" "<<hash(gen.get_state());
            for(auto u:pcg.state())std::cout<<" "<<u;
            std::cout<<"\n";
            ++observations;
        };
        auto coords=a93::sample(post.fields,a93::schedule(post.s.device()),call,observe);
        need(steps==25 && observations==25 && (!proof || before==fingerprint()),"cache changed");
        active->close();
        need(at::isfinite(coords).all().template item<bool>(),"nonfinite coordinates");
        if(proof)std::cout<<"PRED coordinate "<<hash(coords)<<std::endl;
        return coords;
    }catch(...){
#ifdef ODE91_CUDA
        fatal();
#else
        throw;
#endif
    }
}
}
