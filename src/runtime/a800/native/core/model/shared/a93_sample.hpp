#include "geometry.hpp"
#pragma once
// One supported protocol. Keep the host PCG and the per-device Torch generator
// isolated from the model's MSA generator. No pre-drawn arrays or reseeding.
#include "b78_sample.hpp"
#ifdef ODE91_CUDA
#include <ATen/cuda/CUDAGeneratorImpl.h>
#endif
namespace a93 {
using b66::need;
using b66::T;
using b66::Weights;
using I=int64_t;

inline at::Generator generator(at::Device dev,unsigned seed){
    need(ode_request::active().allows(seed),"sampling seed");
    if(dev.is_cpu())return at::detail::createCPUGenerator(seed);
#ifdef ODE91_CUDA
    if(dev==at::Device(at::kCUDA,0)){
        auto g=at::cuda::detail::createCUDAGenerator(0);
        g.set_current_seed(seed);
        return g;
    }
#endif
    throw std::invalid_argument("unsupported sampling generator");
}
inline T schedule(at::Device dev){
    auto opt=at::TensorOptions().dtype(at::kFloat).device(dev);
    auto t=at::arange(26,opt);
    const double hi=std::pow(160.,1./7.),lo=std::pow(.0004,1./7.);
    auto tau=at::pow(hi+(t*(1./25.))*(lo-hi),7)*16.;
    tau[25].zero_();
    return tau;
}
template<class Denoise,class Observe>
T sample(const Weights& f,const T& tau,Denoise&& denoise,Observe&& observe){
    const auto dev=tau.device();
    need((dev.is_cpu()||dev==at::Device(at::kCUDA,0)) && !at::GradMode::is_enabled()
         && !c10::InferenceMode::is_enabled() && c10::get_default_dtype_as_scalartype()==at::kFloat,
         "sample policy");
    need(!dev.is_cuda() || (at::autocast::is_autocast_enabled(at::kCUDA) &&
         at::autocast::get_autocast_dtype(at::kCUDA)==at::kBFloat16),"sampling precision");
    need(tau.scalar_type()==at::kFloat && tau.sizes().equals({26}) && tau.is_contiguous()
         && !tau.requires_grad() && !tau.is_inference(),"schedule");
    const auto& ids=f.at("atom_to_token_idx");
    const auto& tag=f.at("inference_seed");
    need(ids.device()==dev && ids.scalar_type()==at::kLong && ids.sizes().equals({ode_request::active().atoms}) &&
         ids.is_same(f.at("atom_to_structural_token_idx")) && tag.scalar_type()==at::kLong &&
         tag.dim()==0 && (tag.is_cpu() || tag.device()==dev),"rollout geometry");
    for(auto& [k,v]:f)need(!k.starts_with("user_"),"unsupported guidance");
    const auto seed=tag.item<I>();
    need(ode_request::active().allows(seed),"rollout seed");
    auto gen=generator(dev,unsigned(seed));
    b78::PCG pcg{unsigned(seed)};
    auto noise=[&]{return at::randn({5,ode_request::active().atoms,3},gen,tau.options());};
    auto x=tau[0]*noise();
    for(I step=0;step<25;++step){
        auto host=at::empty({5,3,3},b78::options());
        for(int i=0;i<5;++i)pcg.rotation(host.data_ptr<float>()+i*9);
        auto rot=host.to(dev);
        auto trans=at::randn({5,1,3},gen,tau.options())*1.;
        auto aug=b78::detail::augment(x,rot,trans);
        auto last=tau[step],next=tau[step+1];
        auto level=last*(next.gt(1.).item<bool>()?1.8:1.);
        auto gain=at::sqrt(level.pow(2)-last.pow(2));
        auto rnd=noise();
        auto noisy=aug+(1.003*gain)*rnd;
        auto sigma=level.reshape({1}).expand({5});
        auto clean=denoise(noisy,sigma);
        need(clean.sizes()==noisy.sizes() && clean.device()==dev && clean.scalar_type()==at::kFloat
             && !clean.requires_grad(),"denoised tensor");
        auto delta=(noisy-clean)/sigma.view({5,1,1});
        auto result=noisy+(1.5*(next-sigma).view({5,1,1}))*delta;
        observe(step,x,rot,trans,aug,rnd,noisy,sigma,clean,result,gen,pcg);
        x=std::move(result);
    }
    return x;
}
}
