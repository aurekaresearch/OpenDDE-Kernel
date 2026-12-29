#pragma once
#include <b75_template.hpp>
#include <ATen/CPUGeneratorImpl.h>
#include <c10/core/DefaultDtype.h>
#include <optional>
#include "b78_pcg.hpp"

namespace b78 {
using b66::need;
using b66::Weights;
using b66::T;
using I=int64_t;
using Chunk=std::optional<I>;
inline auto options(){return at::TensorOptions().dtype(at::kFloat).device(at::kCPU);}
inline void policy(){
    b75::policy();
    need(c10::get_default_dtype_as_scalartype()==at::kFloat,"B78 default float");
}
inline T noise_schedule(){
    policy();
    const double a=std::pow(160.,1./7.),b=std::pow(.0004,1./7.);
    auto grid=at::arange(26,options());
    auto tau=at::pow((grid*(1./25.))*(b-a)+a,7)*16.;
    tau[25].zero_();
    return tau;
}
namespace detail {
inline I atoms(const Weights& f){
    policy();
    const auto& ids=f.at("atom_to_token_idx");
    const I a=ids.numel();
    b75::tensor(ids,{a},at::kLong);
    need(a>0 && a<=2048,"B78 host geometry");
    // Only the default disabled-guidance route of the unconstrained host.
    for(const auto& [k,_]:f)need(!k.starts_with("user_"),"B78 guidance not supported");
    return a;
}
struct Local {
    at::Generator torch;
    PCG random;
    explicit Local(uint32_t seed):torch(at::detail::createCPUGenerator(seed)),random(seed){}
    T rotate(I count) {
        auto r=at::empty({count,3,3},options());
        for(I i=0;i<count;++i)random.rotation(r.data_ptr<float>()+9*i);
        return r;
    }
};
struct Silent {template<class... Args> void operator()(const Args&...)const{}};
inline T augment(const T& pos,const T& rot,const T& trans){
    const auto centred=pos-pos.mean({-2},true);
    auto component=[&](I j){return centred.select(-1,j);};
    auto row=[&](I i) {
        auto mul=[&](I j){return rot.select(1,i).select(1,j).unsqueeze(-1)*component(j);};
        return (mul(0)+mul(1))+mul(2);
    };
    return at::stack({row(0),row(1),row(2)},-1)+trans;
}
template<class Denoise,class Stream,class Observe>
T rollout(I a,Chunk chunk,const T& tau,Denoise& denoise,Stream& g,Observe& observe) {
    const I width=std::clamp<I>(chunk.value_or(5),1,5);
    std::vector<T> parts;
    for(I first=0;first<5;first+=width) {
        const I b=std::min<I>(width,5-first);
        auto draw=[&](){return at::randn({b,a,3},g.torch,options());};
        auto x=tau[0]*draw();
        for(I step=0;step<25;++step) {
            auto rot=g.rotate(b);
            b75::tensor(rot,{b,3,3},at::kFloat);
            auto trans=at::randn({b,1,3},g.torch,options())*1.;
            auto aug=augment(x,rot,trans);
            const auto last=tau[step],next=tau[step+1];
            auto sigma=last*(next.gt(1.).item<bool>()?1.8:1.);
            auto delta_noise=at::sqrt(at::pow(sigma,2)-at::pow(last,2));
            auto noise=draw();  // draw even on the zero-gamma steps
            auto noisy=aug+(delta_noise*1.003)*noise;
            auto level=sigma.reshape({1}).expand({b});
            auto clean=denoise(noisy,level);
            b75::tensor(clean,{b,a,3},at::kFloat);
            auto delta=(noisy-clean)/level.view({b,1,1});
            auto result=noisy+((next-level).view({b,1,1})*1.5)*delta;
            observe(first,step,x,rot,trans,aug,noise,noisy,level,clean,result,g);
            x=std::move(result);
        }
        if(!chunk)return x;
        parts.push_back(std::move(x));
    }
    return at::cat(parts,0);
}
} // namespace detail

// Fixed 5x25, no batch dimensions, no TFG/rigid guidance. Denoise closes
// over structural features, trunk/cache, attention chunk and fusion settings.
// T denoise(const T& noisy[B,A,3], const T& sigma[B]) -- neither may be mutated.
template<class Denoise,class Observe=detail::Silent>
T run(const Weights& fields,Denoise&& denoise,Chunk chunk=5,Observe observe={}) {
    const I a=detail::atoms(fields);
    const auto& seed=fields.at("inference_seed");
    b75::tensor(seed,{},at::kLong);
    auto v=seed.item<I>();
    need(v>=0 && v<=UINT32_MAX,"B78 invalid rollout seed");
    detail::Local g(static_cast<uint32_t>(v));
    return detail::rollout(a,chunk,noise_schedule(),denoise,g,observe);
}

// Optional unseeded bridge: only a caller owning the ambient legacy NumPy
// stream can supply rotation(batch) -> float32 [batch,3,3]. Uses the real
// Torch default generator, never guesses or resets the external NumPy state.
template<class Denoise,class Rotation>
T unseeded(const Weights& fields,Denoise&& denoise,Rotation&& rotation,Chunk chunk=5) {
    const I a=detail::atoms(fields);
    need(!fields.contains("inference_seed"),"B78 unexpected seed");
    struct Global {
        at::Generator torch;
        Rotation& rotate;
    } g{at::detail::getDefaultCPUGenerator(),rotation};
    detail::Silent none;
    return detail::rollout(a,chunk,noise_schedule(),denoise,g,none);
}
} // namespace b78
