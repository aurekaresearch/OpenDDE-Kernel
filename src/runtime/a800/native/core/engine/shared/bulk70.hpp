#pragma once
#include "b66_single.hpp"
#include "b76_weights.hpp"
#include <algorithm>
#include <bit>
#include <cstdio>
#include <thread>
#ifdef ODE91_CUDA
#include <cuda.h>
#endif
// Only an already authenticated b47 Directory can supply production weights.
// No writable alias of the mapping, no file index outside this process.
namespace bulk70 {
using namespace b66;
using U=std::uint64_t;
using S=std::string;
using Parts=std::vector<b47::Weight>;
inline constexpr U window=32ull<<20;
inline bool single(const S& k){
    return k.starts_with("attention_pair_bias.")||k.starts_with("single_transition.");
}
struct Stats {
    U payload=0,wire=0,transfers=0,expanded=0,compact=0,layers=0;
    std::map<U,U> ranges;
    void take(U pos,U end){
        auto i=ranges.lower_bound(pos);
        need(pos<end&&(i==ranges.end()||i->first>=end)&&
             (i==ranges.begin()||std::prev(i)->second<=pos),"overlap70");
        ranges.emplace_hint(i,pos,end);
        payload+=end-pos;
    }
};
struct Scope;
inline thread_local Scope* current=nullptr;
struct Scope {
    Stats ledger;
    const at::Device dev;
    T stage,factor;
    bool bad=false,closed=false;
    explicit Scope(at::Device d):dev(d){
        static_assert(std::endian::native==std::endian::little);
        need(!current&&!at::GradMode::is_enabled()&&!c10::InferenceMode::is_enabled(),"owner70");
#ifdef ODE91_CUDA
        CUstreamCaptureStatus status{};
        need(d==at::Device(at::kCUDA,0)&&cuStreamIsCapturing(nullptr,&status)==CUDA_SUCCESS&&
             status==CU_STREAM_CAPTURE_STATUS_NONE&&at::autocast::is_autocast_enabled(at::kCUDA)&&
             at::autocast::get_autocast_dtype(at::kCUDA)==at::kBFloat16,"device70");
#else
        need(d.is_cpu(),"cpu70");
#endif
        stage=at::empty({int64_t(window/2)},at::TensorOptions().device(d).dtype(at::kShort));
        factor=at::full({1},65536,stage.options().dtype(at::kInt));
        current=this;
    }
    Scope(const Scope&)=delete;
    ~Scope(){if(current==this)current=nullptr;}
    void finish(const b47::Directory& ck, bool small){
        check();
        bad=true;
        const auto& s=ledger;
        const U expected_fp=4482-48*(small?41:57);
        // Both frozen parents verify this role but do not consume it.
        auto unused=ck.named("constraint_embedder.distance_z_embedder.weight");
        need(unused.size==5120&&s.ranges.size()==4482&&s.payload+unused.size==2042121828&&
             s.layers==48&&s.wire==2042680128&&s.transfers==76&&s.expanded==expected_fp&&s.compact==4482-expected_fp,
             "coverage70");
        for(auto& k:ck.names()){
            auto v=ck.named(k);
            auto it=s.ranges.find(v.offset);
            need(k==unused.role?it==s.ranges.end():
                 it!=s.ranges.end()&&it->second==v.offset+v.size,"named coverage70");
        }
        stage.reset();factor.reset();closed=true;current=nullptr;
        std::fprintf(stderr,"STRICT20 verified=4483 loaded=4482 layers=48 payload=%llu wire=%llu ranges=%llu initial_f32=%llu initial_bf16=%llu\n",
          (unsigned long long)s.payload,(unsigned long long)s.wire,(unsigned long long)s.transfers,
          (unsigned long long)s.expanded,(unsigned long long)s.compact);
    }
    void check()const{
        need(current==this&&!bad&&!closed&&!at::GradMode::is_enabled()&&!c10::InferenceMode::is_enabled(),"stale70");
    }
    // Only independent, newly allocated compact tensors escape. No type conversion
    // through FP arithmetic: sign-extend int16 then multiply by 2^16 in int32.
    // Range [-2147483648,2147418112]. The one-element factor must not be scalar.
    T material(const T& x,bool fp){
        auto y=fp?at::mul(x.reshape({-1}),factor).view(x.sizes()):x.clone();
        need(y.scalar_type()==(fp?at::kInt:at::kShort)&&!y.is_alias_of(stage),"promote70");
        auto t=y.view(fp?at::kFloat:at::kBFloat16).detach();
        need(!t.is_view()&&t.storage_offset()==0&&t.is_contiguous()&&t.storage().nbytes()==t.nbytes()&&
             t._version()==0&&!t.requires_grad()&&uintptr_t(t.const_data_ptr())%16==0,"storage70");
        return t;
    }
    enum Kind{Other,Small,Medium};
    Weights load(Parts parts,Kind kind){
        check();bad=true;
        c10::impl::ExcludeDispatchKeyGuard disable(dev.is_cpu()?c10::DispatchKey::AutocastCPU:c10::DispatchKey::AutocastCUDA);
        need(!parts.empty()&&parts.size()<=4483&&(kind==Other||parts.size()==57),"inventory70");
        std::sort(parts.begin(),parts.end(),[](auto& a,auto& b){return a.offset<b.offset;});
        const auto& first=parts.front();
        const U origin=uintptr_t(first.data.get())-first.offset;
        for(auto& p:parts){
            need(p.data&&!p.role.empty()&&p.shape.size()<=3&&p.offset%64==0&&
                 uintptr_t(p.data.get())%64==0&&p.offset<=2043408056&&p.size<=window&&
                 p.size<=2043408056-p.offset&&uintptr_t(p.data.get())-p.offset==origin&&
                 !p.data.owner_before(first.data)&&!first.data.owner_before(p.data),"mapped70");
            U bytes=2;
            for(U d:p.shape){need(d&&d<=window/bytes,"shape70");bytes*=d;}
            need(p.size==bytes,"extent70");
            ledger.take(p.offset,p.offset+p.size);
        }
        Weights out;
        for(size_t i=0,j;i<parts.size();i=j){
            auto base=parts[i].offset;
            U end=base+parts[i].size;
            for(j=i+1;j<parts.size();++j){
                auto& next=parts[j];
                if(next.offset-end>4096||next.offset+next.size-base>window)break;
                end=next.offset+next.size;
            }
            // Ordinary pageable mapping, blocking copy on the sole default stream.
            // All consumers of this reusable stage also execute on that stream.
#ifdef ODE91_CUDA
            need(cuMemcpyHtoD(CUdeviceptr(stage.mutable_data_ptr()),parts[i].data.get(),end-base)==CUDA_SUCCESS,"upload70");
#else
            std::memcpy(stage.mutable_data_ptr(),parts[i].data.get(),end-base);
#endif
            ledger.transfers++;ledger.wire+=end-base;
            for(size_t k=i;k<j;++k){
                auto& p=parts[k];
                auto x=stage.narrow(0,(p.offset-base)/2,p.size/2).view(D(p.shape.begin(),p.shape.end()));
                bool fp=kind==Other||(kind==Small&&p.role.starts_with("tri_att_"));
                (fp?ledger.expanded:ledger.compact)++;
                need(out.emplace(p.role,material(x,fp)).second,"duplicate70");
            }
        }
        if(kind!=Other)ledger.layers++;
        bad=false;
        return out;
    }
    Weights select(const b47::Directory& ck,const b76::Keys& keys){
        Parts ps;
        for(auto& k:keys){
            auto p=ck.named(k);need(p.role==k,"name70");ps.push_back(std::move(p));
        }
        return load(std::move(ps),Other);
    }
};
inline Scope& owner(){need(current!=nullptr,"absent70");current->check();return *current;}
} // namespace bulk70
