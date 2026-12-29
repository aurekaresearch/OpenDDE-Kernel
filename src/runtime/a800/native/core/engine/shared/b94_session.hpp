#pragma once
#include "b94_device.hpp"
#include <ATen/cuda/CUDAGraph.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>

namespace b94 {
// One owner, one seed, exactly 25 calls in the full protocol. External entries
// on ordinal zero default stream. Never regenerate device pointers on replay.
// Failure is terminal for the caller; only cleanup may follow.
struct Counts {unsigned eager=0,warm=0,capture=0,replay=0;};
class Session {
    std::shared_ptr<Device> dev_;
    std::unique_ptr<Epoch> owner_;
    T a_,s_,out_;
    std::unique_ptr<at::cuda::CUDAGraph> graph_;
    Counts counts_;
    bool reduce_,failed_=false,closed_=false;

    void prepare(const T& a,const T& s){
        a_=a.detach().clone().contiguous();
        s_=s.detach().clone().contiguous();
        auto side=c10::cuda::getStreamFromPool(false,0);
        c10::cuda::getDefaultCUDAStream(0).synchronize();
        c10::cuda::CUDAStreamGuard guard(side);
        auto issue=[&](const Invocation& op){
            dev_->submit(op,reinterpret_cast<CUstream>(side.stream()));
        };
        try{
            for(unsigned i=0;i<2;++i){
                (void)b94::run(*owner_,a_,s_,issue);
                ++counts_.warm;
            }
            side.synchronize();
            graph_=std::make_unique<at::cuda::CUDAGraph>();
            graph_->capture_begin();
            try{
                out_=b94::run(*owner_,a_,s_,issue);
            }catch(...){
                try{graph_->capture_end();}catch(...){}
                throw;
            }
            graph_->capture_end();
            ++counts_.capture;
        }catch(...){
            try{side.synchronize();}catch(...){}
            throw;
        }
    }
public:
    Session(const Session&)=delete;
    Session& operator=(const Session&)=delete;
    Session(std::shared_ptr<Device> device,std::shared_ptr<const Packed> w,const T& pair,const T& extra)
        :dev_(std::move(device)){
        need(dev_ && !dev_->failed && !dev_->leased && pair.is_cuda(),"B94 session owner");
        dev_->current();
        reduce_=a84::device_policy();
        owner_=std::make_unique<Epoch>(std::move(w),pair,extra);
        dev_->leased=true;
    }
    T step(const T& a,const T& s){
        need(!closed_ && !failed_ && counts_.replay<24,"B94 session exhausted");
        failed_=true;
        dev_->current();
        need(!dev_->failed && reduce_==a84::device_policy(),"B94 changed device policy");
        owner_->valid(a,s);
        T y;
        if(!counts_.eager){
            auto issue=[&](const Invocation& op){dev_->submit(op,nullptr);};
            y=b94::run(*owner_,a,s,issue);
            ++counts_.eager;
        }else{
            if(!graph_)prepare(a,s);
            a_.copy_(a);s_.copy_(s);
            graph_->replay();
            y=out_.clone();
            ++counts_.replay;
        }
        failed_=false;
        return y;
    }
    Counts counts()const{return counts_;}
    void close(){
        if(closed_)return;
        dev_->current();
        c10::cuda::getDefaultCUDAStream(0).synchronize();
        if(graph_){graph_->reset();graph_.reset();}
        out_.reset();s_.reset();a_.reset();owner_.reset();
        dev_->leased=false;
        if(failed_)dev_->failed=true;
        closed_=true;
    }
    ~Session(){if(!closed_)try{close();}catch(...){dev_->failed=true;}}
};
}
