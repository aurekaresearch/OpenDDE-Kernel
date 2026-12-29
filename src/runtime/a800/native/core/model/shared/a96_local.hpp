#include "geometry.hpp"
#pragma once
// The caller owns all modules, weights and streams in a single isolated process.
// Captures store just the three attention blocks for one side. Preparing the
// atom pair features and the token scatter remains outside the capture.
#include "a95_atoms.hpp"
#include "b94_session.hpp"
namespace a96 { namespace {
using b66::need;
using b66::T;
using b66::Weights;
using b94::Counts;
struct Images {
    std::array<a88::Loaded,5> loaded;
    unsigned launches=0, atom_calls=0;
    explicit Images(const std::string& dir){
        for(unsigned role=22;role<=26;++role){
            const auto& image=a95::selected(role);
            loaded.at(a95::physical_slot(image.index)).open(dir,image);
        }
    }
    void send(const a84::Invocation& op,CUstream stream){
        auto fn=loaded.at(a95::physical_slot(op.index)).fn;
        need(fn && op.args.size()<=30,"local image unavailable");
        std::array<a84::U,30> args{};
        std::array<void*,30> fields{};
        for(size_t i=0;i<op.args.size();++i){
            args[i]=op.args[i];
            fields[i]=&args[i];
        }
        a84::cuda_ok(cuLaunchKernel(fn,op.grid[0],1,1,op.threads,1,1,op.smem,stream,
                                    fields.data(),nullptr),"local atom launch");
        if(op.index==ode_request::active().atom_image())++atom_calls;
        ++launches;
    }
    void close(){
        need(launches==384 && atom_calls==48,"atom graph submissions");
        for(auto& x:loaded)x.close();
        const auto& im=a95::selected(23);
        if(im.index!=23)std::cout<<"ATOM_MEMBER "<<im.index<<" "<<atom_calls<<" "<<im.sha<<std::endl;
    }
};
class Side {
    const std::vector<a95::Pack>& layers_;
    Images& images_;
    const int base_;
    Counts count_;
    T q_,s_,z_,out_;
    std::unique_ptr<at::cuda::CUDAGraph> graph_;
    T body(const T& q,const T& s,const T& z,CUstream stream){
        auto issue=[&](const a84::Invocation& op){images_.send(op,stream);};
        a95::Core<decltype(issue)> core{issue};
        auto y=q;
        for(int i=0;i<3;++i)y=core.block(layers_.at(base_+i),y,s,z);
        need(core.count==24,"atom side launch count");
        return y;
    }
    void prepare(const T& q,const T& s,const T& z){
        q_=q.detach().clone();
        s_=s.detach().clone();
        z_=z.detach().clone();
        auto side=c10::cuda::getStreamFromPool(false,0);
        c10::cuda::getDefaultCUDAStream(0).synchronize();
        c10::cuda::CUDAStreamGuard guard(side);
        auto stream=reinterpret_cast<CUstream>(side.stream());
        for(int i=0;i<2;++i){
            body(q_,s_,z_,stream);
            ++count_.warm;
        }
        side.synchronize();
        graph_=std::make_unique<at::cuda::CUDAGraph>();
        graph_->capture_begin();
        out_=body(q_,s_,z_,stream);
        graph_->capture_end();
        ++count_.capture;
    }
public:
    Side(const std::vector<a95::Pack>& layers,Images& images,int base):
        layers_(layers),images_(images),base_(base){
        need(layers.size()==6 && (base==0 || base==3),"atom side");
    }
    T operator()(const T& q,const T& s,const T& z){
        const auto d=at::Device(at::kCUDA,0);
        a84::device_policy();
        a95::tensor(q,{5,ode_request::active().atoms,128},d,at::kFloat);
        a95::tensor(s,{1,ode_request::active().atoms,128},d,at::kFloat);
        a95::tensor(z,{1,ode_request::active().windows(),32,128,16},d,at::kFloat);
        if(count_.eager==0){
            ++count_.eager;
            return body(q,s,z,nullptr);
        }
        need(count_.replay<24,"atom session exhausted");
        if(!graph_)prepare(q,s,z);
        q_.copy_(q);
        s_.copy_(s);
        z_.copy_(z);
        graph_->replay();
        ++count_.replay;
        return out_.clone();
    }
    void close(){
        need(count_.eager==1 && count_.warm==2 && count_.capture==1 && count_.replay==24,
             "incomplete atom graph");
        c10::cuda::getDefaultCUDAStream(0).synchronize();
        graph_->reset();
        graph_.reset();
        q_.reset();s_.reset();z_.reset();out_.reset();
    }
};
}
}
