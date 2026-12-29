#include "night.hpp"
#include <memory>
#pragma once
// CUDA runtime for a prequalified single-device BF16 main stack. No capture,
// observers, input aliases, weight changes or concurrent configuration.
#include "a72_row.hpp"
#include "ta_driver.hpp"
#include "b72.hpp"
#include <cuda.h>
#include <ATen/DeviceAccelerator.h>
#include <dlfcn.h>
#include <c10/core/impl/VirtualGuardImpl.h>

#include "medium70.hpp"
#include <vector>
namespace a72 {
using T=at::Tensor;
using Pair=std::tuple<T,T>;

inline void device(){
    c10::impl::VirtualGuardImpl v(at::kCUDA);
    auto current=v.getDevice();
    require(current==at::Device(at::kCUDA,0) && v.getDefaultStream(current)==v.getStream(current)
            && v.getStream(current).id()==0,"expected CUDA:0 default stream");
    require(at::autocast::is_autocast_enabled(at::kCUDA) &&
            at::autocast::get_autocast_dtype(at::kCUDA)==at::kBFloat16,"CUDA AMP");
    CUstreamCaptureStatus status{};
    require(cuStreamIsCapturing(nullptr,&status)==CUDA_SUCCESS && status==CU_STREAM_CAPTURE_STATUS_NONE,
            "CUDA capture");
}
class RowModule {
    CUmodule module=nullptr;
    CUfunction fn=nullptr;
    static void cu(CUresult rc){require(rc==CUDA_SUCCESS,"CUDA row normalization");}
public:
    const Row row;
    RowModule(const std::string& dir,unsigned n):row(Row::make(n)){
        auto img=row.image(dir);
        using Query=CUresult (*)(CUfunction,size_t,size_t*,size_t*);
        auto query=reinterpret_cast<Query>(dlsym(RTLD_DEFAULT,"cuFuncGetParamInfo"));
        require(query,"driver lacks parameter introspection");
        cu(cuModuleLoadData(&module,img.data()));
        try{
            cu(cuModuleGetFunction(&fn,module,"_row_ln_kernel"));
            for(unsigned i=0;i<row.offsets.size();++i){
                size_t offset=0,width=0;
                cu(query(fn,i,&offset,&width));
                require(offset==row.offsets[i] && width==(i<5 || i>=12 ? 8u:4u),"row ABI");
            }
        }catch(...){cuModuleUnload(module);throw;}
    }
    RowModule(const RowModule&)=delete;
    ~RowModule(){if(module)cuModuleUnload(module);}
    void launch(const T& z,const T& g,const T& b,T& dest)const{
        require(z.nbytes()==U(row.n)*row.n*1024 && dest.nbytes()==z.nbytes()
                && g.nbytes()==1024 && b.nbytes()==1024,"row size");
        auto args=row.params(U(z.const_data_ptr()),U(g.const_data_ptr()),U(b.const_data_ptr()),
                             U(dest.mutable_data_ptr()));
        std::array<void*,14> fields{};
        for(unsigned i=0;i<fields.size();++i)fields[i]=&args[i];
        cu(cuLaunchKernel(fn,row.grid(),1,1,row.threads,1,1,row.shared,nullptr,fields.data(),nullptr));
    }
};

struct Layer {
    b66::Plan plan;
    b66::Weights single;
    T gamma,beta;
};

// Never retain a program or a geometry-dependent plan across requests.
struct Bank20 {
    T weights;
    std::vector<b48::Region> layout;
    std::vector<b66::Weights> single;
    unsigned loads=0,hits=0;
    void compatible(const std::vector<b48::Region>& slots) const {
        require(layout.size()==28 && slots.size()==layout.size(),"resident slot count");
        for(size_t j=0;j<slots.size();++j){
            const auto& a=layout[j];const auto& b=slots[j];
            require(a.base==b.base && a.address==b.address && a.capacity==b.capacity,
                    "resident slot layout");
        }
    }
};
class Engine {
    ta50::Driver driver;
    const pair56::Program& program;
    RowModule norm;
    std::vector<Layer> layers;
    T bank,scratch;
    static pair53::Range range(const T& t){return {U(t.const_data_ptr()),t.nbytes()};}
public:
    Engine(const b47::Directory& ck,const std::string& dir,unsigned n,unsigned depth,bool reuse,Bank20* held=nullptr):
        driver(dir),program(driver.configure(n,reuse ? pair56::Destination::private_scratch:
                                                     pair56::Destination::separate)),norm(dir,n) {
        const int64_t stride=program.layer_bytes();
        const int64_t bytes=program.workspace_bytes();
        require(bytes>=int64_t(n)*n*1024 && stride==17885184,"workspace");
        auto opts=at::TensorOptions().device(at::kCUDA,0).dtype(at::kByte);
        if(!held || !held->weights.defined())bank=at::empty({stride*depth},opts);
        scratch=at::empty({bytes},opts);
        auto& slots=program.weight_slots();
        const unsigned compression=driver.compression();
        require(depth==48 && !compression,"full main stack");
        if(held && held->weights.defined()){
            require(held->loads==1 && held->single.size()==depth && !bulk70::current,"resident stack state");
            held->compatible(slots);
            bank=held->weights;
            require(bank.device()==at::Device(at::kCUDA,0) && bank.scalar_type()==at::kByte &&
                    bank.is_contiguous() && !bank.storage_offset() && bank.nbytes()==U(stride)*depth &&
                    !(U(bank.const_data_ptr())%256),"resident bank");
            for(unsigned i=0;i<depth;++i){
                auto plan=b66::plan(i,n);
                const auto& tail=held->single.at(i);
                require(tail.size()==plan.roles.size(),"resident single count");
                for(auto& role:plan.roles){
                    const auto& t=tail.at(role.suffix);
                    require(t.device()==bank.device() && t.scalar_type()==at::kBFloat16 &&
                            t.sizes().equals(role.shape) && t.is_contiguous(),"resident single role");
                }
                layers.push_back({std::move(plan),tail,tail.at("attention_pair_bias.layernorm_z.weight"),
                                  tail.at("attention_pair_bias.layernorm_z.bias")});
            }
            ++held->hits;
            return;
        }
        auto& loader=bulk70::owner();
        for(unsigned i=0;i<depth;++i){
            auto raw=loader.load(ck.original(i),bulk70::Scope::Medium);
            auto plan=b48::make(n,i,pair53::Session::route());
            auto tail=bulk70::medium(std::move(raw),plan,slots,compression,bank.narrow(0,i*stride,stride));
            Layer layer{b66::plan(i,n),std::move(tail),{},{}};
            // Current-profile OpenFoldLayerNorm casts the affine pair before launch.
            layer.gamma=layer.single.at("attention_pair_bias.layernorm_z.weight").to(at::kBFloat16);
            layer.beta=layer.single.at("attention_pair_bias.layernorm_z.bias").to(at::kBFloat16);
            layers.push_back(std::move(layer));
        }
        if(held){
            require(!held->loads && held->single.empty(),"resident load twice");
            held->weights=bank;
            held->layout=slots;
            for(const auto& layer:layers)held->single.push_back(layer.single);
            ++held->loads;
        }
    }
    ~Engine(){try{driver.synchronize();}catch(...){(void)cuStreamSynchronize(nullptr);}}
    void release_workspace(){
        device();
        require(scratch.defined() && scratch.nbytes()==program.workspace_bytes(),
                "private workspace missing");
        // All consumers used the current default stream. No view escapes run.
        // Program rebinds all activation pointers on the next enqueue.
        scratch.reset();
        at::accelerator::emptyCache();
    }
    Pair run(T s,T z){
        if(!scratch.defined())
            scratch=at::empty({int64_t(program.workspace_bytes())},bank.options());
        auto bytes=program.layer_bytes();

        for(auto& layer:layers){
            auto y=at::empty(layer.plan.z,z.options());
#ifdef STREAM_PAIR_BIAS
            auto bias287=at::empty({layer.plan.n,layer.plan.n,16},z.options());
            auto field287=[&](const char* key,int64_t size){
                const auto& t=layer.single.at(key);
                if(t.device()!=z.device() || !t.is_contiguous() || t.scalar_type()!=at::kBFloat16 ||
                   t.numel()!=size)throw std::runtime_error("feed287 weight");
                return U(t.const_data_ptr());
            };
            driver.enqueue({{U(bank.const_data_ptr())+bytes*layer.plan.layer,bytes},
                            range(scratch),range(s),range(z),range(y)},layer.plan.layer,
                           {field287("attention_pair_bias.layernorm_z.weight",512),
                            field287("attention_pair_bias.layernorm_z.bias",512),
                            field287("attention_pair_bias.linear_nobias_z.weight",8192),
                            U(bias287.const_data_ptr())});
            auto r=b72::run(layer.plan,layer.single,s,y,bias287);
#else
            uint64_t offset=~uint64_t(0);
            driver.enqueue({{U(bank.const_data_ptr())+bytes*layer.plan.layer,bytes},
                            range(scratch),range(s),range(z),range(y)},layer.plan.layer,
                           {U(layer.gamma.const_data_ptr()),U(layer.beta.const_data_ptr()),&offset});
            require(offset<=scratch.nbytes()-z.nbytes() && !(offset%16),"APB norm offset");
            auto norm_z=scratch.narrow(0,offset,z.nbytes()).view(at::kBFloat16).view(z.sizes());
            auto r=b72::run(layer.plan,layer.single,s,y,norm_z);
#endif
            require(r.z_same.is_same(y) && y._version()==0 && !r.out.is_alias_of(s),"handoff");
            s=std::move(r.out);
            z=std::move(y);
        }
        return {s,z};
    }
    void sync(){driver.synchronize();}
    std::vector<int64_t> stats()const{
        return {int64_t(bank.nbytes()),int64_t(program.workspace_bytes()),int64_t(program.command_count()),
                int64_t(norm.row.index)};
    }
};
}
