// Private diagnostic for one admitted N100 worker. The caller binds the
// checkpoint, seals all parameters and validates route and input provenance.
#include "a84_device.hpp"
#include "a88_recycle.hpp"
#include "a88_launch.hpp"
#include "b88_aux.hpp"

#include <mutex>

#include "ta_driver.hpp"
#include "medium70.hpp"
namespace compact22 {
using U=b48::U;
using T=at::Tensor;
using b66::need;
struct Layer {b66::Plan plan;b66::Weights single;};
// Never retain a program or a geometry-dependent plan across requests.
struct Bank20 {
    T weights;
    std::vector<b48::Region> layout;
    std::vector<b66::Weights> single;
    unsigned loads=0,hits=0;
    void compatible(const std::vector<b48::Region>& slots) const {
        need(layout.size()==28 && slots.size()==layout.size(),"resident slot count");
        for(size_t j=0;j<slots.size();++j){
            const auto& a=layout[j];const auto& b=slots[j];
            need(a.base==b.base && a.address==b.address && a.capacity==b.capacity,
                    "resident slot layout");
        }
    }
};
class Stack {
    ta50::Driver driver;
    const pair56::Program& program;
    std::vector<Layer> layers;
    T bank,scratch;
    unsigned count=0;
    bool closed=false,failed=false;
    static pair53::Range range(const T& t){return {U(t.const_data_ptr()),t.nbytes()};}
public:
    Stack(const b47::Directory& ck,unsigned depth,const b83b::Config& config,Bank20* held=nullptr):
      driver(config.image_dir),program(driver.configure(config.n,pair56::Destination::private_scratch)){
        const unsigned n=config.n;
        need(ode_request::compact_span(n) && depth==48 && !driver.compression(),"shape");
        need(a84::device_policy()==config.reduced_precision_reduction,"mode");
        const int64_t stride=program.layer_bytes();
        const int64_t bytes=program.workspace_bytes();
        need(bytes>=int64_t(n)*n*1024 && stride==17885184,"storage");
        auto opts=at::TensorOptions().device(at::kCUDA,0).dtype(at::kByte);
        if(!held || !held->weights.defined())bank=at::empty({stride*depth},opts);
        scratch=at::empty({bytes},opts);
        const auto& slots=program.weight_slots();
        if(held && held->weights.defined()){
            need(held->loads==1 && held->single.size()==depth && !bulk70::current,"resident stack state");
            held->compatible(slots);
            bank=held->weights;
            need(bank.device()==at::Device(at::kCUDA,0) && bank.scalar_type()==at::kByte &&
                    bank.is_contiguous() && !bank.storage_offset() && bank.nbytes()==U(stride)*depth &&
                    !(U(bank.const_data_ptr())%256),"resident bank");
            for(unsigned i=0;i<depth;++i){
                auto plan=b66::plan(i,n);
                const auto& tail=held->single.at(i);
                need(tail.size()==plan.roles.size(),"resident single count");
                for(auto& role:plan.roles){
                    const auto& t=tail.at(role.suffix);
                    need(t.device()==bank.device() && t.scalar_type()==at::kBFloat16 &&
                            t.sizes().equals(role.shape) && t.is_contiguous(),"resident single role");
                }
                layers.push_back({std::move(plan),tail});
            }
            ++held->hits;
            return;
        }
        auto& loader=bulk70::owner();
        for(unsigned i=0;i<depth;++i){
            auto raw=loader.load(ck.original(i),bulk70::Scope::Medium);
            auto plan=b48::make(n,i,pair53::Session::route());
            auto tail=bulk70::medium(std::move(raw),plan,program.weight_slots(),0,bank.narrow(0,i*stride,stride));
            layers.push_back({b66::plan(i,n),std::move(tail)});
        }
        if(held){
            need(!held->loads && held->single.empty(),"resident load twice");
            held->weights=bank;
            held->layout=slots;
            for(const auto& layer:layers)held->single.push_back(layer.single);
            ++held->loads;
        }
    }
    std::pair<T,T> run(T s,T z){
        need(!closed && !failed && count<recycle36::blocks() && count%48==0,"full pair order");
        failed=true;
        a84::device_policy();
        auto bytes=program.layer_bytes();
        for(auto& layer:layers){
            const auto& p=layer.plan;
            const at::Device dev(at::kCUDA,0);
            a84::dense(s,p.s,at::kBFloat16,dev);a84::dense(z,p.z,at::kBFloat16,dev);
            auto y=at::empty(p.z,z.options());
            driver.enqueue({{U(bank.const_data_ptr())+bytes*p.layer,bytes},
                            range(scratch),range(s),range(z),range(y)},p.layer,{});
            auto r=a84::suffix(layer,s,y);
            need(r.z_same.is_same(y) && y._version()==0 && !r.out.is_alias_of(s),"suffix");
            s=std::move(r.out);z=std::move(y);
            ++count;
        }
        failed=false;
        return {s,z};
    }
    std::vector<int64_t> finish(U total){
        need(!failed && !closed && count==recycle36::blocks() && total==count,"compact coverage");
        driver.synchronize();
        closed=true;
        std::fprintf(stdout,"COMPACT22 %u %zu %zu %zu\n",count,size_t(bank.nbytes()),size_t(program.workspace_bytes()),size_t(program.command_count()));
        return {count,0,count,int64_t(bank.nbytes()),int64_t(program.workspace_bytes()),int64_t(program.command_count())};
    }
    void abort(){failed=true;a84::cuda_ok(cuStreamSynchronize(nullptr),"compact abort");closed=true;}
    ~Stack(){if(!closed)(void)cuStreamSynchronize(nullptr);}
};
}

namespace a88 {
namespace {
using a84::cuda_ok;
using a84::Invocation;
using a84::U;


struct Loaded {
    CUmodule module=nullptr;
    CUfunction fn=nullptr;
    Loaded()=default;
    Loaded(const Loaded&)=delete;
    void close(){
        if(module){cuda_ok(cuModuleUnload(module),"MSA close");module=nullptr;fn=nullptr;}
    }
    ~Loaded(){if(module)cuModuleUnload(module);}
    void open(const Key& dir,const ta50::Image& x){
        Key raw(x.length,'\0');
        std::ifstream f(dir+"/ta_"+std::to_string(x.index)+".cubin",std::ios::binary);
        need(!module && f.read(raw.data(),x.length).good() && f.peek()==EOF &&
             !f.bad() && b47::digest_bytes(raw)==x.sha,"MSA image");
        using Query=CUresult(*)(CUfunction,size_t,size_t*,size_t*);
        auto query=reinterpret_cast<Query>(dlsym(RTLD_DEFAULT,"cuFuncGetParamInfo"));
        need(query && x.slots.size()<=30,"MSA parameter API");
        cuda_ok(cuModuleLoadData(&module,raw.data()),"MSA load");
        cuda_ok(cuModuleGetFunction(&fn,module,x.name.c_str()),"MSA entry");
        size_t offset=0,width=0;
        for(unsigned j=0;j<x.slots.size();++j){
            cuda_ok(query(fn,j,&offset,&width),"MSA slot");
            need(offset==x.slots[j].offset && width==x.slots[j].bytes,"MSA signature");
        }
        need(query(fn,x.slots.size(),&offset,&width)==CUDA_ERROR_INVALID_VALUE,"extra MSA parameter");
        if(x.shared>=49152)
            cuda_ok(cuFuncSetAttribute(fn,CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES,
                                        int(x.shared)),"MSA shared");
    }
};

struct Trial {
    CUcontext context=nullptr;
    std::array<Loaded,118> objects{};
    unsigned refine_count=0,axis_packs=0,axis_cores=0;
    compact22::Stack main;
    launch::Progress progress;
    unsigned passes=0;
    bool closing=false;
    Trial(const b47::Directory& ck,const b83b::Config& cfg,unsigned sampled,compact22::Bank20* held=nullptr):
        main(ck,48,cfg,held),progress(cfg.n,sampled){
        cuda_ok(cuCtxGetCurrent(&context),"cycle context");
        need(context,"inactive context");
        for(auto& im:launch::images())objects.at(im.index).open(cfg.image_dir,im);
        if(progress.sample.tail())objects.at(104).open(cfg.image_dir,launch::member(104));
        for(auto& im:a92::images())objects.at(im.index).open(cfg.image_dir,im);
        if(ode_request::active().m%4==0)
            for(auto& im:a92::aligned_images())objects.at(im.index).open(cfg.image_dir,im);
        if(a92::axis_aligned())
            for(auto& im:a92::axis_images())objects.at(im.index).open(cfg.image_dir,im);
    }
    void check_context(){
        CUcontext cur=nullptr;
        cuda_ok(cuCtxGetCurrent(&cur),"cycle ownership");
        need(cur==context && !closing,"foreign or failed close");
        a84::stream_policy();
    }
    void issue(const Invocation& op){
        progress.check(op);
        auto& image=objects.at(op.index);
        need(image.fn && !closing,"inactive MSA image");
        std::array<U,30> args{};
        std::array<void*,30> params{};
        for(unsigned k=0;k<op.args.size();++k){
            args[k]=op.args[k];
            params[k]=&args[k];
        }
        cuda_ok(cuLaunchKernel(image.fn,op.grid[0],op.grid[1],op.grid[2],op.threads,1,1,
                               op.smem,nullptr,params.data(),nullptr),"MSA dispatch");
        ++progress.commands;
    }
    void refine_issue(const Invocation& op){
        need(refine_count<128 && passes==recycle36::rounds() && progress.complete(passes),"refiner order");
        a92::validate(op,refine_count%64);
        auto& image=objects.at(op.index);
        need(image.fn && !closing,"inactive refiner image");
        std::array<U,30> args{};
        std::array<void*,30> params{};
        for(unsigned k=0;k<op.args.size();++k){
            args[k]=op.args[k];
            params[k]=&args[k];
        }
        cuda_ok(cuLaunchKernel(image.fn,op.grid[0],op.grid[1],op.grid[2],op.threads,1,1,
                               op.smem,nullptr,params.data(),nullptr),"refiner dispatch");
        axis_packs+=op.index==115;
        axis_cores+=op.index==116;
        ++refine_count;
    }
    std::vector<I> close(bool success){
        check_context();
        closing=true;
        std::vector<I> stats;
        if(success){
            need(passes==recycle36::rounds() && progress.complete(passes),"recycle incomplete");
            need(refine_count==128,"incomplete refiner");
            stats=main.finish(recycle36::blocks());
            stats.insert(stats.begin(),{I(passes),I(progress.commands)});
        }else main.abort();
        // Engine closure has synchronized the default and private streams.
        for(auto& o:objects)o.close();
        return stats;
    }
};

}
}
