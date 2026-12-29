#include "geometry.hpp"
// Private diagnostic only. The caller verifies the installed profile and
// preflights the real job, device, current stream, weights and available memory.
#include "a72_device.hpp"
#include "a105_cycle.hpp"
#include "a88_recycle.hpp"
#include "a84_device.hpp"
#include "b109_refine.hpp"
#include "b109_bind.hpp"
#include "b111_heads.hpp"
#include "b111_bind.hpp"
#include <mutex>
#include <fstream>
#include <set>
namespace a108 {
namespace {
using namespace a88;
using a84::Invocation;
using a84::U;

void cuda_ok(CUresult status,const char* why){need(status==CUDA_SUCCESS,why);}
struct Loaded {
    Key signature;
    CUmodule module=nullptr;
    CUfunction fn=nullptr;
    Loaded()=default;
    Loaded(const Loaded&)=delete;
    void close(){
        if(module){cuda_ok(cuModuleUnload(module),"MSA close");module=nullptr;fn=nullptr;}
    }
    ~Loaded(){if(module)cuModuleUnload(module);}
    void open(const Key& dir,const ta50::Image& x){
        signature=x.sha;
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

struct Session {
    a72::Engine stack;
    std::array<Loaded,118> modules{};
    CUcontext ctx=nullptr;
    const a105::Schedule plan;
    const at::CuBLASReductionOption reduction;
    unsigned passes=0,commands=0,refine_count=0,heads=0;
    const unsigned tokens=ode_request::active().n, expanded=ode_request::active().m;
    void add(const Key& path,const ta50::Image& image){
        auto& slot=modules.at(image.index);
        if(!slot.fn)slot.open(path,image);
        need(slot.signature==image.sha,"overlapping image mismatch");
    }
    bool closing=false;
    Session(const b47::Directory& ck,const Key& path,unsigned n,unsigned depth,a72::Bank20* held=nullptr):
        stack(ck,path,n,48,true,held),plan(n,depth),
        reduction(at::globalContext().allowBF16ReductionCuBLAS()){
        cuda_ok(cuCtxGetCurrent(&ctx),"context query");
        need(ctx && plan.commands.size()>13,"empty auxiliary program");
        std::set<unsigned> indices;
        for(auto& op:plan.commands)indices.insert(op.index);
        for(auto index:indices)add(path,a105::image(index));
        for(auto& image:b109::images())add(path,image);
        const b109::Plan structural(expanded);
        std::set<unsigned> structural_ids;
        for(auto step:structural.steps)structural_ids.insert(step.id);
        for(auto id:structural_ids)add(path,b109::member(id));
        for(auto& image:b111::images())add(path,image);
        const unsigned groups=(tokens*((tokens+15)/16*16)+127)/128;
        if(tokens%16==0){
            add(path,b111::member(groups%16?54:57));
            add(path,b111::member(117));
        }else if(groups%16==0)add(path,ta50::image(58));
    }
    void assert_owner(bool tm=false)const{
        // B111 both triangle multiplications enter Exclude before issuing any command.
        // Require precisely that lane and precision policy, without flipping AMP.
        if(!tm)a72::device();
        else{
            a84::stream_policy();
            need(!at::autocast::is_autocast_enabled(at::kCUDA) &&
                  at::autocast::get_autocast_dtype(at::kCUDA)==at::kBFloat16,"TM precision scope");
        }
        need(!at::GradMode::is_enabled() && !c10::InferenceMode::is_enabled(),"gradient scope");
        CUcontext now=nullptr;
        cuda_ok(cuCtxGetCurrent(&now),"cycle context");
        need(ctx==now && !closing && at::globalContext().allowBF16ReductionCuBLAS()==reduction,"owner or precision drift");
    }
    void dispatch(const Invocation& v){
        need(!closing && modules.at(v.index).fn && v.args.size()<=30,"inactive auxiliary member");
        std::array<U,30> values{};
        std::array<void*,30> params{};
        for(unsigned i=0;i<v.args.size();++i){
            values[i]=v.args[i];
            params[i]=&values[i];
        }
        cuda_ok(cuLaunchKernel(modules[v.index].fn,v.grid[0],v.grid[1],v.grid[2],v.threads,1,1,
                              v.smem,nullptr,params.data(),nullptr),"auxiliary dispatch");
    }
    void launch(const Invocation& v){
        dispatch(v);++commands;
    }
    void refine_issue(const Invocation& v){
        assert_owner();
        const unsigned per=b109::commands(expanded);
        need(passes==recycle36::rounds() && commands==plan.commands.size()*recycle36::rounds() && refine_count<2*per,"refiner order");
        b109::validate(v,expanded,refine_count%per);
        b109::check_image(v);
        dispatch(v);++refine_count;
    }
    void operator()(const Invocation& v){
        assert_owner((heads%b111::per_block)<8);
        need(heads<2*b111::per_seed && refine_count==b109::commands(expanded)*(heads/b111::per_seed+1),
             "confidence order");
        b111::validate(v,tokens,heads%b111::per_seed);
        b111::check_image(v);
        dispatch(v);++heads;
    }
    void complete(unsigned seeds)const{
        assert_owner();
        need(heads==seeds*b111::per_seed && refine_count==seeds*b109::commands(expanded),"head counts");
    }
    void close(){
        assert_owner();
        closing=true;
        stack.sync();
        for(auto& m:modules)m.close();
    }
};
 } }
namespace a88 {using Loaded=a108::Loaded;}
