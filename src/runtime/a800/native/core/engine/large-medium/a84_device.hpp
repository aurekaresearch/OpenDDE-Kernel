#pragma once
// Private CUDA small-stack experiment. Caller checks the external stock
// contract, admission and memory budget. Keep the current context and stream
// for the lifetime of the entire session, including error cleanup.
#include "a84_small.hpp"
#include "b83b_driver.hpp"
#include <ATen/Context.h>
#include <c10/core/impl/VirtualGuardImpl.h>
#include <cuda.h>
#include <dlfcn.h>
#include <fstream>
#include <thread>
#include <unistd.h>

namespace a84 {
inline void cuda_ok(CUresult code,const char* op) {
    if(code!=CUDA_SUCCESS)throw std::runtime_error(std::string(op)+" rc="+std::to_string(code));
}
inline void stream_policy(){
    c10::impl::VirtualGuardImpl v(at::kCUDA);
    auto d=v.getDevice();
    need(d==at::Device(at::kCUDA,0) && v.getStream(d)==v.getDefaultStream(d) &&
         v.getStream(d).id()==0,"small default stream");
    CUstreamCaptureStatus capture{};
    cuda_ok(cuStreamIsCapturing(nullptr,&capture),"stream policy");
    need(capture==CU_STREAM_CAPTURE_STATUS_NONE,"external capture");
}

inline bool device_policy(){
    stream_policy();
    need(!at::GradMode::is_enabled() && !c10::InferenceMode::is_enabled() &&
         at::autocast::is_autocast_enabled(at::kCUDA) &&
         at::autocast::get_autocast_dtype(at::kCUDA)==at::kBFloat16,"small BF16 AMP");
    auto policy=at::globalContext().allowBF16ReductionCuBLAS();
    using R=at::CuBLASReductionOption;
    need(policy==R::AllowReducedPrecisionWithSplitK ||
         policy==R::DisallowReducedPrecisionAllowSplitK,"unsupported reduction mode");
    return policy==R::AllowReducedPrecisionWithSplitK;
}

class PTMember {
    const unsigned index;
    CUmodule module=nullptr;
    CUfunction fn=nullptr;
    using Query=CUresult (*)(CUfunction,size_t,size_t*,size_t*);
    static_assert(std::endian::native==std::endian::little && sizeof(void*)==8);
public:
    PTMember(const PTMember&)=delete;
    PTMember(const std::string& dir,unsigned i):index(i){
        const bool norm=index==9;
        need(norm||index==2,"PT member");
        const std::string digest=norm?
            "82bc4585fafd3385658ddd0baee86033521feb9b778010c270d503bb26862c7d":
            "275ce748f6c978a5bca739a36a79e71e2c95ba76a4f2620d458dd80f6543d172";
        std::string bytes(norm?64944:112608,0);
        std::ifstream f(dir+"/ta_"+std::to_string(i)+".cubin",std::ios::binary);
        need(f.read(bytes.data(),bytes.size()).good() && f.peek()==EOF && !f.bad()
             && b47::digest_bytes(bytes)==digest,"PT image");
        auto query=reinterpret_cast<Query>(dlsym(RTLD_DEFAULT,"cuFuncGetParamInfo"));
        need(query,"parameter introspection");
        cuda_ok(cuModuleLoadData(&module,bytes.data()),"load PT");
        try {
            cuda_ok(cuModuleGetFunction(&fn,module,norm?"_row_ln_kernel":"_swi_t9"),"PT name");
            size_t offset=0,size=0;
            unsigned cursor=0;
            unsigned count=norm?14:6;
            for(unsigned k=0;k<count;++k){
                const unsigned width=(norm?(k>=5 && k<12):(k==3))?4:8;
                cursor=(cursor+width-1)/width*width;
                cuda_ok(query(fn,k,&offset,&size),"PT slot");
                need(offset==cursor && size==width,"PT ABI");
                cursor+=width;
            }
            need(query(fn,count,&offset,&size)==CUDA_ERROR_INVALID_VALUE,"PT trailing parameter");
            if(!norm)cuda_ok(cuFuncSetAttribute(fn,CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES,
                                                65536),"PT shared memory");
        }catch(...){cuModuleUnload(module);throw;}
    }
    void launch(const Invocation& op)const{
        const bool norm=index==9;
        need(op.index==index && op.args.size()==(norm?14:6) && op.smem==(norm?64u:65536u) &&
             op.threads==(norm?64u:128u),"PT launch");
        std::array<U,14> args{};
        std::array<void*,14> fields{};
        for(size_t i=0;i<op.args.size();++i){
            args[i]=op.args[i];
            fields[i]=&args[i];
        }
        cuda_ok(cuLaunchKernel(fn,op.grid[0],op.grid[1],op.grid[2],op.threads,1,1,
                               op.smem,nullptr,fields.data(),nullptr),"PT launch");
    }
    void close(){
        if(module){cuda_ok(cuModuleUnload(module),"release PT");module=nullptr;}
    }
    ~PTMember(){if(module)cuModuleUnload(module);}
};

class Engine {
    const pid_t pid=getpid();
    const std::thread::id owner=std::this_thread::get_id();
    const b83b::Config cfg;
    CUcontext context=nullptr;
    b83b::Driver ta;
    PTMember norm,swi;
    std::vector<Block> layers;
    U projects=0;
    bool closed=false,failed=false,releasing=false;
    static b83b::Config qualify(b83b::Config c){
        small_size(c.n);
        need(device_policy()==c.reduced_precision_reduction,"cuBLAS mode");
        return c;
    }
    void check()const{
        need(!closed && pid==getpid() && owner==std::this_thread::get_id(),"small session");
        CUcontext current=nullptr;
        cuda_ok(cuCtxGetCurrent(&current),"small context");
        need(current && current==context,"foreign CUDA context");
    }
    void release(){
        check();
        stream_policy();
        need(!releasing,"prior close failed, terminate worker");
        releasing=true;
        // Close synchronizes both TA streams, including on an aborted graph.
        ta.close();
        // ATen or PT work may have followed the last TA submission.
        cuda_ok(cuStreamSynchronize(nullptr),"finish stack");
        norm.close();swi.close();
        closed=true;
    }
    friend class Block;
    T attend(const a70::Block& layer,const T& x,const a70::Trace& trace) {
        need(!trace && layer.plan.n==cfg.n,"TA scope");
        const at::Device dev(at::kCUDA,0);
        dense(x,layer.plan.z,at::kBFloat16,dev);
        auto clone=at::empty_like(x);
        b83::IO io{};
        io.x={ptr(x),x.nbytes()};
        io.clone={ptr(clone),clone.nbytes()};
        for(unsigned d=0;d<2;++d)for(unsigned j=0;j<8;++j){
            auto& w=layer.pair.at(b83b::suffix(d,j));
            need(w.device()==dev && w.is_contiguous() && w.scalar_type()==at::kFloat &&
                 !w.requires_grad() && w.nbytes()==b83::sizes[j],"small weight");
            io.w[d][j]={ptr(w),w.nbytes()};
        }
        ta.run(io);
        return clone;
    }
    void project(const PTPlan& plan,const T& x,const T& g,const T& b,T& y,const T& w,T& h){
        need(plan==plan_pt(cfg.n,ptr(x),ptr(g),ptr(b),ptr(y),ptr(w),ptr(h)),"PT binding");
        norm.launch(plan.norm);
        swi.launch(plan.swi);
        ++projects;
    }
public:
    Engine(const b47::Directory& dir,unsigned depth,const b83b::Config& config):
        cfg(qualify(config)),ta(cfg),norm(cfg.image_dir,9),swi(cfg.image_dir,2) {
        need(depth>0 && depth<=48,"small depth");
        cuda_ok(cuCtxGetCurrent(&context),"small current");
        layers.reserve(depth);
        for(unsigned i=0;i<depth;++i)layers.emplace_back(dir,i,cfg.n,at::Device(at::kCUDA,0));
    }
    std::pair<T,T> run(T s,T z){
        check();
        need(!failed,"small stack failed");
        failed=true;
        need(device_policy()==cfg.reduced_precision_reduction,"policy drift");
        for(auto& l:layers)std::tie(s,z)=l.run(*this,s,z);
        failed=false;
        return {s,z};
    }
    std::vector<I> finish(U calls){
        check();
        need(!failed && calls && projects==calls,"incomplete PT");
        failed=true;
        release();
        auto t=ta.stats();
        const bool graph=cfg.mode==b83b::Mode::Graph;
        need(t.closed && !t.poisoned && t.clones==calls && t.refresh_copies==17*calls &&
             t.completed_submissions==calls && t.captures==U(graph) &&
             t.warm_pairs==2*U(graph) && t.eager_pairs==(graph?0:calls) &&
             t.replays==(graph?calls:0),"TA accounting");
        return {I(projects),I(t.eager_pairs),I(t.replays),I(t.captures),I(t.warm_pairs),
                I(t.refresh_copies),I(t.clones),I(t.host_mm),I(t.host_leaf),I(t.arena),I(t.blas_workspace)};
    }
    void abort(){
        failed=true;
        if(!closed) release();
    }
};
} // namespace a84
