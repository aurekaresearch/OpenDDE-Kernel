#include "b83b_driver.hpp"
#if defined(B83B_MAC_CONTROL) && defined(__APPLE__)
#include "b83b_mock.hpp"
#else
#include <cuda.h>
#include <cublas_v2.h>
#include <dlfcn.h>
#endif
#include <fstream>
#include <thread>
#include <unistd.h>

namespace b83b {
namespace {
static_assert(sizeof(CUdeviceptr)==8 && sizeof(void*)==8 && sizeof(int)==4 &&
              std::endian::native==std::endian::little);
using b83::require;
constexpr char ptx[]=
#include "b83b_leaf.inc"
;
void check(CUresult rc,const char* what){
    if(rc!=CUDA_SUCCESS)
        throw std::runtime_error(std::string("B83b CUDA ")+what+" rc="+std::to_string(int(rc)));
}
void blas(cublasStatus_t rc,const char* what){
    if(rc!=CUBLAS_STATUS_SUCCESS)
        throw std::runtime_error(std::string("B83b cuBLAS ")+what+" rc="+std::to_string(int(rc)));
}
using Query=CUresult (*)(CUfunction,std::size_t,std::size_t*,std::size_t*);
Query inspect_fn(){
#if defined(B83B_MAC_CONTROL) && defined(__APPLE__)
    return &cuFuncGetParamInfo;
#else
    return reinterpret_cast<Query>(dlsym(RTLD_DEFAULT,"cuFuncGetParamInfo"));
#endif
}
std::string image_bytes(const std::string& dir,const ta50::Image& obj){
    std::ifstream in(dir+"/ta_"+std::to_string(obj.index)+".cubin",std::ios::binary);
    std::string data(obj.length,0);
    require(in.read(data.data(),obj.length).good() && in.peek()==EOF && !in.bad(),"image length");
    require(b47::digest_bytes(data)==obj.sha,"image SHA");
    return data;
}
void free_stream(CUstream s){
    CUstreamCaptureStatus state{};
    check(cuStreamIsCapturing(s,&state),"stream status");
    require(state==CU_STREAM_CAPTURE_STATUS_NONE,"foreign capture");
}
} // namespace

struct Driver::Impl final {
    const pid_t pid=getpid();
    const std::thread::id thread=std::this_thread::get_id();
    CUcontext ctx=nullptr;
    Mode mode=Mode::Eager;
    Stats count{};
    bool busy=false, pending=false, capturing=false;
    std::unique_ptr<b83::Sequence> seq;
    CUdeviceptr arena=0,scratch=0;
    CUstream side=nullptr;
    CUevent ready=nullptr,done=nullptr;
    cublasHandle_t handle=nullptr;
    std::array<CUmodule,5> modules{};
    std::array<CUfunction,5> fn{};
    CUgraph graph=nullptr;
    CUgraphExec exec=nullptr;
    void owner()const{
        require(pid==getpid()&&thread==std::this_thread::get_id(),"foreign owner");
        CUcontext actual=nullptr;
        check(cuCtxGetCurrent(&actual),"current");
        require(actual&&actual==ctx,"foreign context");
    }
    void prepare(const Config& cfg){
        require(cfg.caller_sealed&&!cfg.image_dir.empty(),"need sealed caller and image directory");
        require(cfg.mode==Mode::Eager||cfg.mode==Mode::Graph,"mode");
        mode=cfg.mode;
        count.arena=b83::bytes(cfg.n);
        count.blas_workspace=32u<<20;
        (void)b83::resolve(cfg.n,{256,count.arena},cfg.route); // decline before allocation
        check(cuCtxGetCurrent(&ctx),"current");
        require(ctx,"caller must supply current primary context");
        free_stream(nullptr);
        int devices=0;
        CUdevice dev{};
        check(cuDeviceGetCount(&devices),"device count");
        check(cuCtxGetDevice(&dev),"device");
        auto attr=[&](CUdevice_attribute key){
            int x=0;
            check(cuDeviceGetAttribute(&x,key,dev),"attribute");
            return x;
        };
        require(devices==1&&dev==0&&attr(CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR)==8&&
                attr(CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR)==0&&
                attr(CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT)==108&&
                attr(CU_DEVICE_ATTRIBUTE_WARP_SIZE)==32&&
                attr(CU_DEVICE_ATTRIBUTE_MAX_THREADS_PER_BLOCK)>=256&&
                attr(CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_BLOCK_OPTIN)>=81920,
                "expected single SM80 target");
        CUcontext primary=nullptr;
        check(cuDevicePrimaryCtxRetain(&primary,dev),"primary retain");
        check(cuDevicePrimaryCtxRelease(dev),"primary release");
        require(primary==ctx,"not primary");
        const auto inspect=inspect_fn();
        require(inspect,"cuFuncGetParamInfo missing");
        std::array<std::string,4> data;
        for(unsigned j=0;j<4;++j)data[j]=image_bytes(cfg.image_dir,b83::images[j].image);
        auto slot=[&](CUfunction f,unsigned k,ta50::Slot s){
            std::size_t off=0,len=0;
            check(inspect(f,k,&off,&len),"query parameter");
            require(off==s.offset&&len==s.bytes,"CUDA parameter mismatch");
        };
        for(unsigned j=0;j<4;++j){
            auto& obj=b83::images[j].image;
            check(cuModuleLoadData(&modules[j],data[j].data()),"load CUBIN");
            check(cuModuleGetFunction(&fn[j],modules[j],obj.name.c_str()),"entry");
            for(unsigned k=0;k<obj.slots.size();++k)slot(fn[j],k,obj.slots[k]);
            if(obj.shared)check(cuFuncSetAttribute(fn[j],CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES,
                                                  int(obj.shared)),"shared memory");
        }
        check(cuModuleLoadData(&modules[4],ptx),"assemble static leaves");
        check(cuModuleGetFunction(&fn[4],modules[4],"b83_leaf"),"leaf entry");
        slot(fn[4],0,{0,8});slot(fn[4],1,{8,8});slot(fn[4],2,{16,4});slot(fn[4],3,{20,4});
        check(cuStreamCreate(&side,CU_STREAM_NON_BLOCKING),"side");
        check(cuEventCreate(&ready,CU_EVENT_DISABLE_TIMING),"ready");
        check(cuEventCreate(&done,CU_EVENT_DISABLE_TIMING),"done");
        check(cuMemAlloc(&arena,count.arena),"private arena");
        check(cuMemAlloc(&scratch,count.blas_workspace),"BLAS scratch");
        require(arena%256==0&&scratch%256==0,"allocation alignment");
        seq=std::make_unique<b83::Sequence>(cfg.n,b83::Region{arena,count.arena},cfg.route);
        blas(cublasCreate(&handle),"create");
        int version=0;
        blas(cublasGetVersion(handle,&version),"version");
        require(version>=130000&&version<140000,"expected cuBLAS 13");
        blas(cublasSetPointerMode(handle,CUBLAS_POINTER_MODE_HOST),"host scalars");
        auto math=cfg.reduced_precision_reduction?CUBLAS_DEFAULT_MATH:
            static_cast<cublasMath_t>(CUBLAS_MATH_DISALLOW_REDUCED_PRECISION_REDUCTION);
        blas(cublasSetMathMode(handle,math),"reduction");
        blas(cublasSetStream(handle,side),"side stream");
        // Setting stream resets workspace; bind it last. Exclusive to one serial sequence.
        blas(cublasSetWorkspace(handle,reinterpret_cast<void*>(scratch),count.blas_workspace),"workspace");
    }
    void device_range(b83::Region r,U need)const{
        b83::check(r,need);
        require(b83::separate({r.addr,need},{scratch,count.blas_workspace}),"scratch alias");
        CUcontext c=nullptr;
        CUmemorytype t{};
        check(cuPointerGetAttribute(&c,CU_POINTER_ATTRIBUTE_CONTEXT,r.addr),"allocation context");
        check(cuPointerGetAttribute(&t,CU_POINTER_ATTRIBUTE_MEMORY_TYPE,r.addr),"allocation type");
        require(c==ctx&&t==CU_MEMORYTYPE_DEVICE,"foreign storage");
        CUdeviceptr lo=0;std::size_t len=0;
        check(cuMemGetAddressRange(&lo,&len,r.addr),"allocation");
        require(lo<=r.addr&&r.addr-lo<=len&&need<=len-(r.addr-lo),"out of range");
    }
    void copy(b83::Copy c){
        pending=true;
        check(cuMemcpyDtoDAsync(c.dst,c.src,c.bytes,nullptr),"D2D");
        if(c.src==seq->plan().target)++count.clones;
        else ++count.refresh_copies;
    }
    void side_wait_owner(){
        check(cuEventRecord(ready,nullptr),"ready record");
        check(cuStreamWaitEvent(side,ready,0),"ready wait");
    }
    void owner_wait_side(){
        check(cuEventRecord(done,side),"done record");
        check(cuStreamWaitEvent(nullptr,done,0),"done wait");
    }
    void leaf(const b83::Event& e){
        using E=b83::Event;
        if(e.kind==E::fill_bf16_one){
            check(cuMemsetD16Async(e.dst,0x3f80,e.count,side),"BF16 ones");
        }else{
            unsigned op;
            switch(e.kind){
            case E::cast_f32_bf16: op=0;break;
            case E::subtract_one: op=1;break;
            case E::multiply_1e9: op=2;break;
            case E::ne_zero_u8: op=3;break;
            default:throw std::logic_error("unexpected leaf");
            }
            U dst=e.dst,src=e.src;
            unsigned n=e.count;
            void* fields[]={&dst,&src,&n,&op};
            check(cuLaunchKernel(fn[4],(n+255)/256,1,1,256,1,1,0,side,fields,nullptr),"leaf");
        }
        ++count.host_leaf;
    }
    void submit(const ta50::Step& s){
        auto [m,n,k]=s.shape;
        if(s.kind==ta50::Step::mm){
            auto ptr=[&](unsigned j){return reinterpret_cast<void*>(s.args.at(j).bits);};
            const float one=1,zero=0;
            blas(cublasGemmEx(handle,CUBLAS_OP_T,CUBLAS_OP_N,int(m),int(n),int(k),&one,
                ptr(0),CUDA_R_16BF,int(k),ptr(1),CUDA_R_16BF,int(k),&zero,
                ptr(2),CUDA_R_16BF,int(m),CUBLAS_COMPUTE_32F,CUBLAS_GEMM_DEFAULT),"TN");
            ++count.host_mm;
            return;
        }
        auto owned=s;
        auto args=b83::fields(owned);
        const auto& desc=b83::descriptor(s.index);
        const auto j=std::size_t(&desc-b83::images);
        check(cuLaunchKernel(fn.at(j),m,n,k,desc.image.threads,1,1,desc.image.shared,side,
                             args.data(),nullptr),desc.image.name.c_str());
        ++count.host_kernels.at(j);
    }
    void body(const std::vector<b83::Event>& events){
        for(auto& e:events){
            if(e.kind==b83::Event::submit)submit(e.step);
            else leaf(e);
        }
    }
    void side_body(const std::vector<b83::Event>& events){body(events);++count.warm_pairs;}
    void capture_side_body(const std::vector<b83::Event>& events){
        check(cuStreamBeginCapture(side,CU_STREAM_CAPTURE_MODE_THREAD_LOCAL),"capture begin");
        capturing=true;
        try{body(events);}
        catch(...){
            // End even an invalidated capture. Preserve the original failure.
            auto rc=cuStreamEndCapture(side,&graph);
            capturing=rc!=CUDA_SUCCESS&&rc!=CUDA_ERROR_STREAM_CAPTURE_INVALIDATED;
            throw;
        }
        auto rc=cuStreamEndCapture(side,&graph);
        capturing=rc!=CUDA_SUCCESS&&rc!=CUDA_ERROR_STREAM_CAPTURE_INVALIDATED;
        check(rc,"capture end");
        require(graph,"null graph");
        check(cuGraphInstantiateWithFlags(&exec,graph,0),"instantiate");
        ++count.captures;
    }
    void replay_owner(){
        check(cuGraphLaunch(exec,nullptr),"replay");
        ++count.replays;
    }
    void run(const IO& io){
        require(!busy&&!count.poisoned&&!count.closed,"inactive session");
        owner();free_stream(nullptr);free_stream(side);
        const auto& p=seq->plan();
        auto t=b83::bind(p,io);
        device_range(io.x,t.clone.bytes);device_range(io.clone,t.clone.bytes);
        for(const auto& d:io.w)for(unsigned j=0;j<8;++j)device_range(d[j],b83::sizes[j]);
        busy=true;
        try{
            if(mode==Mode::Graph)seq->enqueue(*this,io);
            else{
                for(auto c:t.refresh)copy(c);
                side_wait_owner();body(p.body);owner_wait_side();
                ++count.eager_pairs;
                copy(t.clone);
            }
            ++count.completed_submissions;
            busy=false;
        }catch(...){busy=false;count.poisoned=true;throw;}
    }
    void synchronize(){
        require(!busy&&!count.closed,"inactive sync");
        owner();free_stream(nullptr);if(side)free_stream(side);
        if(!pending)return;
        auto a=side?cuStreamSynchronize(side):CUDA_SUCCESS;
        auto b=cuStreamSynchronize(nullptr);
        if(a!=CUDA_SUCCESS||b!=CUDA_SUCCESS)count.poisoned=true;
        check(a,"side sync");check(b,"owner sync");
        pending=false;
    }
    void close(){
        if(count.closed)return;
        require(!busy,"busy close");
        if(!ctx){count.closed=true;return;}
        owner();
        bool was=count.poisoned;
        count.poisoned=true;
        if(capturing){
            auto rc=cuStreamEndCapture(side,&graph);
            if(rc!=CUDA_ERROR_STREAM_CAPTURE_INVALIDATED)check(rc,"abort capture");
            capturing=false;
        }
        synchronize();
        if(exec){check(cuGraphExecDestroy(exec),"free graph exec");exec=nullptr;}
        if(graph){check(cuGraphDestroy(graph),"free graph");graph=nullptr;}
        if(handle){blas(cublasDestroy(handle),"destroy");handle=nullptr;}
        if(done){check(cuEventDestroy(done),"free done");done=nullptr;}
        if(ready){check(cuEventDestroy(ready),"free ready");ready=nullptr;}
        if(side){check(cuStreamDestroy(side),"free side");side=nullptr;}
        for(auto& mod:modules)if(mod){check(cuModuleUnload(mod),"unload");mod=nullptr;}
        if(scratch){check(cuMemFree(scratch),"release BLAS");scratch=0;}
        if(arena){check(cuMemFree(arena),"release private");arena=0;}
        count.closed=true;
        count.poisoned=was;
    }
    // No blind frees from a foreign thread/context or on failed synchronization.
    // Caller MUST close explicitly to observe errors. Destructor is best effort.
    ~Impl(){try{close();}catch(...){}}
};
Driver::Driver(const Config& cfg):x(std::make_unique<Impl>()){x->prepare(cfg);}
Driver::~Driver()=default;
void Driver::run(const IO& io){x->run(io);}
void Driver::synchronize(){x->synchronize();}
void Driver::close(){x->close();}
Stats Driver::stats()const{return x->count;}
} // b83b
