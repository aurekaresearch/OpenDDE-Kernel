#include "recycle.hpp"
#include "full_width.hpp"
#include "ta_driver.hpp"
#include "pair_launch.hpp"
#include "f116.hpp"
#include <cuda.h>
#include <cublas_v2.h>
#include <dlfcn.h>
#include <bit>
#include <map>
#include <stdexcept>
#include <thread>
#include <unistd.h>
#include <algorithm>
#include <cstdio>
#include "pair_launch.hpp"
#include <array>
#include <stdexcept>
// Host-only bridge. Input commands must already have passed the full original
// resolver, ownership, storage and relocation checks. No graph or hook bypass.
namespace front {
using U=unsigned;
using L=unsigned long long;
struct Call {
    U at;
    const char* entry;
    std::array<L,3> ptr;
    U rows,n,pitch,grid;
    static constexpr U threads=256,dynamic_bytes=65536;
};
using List=std::vector<Call>;
inline List decode(const pair52::Commands& cmds,U n,U sm=80){
    auto need=[](bool ok){if(!ok)throw std::invalid_argument("front ABI");};
    need(n>0 && n<=2147483647u/512/n && (n>128 || !(n%2)) && sm==80);
    const U pitch=(n+15)/16*16, total=n*n;
    List v;
    U pt=0;
    for(U i=0;i<cmds.size();i++){
        using A=ta50::Argument;
        using S=ta50::Step;
        auto s=std::get_if<S>(&cmds[i].payload);
        if(!s)continue;
        auto arg=[&](U j,A::Type t=A::ptr){
            auto a=s->args.at(j);
            need(a.type==t);
            return a.bits;
        };
        auto emit=[&](const char* name,U rows,U cols,L x,L w,L y,L physical,U perrow){
            Call call{i,name,{x,w,y},rows,n,pitch,(rows+127)/128*(cols/128)};
            L bytes[]={physical*1024,L(cols)*1024,L(rows)*perrow};
            for(U a=0;a<3;a++){
                L p=call.ptr[a];
                need(p && !(p%16) && p<=~L(0)-bytes[a]);
                for(U b=0;b<a;b++)
                    need(p+bytes[a]<=call.ptr[b] || call.ptr[b]+bytes[b]<=p);
            }
            v.push_back(call);
        };
        if(s->name=="tm.out.pg" || s->name=="tm.in.pg"){
            const bool span=pair52::image(s->index).name=="_k_span14";
            need(s->kind==S::kernel && s->args.size()==9 && v.size()<2
              && s->name==(v.empty()?"tm.out.pg":"tm.in.pg")
              && (span || pair52::image(s->index).name=="_k_proj14")
              && arg(4,A::i32)==n && arg(5,A::i32)==pitch/8
              && arg(6,A::i32)==(span?(n*pitch+127)/128:(n+127)/128)
              && !arg(7) && !arg(8) && (pitch*pitch)%128==0);
            emit("project_pg",pitch*pitch,2048,arg(0),arg(1),arg(3),total,2048);
        }else if(s->name=="ta.start.heads" || s->name=="ta.end.heads"){
            need(s->kind==S::mm && s->args.size()==3 && (v.size()==2 || v.size()==3)
              && s->name==(v.size()==2?"ta.start.heads":"ta.end.heads")
              && s->shape==std::array<U,3>{2048,total,512});
            emit("project_kvqg",total,2048,arg(1),arg(0),arg(2),total,4096);
        }else if(s->name.ends_with(".swi")){
            need(pt<total && s->kind==S::kernel && v.size()>=4
              && s->name=="pt."+std::to_string(pt/524288)+".swi" && s->args.size()==6
              && pair52::image(s->index).name=="_swi_t9" && !arg(4) && !arg(5));
            U m=std::min(total-pt,524288u);
            need(arg(3,A::i32)==m);
            emit("project_swi",m,4096,arg(0),arg(1),arg(2),m,4096);
            pt+=m;
        }
    }
    need(pt==total && v.size()==4+(total+524287)/524288);
    return v;
}
}
// Inputs are the already validated, relocated commands of native 62.
// No pointer from a decoded call may survive Driver::enqueue.
namespace jointsites {
using L=front::L;
using U=unsigned;
struct Site {
    front::Call call;
    L x,w,y; // extents, bytes
    U use;  // consumer index (biasTile for KV)
    L out,bytes;
};
using List=std::vector<Site>;
inline List read(const pair52::Commands& cmds,U n,const f116::Pair* p,const pair53::Inputs& args){
    auto check=[](bool ok){if(!ok)throw std::invalid_argument("shadow consumer");};
    auto fits=[](pair53::Range r,L addr,L bytes){
        return addr>=r.ptr && bytes<=r.bytes && addr-r.ptr<=r.bytes-bytes;
    };
    auto scratch=[&](L p0,L bytes){
        check(fits(args.workspace,p0,bytes)||fits(args.result,p0,bytes));
    };
    auto calls=front::decode(cmds,n);
    List ret;
    for(U j=0;j<calls.size();++j){
        const auto& a=calls[j];
        const bool pg=j<2,kv=j>=2&&j<4;
        const L plane=L(n)*n*1024,pad=L(a.pitch)*a.pitch*1024;
        Site s{a,pg?plane:L(a.rows)*1024,L(j<4?2048:4096)*1024,
               L(a.rows)*(pg?2048:4096),a.at+1,0,pg?pad:kv?plane:L(a.rows)*1024};
        scratch(a.ptr[0],s.x);
        check(fits(args.weights,a.ptr[1],s.w));
        scratch(a.ptr[2],s.y);
        if(kv){
            const auto& d=p[j-2];
            check(d.mat==a.ptr[2] && d.n==n && d.nt==(n+63)/64 &&
                std::get<ta50::Step>(cmds.at(s.use).payload).name==
                    (j==2?"ta.start.biasTile":"ta.end.biasTile"));
            s.out=d.out;
        }else{
            const auto& g=std::get<b50b::Gemm>(cmds.at(s.use).payload);
            check(g.b==a.ptr[2] && g.alpha==1 && g.beta==0);
            if(pg)check(g.batch==512 && g.m==int(a.pitch) && g.n==g.k && g.m==g.k &&
                g.a==g.b+pad && g.stride_c==L(a.pitch)*a.pitch && g.ldc==g.m &&
                (g.ta==b50b::Trans::T)==(j==0) && g.ta!=g.tb);
            else check(g.batch==1 && g.m==512 && g.n==int(a.rows) && g.k==2048 &&
                g.ldc==512 && g.ta==b50b::Trans::T && g.tb==b50b::Trans::N);
            s.out=g.c;
        }
        scratch(s.out,s.bytes);
        check(s.out+s.bytes<=a.ptr[2] || a.ptr[2]+s.y<=s.out);
        ret.push_back(s);
    }
    const auto& end=std::get<ta50::Step>(cmds.back().payload);
    check(end.name=="pt.add" && end.args.at(2).bits==args.result.ptr &&
          args.result.bytes==L(n)*n*1024);
    return ret;
}
}
namespace ta50 {
static_assert(sizeof(CUdeviceptr)==8 && sizeof(int)==4 && std::endian::native==std::endian::little);
static void ensure(bool ok,const char* msg){if(!ok)throw std::runtime_error(msg);}
static void cu(CUresult rc){
    if(rc!=CUDA_SUCCESS){
        const char* text=nullptr;
        cuGetErrorString(rc,&text);
        throw std::runtime_error(text?text:"CUDA failure");
    }
}
static void blas(cublasStatus_t rc){
    if(rc!=CUBLAS_STATUS_SUCCESS)throw std::runtime_error("cuBLAS "+std::to_string(int(rc)));
}
template<class Fn> static Fn symbol(void* lib,const char* key){
    auto fn=dlsym(lib,key);
    ensure(fn,key);
    return reinterpret_cast<Fn>(fn);
}
struct Lib {
    void* handle=dlopen("libcublas.so.13",RTLD_NOW|RTLD_LOCAL);
    Lib(){ensure(handle,"cuBLAS 13 required");}
    Lib(const Lib&)=delete;
    ~Lib(){dlclose(handle);}
};
struct Api {
    Lib lib;
    using Gemm=cublasStatus_t (*)(cublasHandle_t,cublasOperation_t,cublasOperation_t,
        int,int,int,const void*,const void*,cudaDataType_t,int,const void*,cudaDataType_t,int,
        const void*,void*,cudaDataType_t,int,cublasComputeType_t,cublasGemmAlgo_t);
    using Strided=cublasStatus_t (*)(cublasHandle_t,cublasOperation_t,cublasOperation_t,
        int,int,int,const void*,const void*,cudaDataType_t,int,long long,
        const void*,cudaDataType_t,int,long long,const void*,void*,cudaDataType_t,int,long long,
        int,cublasComputeType_t,cublasGemmAlgo_t);
    Strided batched=symbol<Strided>(lib.handle,"cublasGemmStridedBatchedEx");
    using Query=CUresult (*)(CUfunction,size_t,size_t*,size_t*);
    Query inspect=symbol<Query>(RTLD_DEFAULT,"cuFuncGetParamInfo");
    decltype(&cublasCreate) create=symbol<decltype(&cublasCreate)>(lib.handle,"cublasCreate_v2");
    decltype(&cublasDestroy) destroy=symbol<decltype(&cublasDestroy)>(lib.handle,"cublasDestroy_v2");
    decltype(&cublasGetVersion) version=symbol<decltype(&cublasGetVersion)>(lib.handle,"cublasGetVersion_v2");
    Gemm mm=symbol<Gemm>(lib.handle,"cublasGemmEx");
};
void Driver::link_check(){Api check;}
struct Driver::Impl {
    Api api;
    const pid_t pid=getpid();
    const std::thread::id owner=std::this_thread::get_id();
    CUcontext ctx=nullptr;
    cublasHandle_t handle=nullptr;
    std::map<unsigned,CUmodule> modules;
    std::map<unsigned,CUfunction> functions;
    std::string dir;
    b49::Target target{};
    std::unique_ptr<b49::Library> library;
    std::unique_ptr<pair56::Program> program;
    bool failed=false, in_flight=false;
    static constexpr unsigned compression=0;
#include "range_driver.inc"
    explicit Impl(const std::string& root):dir(root){}
    ~Impl(){
        if(getpid()!=pid || owner!=std::this_thread::get_id())return;
        CUcontext current=nullptr;
        if(cuCtxGetCurrent(&current)!=CUDA_SUCCESS || current!=ctx)return;
        if(in_flight)cuStreamSynchronize(nullptr);
        cleanup117();
        if(handle)api.destroy(handle);
        for(auto [id,module]:modules)if(module)cuModuleUnload(module);
    }
    void open(){
        cu(cuCtxGetCurrent(&ctx));
        ensure(ctx,"current context required");
        CUdevice gpu;
        int count=0;
        cu(cuDeviceGetCount(&count));cu(cuCtxGetDevice(&gpu));
        auto attr=[gpu](CUdevice_attribute a){int v=0;cu(cuDeviceGetAttribute(&v,a,gpu));return v;};
        ensure(count==1 && attr(CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR)==8 &&
               attr(CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR)==0 &&
               attr(CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT)==108 &&
               attr(CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_BLOCK_OPTIN)>=49152,"expected A800 geometry");
        target={80,unsigned(attr(CU_DEVICE_ATTRIBUTE_WARP_SIZE)),
                   unsigned(attr(CU_DEVICE_ATTRIBUTE_MAX_THREADS_PER_BLOCK)),
                   unsigned(attr(CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_BLOCK_OPTIN))};
        CUcontext primary=nullptr;
        cu(cuDevicePrimaryCtxRetain(&primary,gpu));
        cu(cuDevicePrimaryCtxRelease(gpu));
        ensure(ctx==primary,"primary context required");
        blas(api.create(&handle));
        int version=0;
        blas(api.version(handle,&version));
        ensure(version>=130000 && version<140000,"cuBLAS version");
    }
    void prepare(unsigned index){
        if(functions.contains(index))return;
        const auto& obj=pair52::image(index);
        auto binary=pair52::read_image(dir,index);
        auto& module=modules[index];
        cu(cuModuleLoadData(&module,binary.data()));
        CUfunction fn{};
        cu(cuModuleGetFunction(&fn,module,obj.name.c_str()));
        for(size_t i=0;i<obj.slots.size();++i){
            size_t start=0,width=0;
            cu(api.inspect(fn,i,&start,&width));
            ensure(start==obj.slots[i].offset && width==obj.slots[i].bytes,"runtime slot mismatch");
        }
        if(obj.shared)cu(cuFuncSetAttribute(fn,CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES,obj.shared));
        functions.emplace(index,fn);
    }
    void begin(){
        ensure(!failed && getpid()==pid && owner==std::this_thread::get_id(),"invalid owner");
        CUcontext current=nullptr;
        cu(cuCtxGetCurrent(&current));ensure(current==ctx,"context changed");
        CUstreamCaptureStatus capture{};
        cu(cuStreamIsCapturing(nullptr,&capture));
        ensure(capture==CU_STREAM_CAPTURE_STATUS_NONE,"capture");
        failed=true;
    }
    void range(pair53::Range a){
        CUcontext allocation_ctx=nullptr;
        CUmemorytype kind{};
        cu(cuPointerGetAttribute(&allocation_ctx,CU_POINTER_ATTRIBUTE_CONTEXT,a.ptr));
        cu(cuPointerGetAttribute(&kind,CU_POINTER_ATTRIBUTE_MEMORY_TYPE,a.ptr));
        ensure(allocation_ctx==ctx && kind==CU_MEMORYTYPE_DEVICE,"wrong context or memory");
        CUdeviceptr lo=0;
        size_t bytes=0;
        cu(cuMemGetAddressRange(&lo,&bytes,a.ptr));
        ensure(a.ptr>=lo && a.ptr-lo<=bytes && a.bytes<=bytes-(a.ptr-lo),"allocation too short");
    }
    void check_once(const std::vector<b48::Region>& regions){
        begin();
        ensure(!program,"configured driver");
        for(auto& a:regions)range({a.address,a.capacity});
    }
    void submit(const b50b::Zero2D& z){
        cu(cuMemsetD2D8Async(z.dst,z.pitch_bytes,0,z.width_bytes,z.height,nullptr));
    }
    void submit(const b50b::Gemm& g){
        auto a=reinterpret_cast<const void*>(g.a);
        auto b=reinterpret_cast<const void*>(g.b);
        auto c=reinterpret_cast<void*>(g.c);
        auto ta=g.ta==b50b::Trans::T?CUBLAS_OP_T:CUBLAS_OP_N;
        auto tb=g.tb==b50b::Trans::T?CUBLAS_OP_T:CUBLAS_OP_N;
        if(g.batch==1){
            blas(api.mm(handle,ta,tb,g.m,g.n,g.k,&g.alpha,
                        a,CUDA_R_16BF,g.lda,b,CUDA_R_16BF,g.ldb,&g.beta,c,CUDA_R_16BF,g.ldc,
                        CUBLAS_COMPUTE_32F,CUBLAS_GEMM_DEFAULT));
        }else{
            blas(api.batched(handle,ta,tb,g.m,g.n,g.k,&g.alpha,
                             a,CUDA_R_16BF,g.lda,g.stride_a,b,CUDA_R_16BF,g.ldb,g.stride_b,
                             &g.beta,c,CUDA_R_16BF,g.ldc,g.stride_c,g.batch,
                             CUBLAS_COMPUTE_32F,CUBLAS_GEMM_DEFAULT));
        }
    }
    void submit(Step& op){
        auto& a=op.args;
        auto [m,n,k]=op.shape;
        switch(op.kind){
            case Step::ones:
                cu(cuMemsetD8Async(a.at(0).bits,1,m,nullptr));
                break;
            case Step::mm:{
                // C = A^T B in column-major storage; both strides are K.
                const float one=1.f,zero=0.f;
                auto ptr=[&](size_t j){return reinterpret_cast<void*>(a.at(j).bits);};
                // Split only the columns of the column-major result. Avoid
                // indexing a single cuBLAS output of more than 2^32 elements.
                // K, B stride and each FP32 reduction are unchanged.
                const unsigned span=(m==2048 && uint64_t(n)*m>UINT32_MAX)?524288u:n;
                for(unsigned start=0;start<n;start+=span){
                    const auto count=std::min<unsigned>(span,n-start);
                    const auto src=static_cast<unsigned char*>(ptr(1))+uint64_t(start)*k*2;
                    auto dst=static_cast<unsigned char*>(ptr(2))+uint64_t(start)*m*2;
                    blas(api.mm(handle,CUBLAS_OP_T,CUBLAS_OP_N,m,count,k,&one,
                        ptr(0),CUDA_R_16BF,k,src,CUDA_R_16BF,k,&zero,dst,CUDA_R_16BF,m,
                        CUBLAS_COMPUTE_32F,CUBLAS_GEMM_DEFAULT));
                }
                break;
            }
            case Step::kernel:{
                const auto& obj=pair52::image(op.index);
                std::array<void*,16> fields{};
                for(size_t j=0;j<a.size();++j)fields.at(j)=&a[j].bits;
                cu(cuLaunchKernel(functions.at(op.index),m,n,k,obj.threads,1,1,obj.shared,
                                  nullptr,fields.data(),nullptr));
                break;
            }
        }
    }
};
Driver::Driver(const std::string& dir):impl(std::make_unique<Impl>(dir)){strict20::policy();impl->open();}
Driver::~Driver()=default;
void Driver::run(const b48::Plan& plan,const b48::Route& route,const std::vector<b48::Region>& regions){
    auto& d=*impl;
    auto steps=resolve(plan,route,regions);
    d.check_once(regions);
    for(auto& op:steps)if(op.kind==Step::kernel)d.prepare(op.index);
    d.in_flight=true;
    for(auto& op:steps)d.submit(op);
    cu(cuStreamSynchronize(nullptr));
    d.in_flight=d.failed=false;
}
void Driver::run_pair(const b48::Plan& p,const b48::Route& r,const std::vector<b48::Region>& regions){
    auto& d=*impl;
    d.check_once(regions);
    if(!d.library)d.library=std::make_unique<b49::Library>(pair52::load(d.dir));
    auto commands=pair52::resolve(p,r,regions,*d.library,d.target);
    for(auto& c:commands){
        auto s=std::get_if<Step>(&c.payload);
        if(s && s->kind==Step::kernel)d.prepare(s->index);
    }
    d.in_flight=true;
    for(auto& c:commands)std::visit([&](auto& item){d.submit(item);},c.payload);
    cu(cuStreamSynchronize(nullptr));
    d.in_flight=d.failed=false;
}
const pair56::Program& Driver::configure(unsigned n,pair56::Destination destination){
    auto& d=*impl;
    d.begin();
    ensure(!d.program && !d.in_flight,"driver already configured");
    if(!d.library)d.library=std::make_unique<b49::Library>(pair52::load(d.dir));
    d.program=std::make_unique<pair56::Program>(n,*d.library,d.target,destination);
    for(auto& c:d.program->commands)
        if(auto s=std::get_if<Step>(&c.payload);s && s->kind==Step::kernel)d.prepare(s->index);

    d.failed=false;
    strict20::policy();
    d.configure23(n);
    d.failed=true;
    d.start117(n,destination);
    d.failed=false;
    return *d.program;
}
unsigned Driver::compression()const{return impl->compression;}
void Driver::enqueue(const pair53::Inputs& a,unsigned layer,Feed287 feed){
    auto& d=*impl;
    d.begin();
    ensure(bool(d.program),"missing pair program");
    d.program->relocate(a);
    for(const auto range:{a.weights,a.workspace,a.s,a.z,a.result})d.range(range);
    d.in_flight=true;
    if(d.pair23){
        d.enqueue23(layer,a,feed);
        d.failed=false;
        return;
    }
    for(auto& cmd:d.program->commands)
        std::visit([&](auto& value){d.submit(value);},cmd.payload);
    d.failed=false;
}
void Driver::synchronize(){
    auto& d=*impl;
    d.begin();
    ensure(bool(d.program),"missing pair program");
    cu(cuStreamSynchronize(nullptr));
    d.finish23();
    d.in_flight=d.failed=false;
}
}
