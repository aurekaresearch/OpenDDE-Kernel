#pragma once
// Optional synchronous-submission callback for an already admitted A84 session.
// Construct, use, and close inside that SAME lifetime. No context switching,
// external capture, cross-thread/device use, or CPU fallback. Only Session
// has access to the private warm/capture stream.
#include <a84_device.hpp>
#include "b94_images.hpp"
#include "b94_token.hpp"

namespace b94 {
class Device {
    friend class Session;
    struct Module {
        CUmodule handle=nullptr;
        CUfunction fn=nullptr;
        void load(const std::string& dir,const Image& img) {
            using a84::cuda_ok;
            using b66::need;
            using Query=CUresult (*)(CUfunction,size_t,size_t*,size_t*);
            auto query=reinterpret_cast<Query>(dlsym(RTLD_DEFAULT,"cuFuncGetParamInfo"));
            need(query,"B94 cuFuncGetParamInfo");
            std::string bytes(img.bytes,0);
            std::ifstream file(dir+"/ta_"+std::to_string(img.id)+".cubin",std::ios::binary);
            need(file.read(bytes.data(),bytes.size()).good() && file.peek()==EOF && !file.bad()
                 && b47::digest_bytes(bytes)==img.sha,"B94 CUBIN mismatch");
            cuda_ok(cuModuleLoadData(&handle,bytes.data()),"B94 load");
            cuda_ok(cuModuleGetFunction(&fn,handle,img.name),"B94 symbol");
            size_t cursor=0,off=0,width=0;
            for(unsigned i=0;i<img.types.size();++i){
                unsigned bytes_per_arg=img.types[i]=='p'?8:4;
                cursor=(cursor+bytes_per_arg-1)/bytes_per_arg*bytes_per_arg;
                cuda_ok(query(fn,i,&off,&width),"B94 argument");
                need(off==cursor && width==bytes_per_arg,"B94 slots");
                cursor+=width;
            }
            need(query(fn,img.types.size(),&off,&width)==CUDA_ERROR_INVALID_VALUE,"B94 tail");
            if(img.smem>49152)
                cuda_ok(cuFuncSetAttribute(fn,CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES,img.smem),
                        "B94 shared");
        }
        void close(){
            if(handle){
                auto h=handle;
                handle=nullptr;fn=nullptr;
                a84::cuda_ok(cuModuleUnload(h),"B94 unload");
            }
        }
        ~Module(){if(handle)cuModuleUnload(handle);}
    };
    static_assert(sizeof(void*)==8 && std::endian::native==std::endian::little);
    std::array<Module,32> modules{};
    std::array<unsigned,32> counts{};
    CUcontext ctx=nullptr;
    const pid_t pid=getpid();
    const std::thread::id tid=std::this_thread::get_id();
    bool failed=false,closed=false,leased=false;
    void current()const{
        b66::need(!closed && getpid()==pid && std::this_thread::get_id()==tid,"B94 owner");
        CUcontext actual=nullptr;
        a84::cuda_ok(cuCtxGetCurrent(&actual),"B94 context");
        b66::need(ctx && actual==ctx,"B94 context changed");
        a84::stream_policy();
    }
public:
    Device(const Device&)=delete;
    Device& operator=(const Device&)=delete;
    explicit Device(const std::string& dir){
        a84::cuda_ok(cuCtxGetCurrent(&ctx),"B94 context");
        current();
        CUdevice dev=-1;
        a84::cuda_ok(cuCtxGetDevice(&dev),"B94 device");
        int major=0,minor=0;
        a84::cuda_ok(cuDeviceGetAttribute(&major,CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR,dev),"B94 major");
        a84::cuda_ok(cuDeviceGetAttribute(&minor,CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR,dev),"B94 minor");
        need(dev==0 && major==8 && minor==0,"B94 requires admitted SM80 ordinal 0");
        for(auto& d:bank)modules.at(d.id).load(dir,d);
    }
private:
    void submit(const a84::Invocation& op,CUstream stream){
        b66::need(!failed,"previous B94 launch failed");
        failed=true;
        verify(op);
        std::array<a84::U,30> raw{};
        std::array<void*,30> p{};
        for(unsigned i=0;i<op.args.size();++i){raw.at(i)=op.args[i];p.at(i)=&raw[i];}
        a84::cuda_ok(cuLaunchKernel(modules.at(op.index).fn,op.grid[0],op.grid[1],op.grid[2],
                     op.threads,1,1,op.smem,stream,p.data(),nullptr),"B94 issue");
        ++counts.at(op.index);
        failed=false;
    }
public:
    void operator()(const a84::Invocation& op){
        current();
        a84::device_policy();
        submit(op,nullptr);
    }
    auto submitted()const{return counts;}
    void close(){
        current();
        need(!leased,"B94 close session first");
        closed=true;
        a84::cuda_ok(cuStreamSynchronize(nullptr),"B94 completion");
        for(auto& m:modules)m.close();
    }
};
}
