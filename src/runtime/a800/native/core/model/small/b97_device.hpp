#pragma once
// Optional synchronous-submission callback for an already admitted A84 session.
// Construct, use, and close inside that SAME lifetime. No context switching,
// external capture, cross-thread/device use, or CPU fallback.
#include <a84_device.hpp>
#include "b97_heads.hpp"

namespace b97 {
class Device {
    using Image=ta50::Image;
    struct Module {
        CUmodule handle=nullptr;
        CUfunction fn=nullptr;
        void load(const std::string& dir,const Image& img) {
            using a84::cuda_ok;
            using b66::need;
            using Query=CUresult (*)(CUfunction,size_t,size_t*,size_t*);
            auto query=reinterpret_cast<Query>(dlsym(RTLD_DEFAULT,"cuFuncGetParamInfo"));
            need(query,"B97 cuFuncGetParamInfo");
            std::string bytes(img.length,0);
            std::ifstream file(dir+"/ta_"+std::to_string(img.index)+".cubin",std::ios::binary);
            need(file.read(bytes.data(),bytes.size()).good() && file.peek()==EOF && !file.bad()
                 && b47::digest_bytes(bytes)==img.sha,"B97 CUBIN mismatch");
            cuda_ok(cuModuleLoadData(&handle,bytes.data()),"B97 load");
            cuda_ok(cuModuleGetFunction(&fn,handle,img.name.c_str()),"B97 symbol");
            size_t cursor=0,off=0,width=0;
            for(unsigned i=0;i<img.slots.size();++i){
                unsigned bytes_per_arg=img.slots[i].bytes;
                cursor=(cursor+bytes_per_arg-1)/bytes_per_arg*bytes_per_arg;
                cuda_ok(query(fn,i,&off,&width),"B97 argument");
                need(off==cursor && off==img.slots[i].offset && width==bytes_per_arg,"B97 slots");
                cursor+=width;
            }
            need(query(fn,img.slots.size(),&off,&width)==CUDA_ERROR_INVALID_VALUE,"B97 tail");
            if(img.shared>49152)
                cuda_ok(cuFuncSetAttribute(fn,CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES,img.shared),
                        "B97 shared");
        }
        void close(){
            if(handle){
                auto h=handle;
                handle=nullptr;fn=nullptr;
                a84::cuda_ok(cuModuleUnload(h),"B97 unload");
            }
        }
        ~Module(){if(handle)cuModuleUnload(handle);}
    };
    static_assert(sizeof(void*)==8 && std::endian::native==std::endian::little);
    std::array<Module,14> modules{};
    std::array<unsigned,14> counts{};
    CUcontext ctx=nullptr;
    const pid_t pid=getpid();
    const std::thread::id tid=std::this_thread::get_id();
    bool failed=false,closed=false;
    unsigned ordinal=0,local_blocks=0;
    void current()const{
        b66::need(!closed && getpid()==pid && std::this_thread::get_id()==tid,"B97 owner");
        CUcontext actual=nullptr;
        a84::cuda_ok(cuCtxGetCurrent(&actual),"B97 context");
        b66::need(ctx && actual==ctx,"B97 context changed");
        a84::stream_policy();
    }
public:
    Device(const Device&)=delete;
    Device& operator=(const Device&)=delete;
    explicit Device(const std::string& dir){
        a84::cuda_ok(cuCtxGetCurrent(&ctx),"B97 context");
        current();
        CUdevice dev=-1;
        a84::cuda_ok(cuCtxGetDevice(&dev),"B97 device");
        int major=0,minor=0;
        a84::cuda_ok(cuDeviceGetAttribute(&major,CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR,dev),"B97 major");
        a84::cuda_ok(cuDeviceGetAttribute(&minor,CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR,dev),"B97 minor");
        need(dev==0 && major==8 && minor==0,"B97 requires admitted SM80 ordinal 0");
        if(a88::launch::local_pair(ode_request::active().n))return;
        for(unsigned id:{2u,7u,8u,9u,13u})modules.at(id).load(dir,b97::member(id));
    }
private:
    void submit(const a84::Invocation& op,CUstream stream){
        b66::need(!failed,"previous B97 launch failed");
        failed=true;
        validate(op,ordinal%160);
        std::array<a84::U,30> raw{};
        std::array<void*,30> p{};
        for(unsigned i=0;i<op.args.size();++i){raw.at(i)=op.args[i];p.at(i)=&raw[i];}
        a84::cuda_ok(cuLaunchKernel(modules.at(op.index).fn,op.grid[0],op.grid[1],op.grid[2],
                     op.threads,1,1,op.smem,stream,p.data(),nullptr),"B97 issue");
        ++counts.at(op.index);++ordinal;
        failed=false;
    }
public:
    void operator()(const a84::Invocation& op){
        current();
        a84::device_policy();
        submit(op,nullptr);
    }
    void local_done(unsigned position){
        current();
        b66::need(!failed && !ordinal && a88::launch::local_pair(ode_request::active().n)
                  && local_blocks<40 && local_blocks%20==position,"B97 local order");
        ++local_blocks;
    }
    auto submitted()const{return counts;}
    void complete(unsigned seeds)const{
        current();
        need(!failed && (seeds==1||seeds==2) && (a88::launch::local_pair(ode_request::active().n)
            ? (!ordinal && local_blocks==seeds*20) : (!local_blocks && ordinal==seeds*160)),"B97 count");
    }
    void close(){
        current();

        closed=true;
        a84::cuda_ok(cuStreamSynchronize(nullptr),"B97 completion");
        for(auto& m:modules)m.close();
    }
};
}
