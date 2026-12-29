#pragma once
// Optional synchronous-submission callback for an already admitted A84 session.
// Construct, use, and close inside that SAME lifetime. No context switching,
// stream creation, graph capture, cross-thread/device use, or CPU fallback.
#include <a84_device.hpp>
#include "b93_image.hpp"

namespace b93 {
class Device {
    struct Module {
        CUmodule handle=nullptr;
        CUfunction fn=nullptr;
        void load(const std::string& dir,const Image& img) {
            using a84::cuda_ok;
            using b66::need;
            using Query=CUresult (*)(CUfunction,size_t,size_t*,size_t*);
            auto query=reinterpret_cast<Query>(dlsym(RTLD_DEFAULT,"cuFuncGetParamInfo"));
            need(query,"B93 cuFuncGetParamInfo");
            std::string bytes(img.bytes,0);
            std::ifstream file(dir+"/ta_"+std::to_string(img.id)+".cubin",std::ios::binary);
            need(file.read(bytes.data(),bytes.size()).good() && file.peek()==EOF && !file.bad()
                 && b47::digest_bytes(bytes)==img.sha,"B93 CUBIN mismatch");
            cuda_ok(cuModuleLoadData(&handle,bytes.data()),"B93 load");
            cuda_ok(cuModuleGetFunction(&fn,handle,img.name),"B93 symbol");
            size_t cursor=0,off=0,width=0;
            for(unsigned i=0;i<img.types.size();++i){
                unsigned bytes_per_arg=img.types[i]=='p'?8:4;
                cursor=(cursor+bytes_per_arg-1)/bytes_per_arg*bytes_per_arg;
                cuda_ok(query(fn,i,&off,&width),"B93 argument");
                need(off==cursor && width==bytes_per_arg,"B93 slots");
                cursor+=width;
            }
            need(query(fn,img.types.size(),&off,&width)==CUDA_ERROR_INVALID_VALUE,"B93 tail");
            if(img.smem>49152)
                cuda_ok(cuFuncSetAttribute(fn,CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES,img.smem),
                        "B93 shared");
        }
        void close(){
            if(handle){
                auto h=handle;
                handle=nullptr;fn=nullptr;
                a84::cuda_ok(cuModuleUnload(h),"B93 unload");
            }
        }
        ~Module(){if(handle)cuModuleUnload(handle);}
    };
    static_assert(sizeof(void*)==8 && std::endian::native==std::endian::little);
    std::array<Module,121> modules{};
    std::array<unsigned,121> counts{};
    CUcontext ctx=nullptr;
    const pid_t pid=getpid();
    const std::thread::id tid=std::this_thread::get_id();
    bool failed=false,closed=false;
    void current()const{
        b66::need(!closed && getpid()==pid && std::this_thread::get_id()==tid,"B93 owner");
        CUcontext actual=nullptr;
        a84::cuda_ok(cuCtxGetCurrent(&actual),"B93 context");
        b66::need(ctx && actual==ctx,"B93 context changed");
        a84::stream_policy();
    }
public:
    Device(const Device&)=delete;
    Device& operator=(const Device&)=delete;
    explicit Device(const std::string& dir){
        a84::cuda_ok(cuCtxGetCurrent(&ctx),"B93 context");
        current();
        for(auto& d:bank)modules.at(d.id).load(dir,d);
    }
    void operator()(const a84::Invocation& op){
        b66::need(!failed,"previous B93 launch failed");
        failed=true;
        current();
        a84::device_policy();
        verify(op);
        std::array<a84::U,30> raw{};
        std::array<void*,30> p{};
        for(unsigned i=0;i<op.args.size();++i){raw.at(i)=op.args[i];p.at(i)=&raw[i];}
        a84::cuda_ok(cuLaunchKernel(modules.at(op.index).fn,op.grid[0],op.grid[1],op.grid[2],
                     op.threads,1,1,op.smem,nullptr,p.data(),nullptr),"B93 issue");
        ++counts.at(op.index);
        failed=false;
    }
    auto submitted()const{return counts;}
    void close(){
        current();
        closed=true;
        a84::cuda_ok(cuStreamSynchronize(nullptr),"B93 completion");
        for(auto& m:modules)m.close();
    }
};
}
