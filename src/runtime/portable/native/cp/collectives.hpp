#pragma once
#include <dlfcn.h>
#include <cstddef>
#include <stdexcept>
#include <string>

// libnccl.so.2 C ABI. Only a multi-device request resolves these symbols.
// Keep the NCCL lifetime wider than every communicator that uses the API.
namespace ode_cp {
class Collectives {
    void *lib_ = nullptr;
    template<typename T> void load(T& dst, const char *name) {
        dst = reinterpret_cast<T>(dlsym(lib_,name));
        if (!dst) throw std::runtime_error(std::string("missing NCCL symbol ") + name);
    }
public:
    struct Token { char internal[128]; };
    struct Comm;
    using Handle = Comm*;
    static constexpr int byte_type = 1; // ncclUint8
    int (*init)(Handle*,int,Token,int) = nullptr;
    int (*destroy)(Handle) = nullptr;
    int (*abort_comm)(Handle) = nullptr;
    int (*begin)() = nullptr;
    int (*end)() = nullptr;
    const char* (*explain)(int) = nullptr;
    int (*all_gather)(const void*,void*,std::size_t,int,Handle,cudaStream_t) = nullptr;
    int (*broadcast)(const void*,void*,std::size_t,int,int,Handle,cudaStream_t) = nullptr;

    Collectives() = default;
    Collectives(const Collectives&) = delete;
    Collectives& operator=(const Collectives&) = delete;
    ~Collectives(){ if(lib_) dlclose(lib_); }
    void open(){
        if (lib_) throw std::logic_error("NCCL already loaded");
        lib_=dlopen("libnccl.so.2",RTLD_NOW|RTLD_LOCAL);
        if (!lib_) throw std::runtime_error(dlerror());
        load(init,"ncclCommInitRank");
        load(destroy,"ncclCommDestroy");
        load(abort_comm,"ncclCommAbort");
        load(begin,"ncclGroupStart");
        load(end,"ncclGroupEnd");
        load(explain,"ncclGetErrorString");
        load(all_gather,"ncclAllGather");
        load(broadcast,"ncclBroadcast");
    }
};
}
