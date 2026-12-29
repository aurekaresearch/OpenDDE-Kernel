#pragma once
#include "b83_ta.hpp"
#include <memory>

namespace b83b {
using b83::IO;
using b83::U;
// Suffix for b47::Directory::get(layer, suffix). Promote original BF16 to
// FP32 exactly before upload, no panel/interleaved backing and no transposes.
inline std::string suffix(unsigned direction,unsigned role) {
    constexpr const char* names[]={"layer_norm.weight","layer_norm.bias","linear.weight",
        "mha.linear_q.weight","mha.linear_k.weight","mha.linear_v.weight",
        "mha.linear_o.weight","mha.linear_g.weight"};
    b83::require(direction<2&&role<8,"unknown TA weight");
    return std::string(direction?"tri_att_end.":"tri_att_start.")+names[role];
}
enum class Mode { Eager, Graph };
struct Config {
    std::string image_dir;       // trusted ta_{7,11,12,13}.cubin subject to embedded SHA
    unsigned n=0;
    Mode mode=Mode::Eager;
    b83::Contract route{};       // upstream, all false by default
    bool caller_sealed=false;    // stock layout/weights, owner, lifetime & default stream
    bool reduced_precision_reduction=true; // match torch.backends.cuda.matmul setting
};
struct Stats {
    U arena=0,blas_workspace=0,refresh_copies=0,clones=0;
    U eager_pairs=0,warm_pairs=0,captures=0,replays=0,completed_submissions=0;
    // Actual host enqueue counts. Capture records calls; replay does NOT inflate them.
    U host_mm=0,host_leaf=0;
    std::array<U,4> host_kernels{}; // image 7,11,12,13
    bool poisoned=false,closed=false;
};
// A successful run queues into the current device's legacy default stream and is
// asynchronous. Caller retains all storage until ordered completion. On any
// submission error retain inputs until close() succeeds. Never retry in eager.
class Driver final {
    struct Impl;
    std::unique_ptr<Impl> x;
public:
    explicit Driver(const Config&);
    Driver(const Driver&)=delete;
    Driver& operator=(const Driver&)=delete;
    ~Driver();
    void run(const IO&);
    void synchronize();
    Stats stats()const;
    void close();
};
} // b83b
