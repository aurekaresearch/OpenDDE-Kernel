#pragma once
#include "pair_program.hpp"
#include <memory>

// Linux CUDA Driver adapter for the diagnostic TA and pair paths. Caller must hold
// live GPU storage on the single authorized A800, primary context, default
// stream. No capture, concurrent mutation, aliasing or context migration.
namespace ta50 {
#ifdef STREAM_PAIR_BIAS
struct Feed287 {uint64_t gamma,beta,weight,out;};
#else
struct Feed287 {uint64_t gamma,beta; uint64_t* offset;};
#endif
class Driver {
    struct Impl;
    std::unique_ptr<Impl> impl;
public:
    explicit Driver(const std::string& image_dir);
    ~Driver();
    Driver(const Driver&)=delete;
    Driver& operator=(const Driver&)=delete;
    // Synchronous diagnostic. A failed submission may have written the
    // destination. Never retry in the same context or consume partial output.
    void run(const b48::Plan&,const b48::Route&,const std::vector<b48::Region>&);
    // Two TM, two TA and PT, ending at z.out. Does not execute the
    // stock single branches or produce s.out.
    void run_pair(const b48::Plan&,const b48::Route&,const std::vector<b48::Region>&);
    // Optional prepared mode. Bind exactly once per driver. Each enqueue
    // requires the slice for the current layer. The caller owns and retains
    // all ranges through their final consumer on the same default stream.
    const pair56::Program& configure(unsigned n,
        pair56::Destination destination=pair56::Destination::separate);
    unsigned compression()const;
    void enqueue(const pair53::Inputs&,unsigned layer,Feed287 feed);
    void synchronize();
    // Only verifies user-space library resolution. Does not initialize CUDA.
    static void link_check();
};
}
