#pragma once
#include <cstddef>
#include <memory>
#include <string>
#include <string_view>
#include <vector>

// Read-only little-endian BF16. Keep the handle alive until ALL readers
// (including asynchronous transfers) finish. No memory here is CUDA-pinned.
namespace b47 {
std::string digest_bytes(std::string_view bytes);
enum class Layout { ordinary37, panel41 };
struct Weight {
    std::string role;
    std::vector<unsigned> shape; // compact C order
    std::size_t offset;          // byte offset in original file or this slab
    std::size_t size;            // bytes
    std::shared_ptr<const char> data;
};
struct Layer {
    Layout layout;
    unsigned index;
    std::vector<Weight> packed; // TM out/in, TA start/end, PT
    std::vector<Weight> retained; // all 39 remaining roles
};
class Directory {
    struct Archive;
    std::shared_ptr<const Archive> owner;
public:
    void authenticate()const;
    explicit Directory(const char* immutable_release);
    static constexpr unsigned layers=48;
    static constexpr std::size_t slab_bytes=12u<<20;
    // Full release names; Weight::role is the exact fully qualified key here.
    std::vector<std::string> names() const;
    Weight named(std::string_view name) const;
    std::vector<Weight> original(unsigned i) const;
    Weight get(unsigned i, std::string_view suffix) const;
    // Fresh 64-byte aligned slab per call. Holding one layer costs 12 MiB
    // plus the mapping and metadata. Retain all 48 if required by replays.
    Layer prepare(unsigned i, Layout layout) const;
};
}
