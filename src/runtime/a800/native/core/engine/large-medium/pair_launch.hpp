#pragma once
#include "b50b.hpp"
#include "ta_launch.hpp"

// Combined pair path only. Stop after the fresh BF16 z.out. The caller
// must still execute the two single branches before any layer handoff.
namespace pair52 {
constexpr unsigned add_id=62;
const ta50::Image& image(unsigned);
std::string read_image(const std::string& dir,unsigned);
b49::Library load(const std::string& dir);
struct Command {
    unsigned op;
    std::variant<ta50::Step,b50b::Gemm,b50b::Zero2D> payload;
};
using Commands=std::vector<Command>;
Commands resolve(const b48::Plan&,const b48::Route&,const std::vector<b48::Region>&,
                 const b49::Library&,b49::Target);
}
