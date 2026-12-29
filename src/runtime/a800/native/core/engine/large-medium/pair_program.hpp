#pragma once
#include "pair_session.hpp"
#include "pair_launch.hpp"
#include <array>

namespace ta50 { class Driver; }

namespace pair56 {
using b48::U;
using pair53::Inputs;
using pair53::Range;
// Private mode requires a never-published, exclusively held fresh result.
// It must remain inaccessible until the pt.add writer completes.
enum class Destination { separate, private_scratch };
// Geometry and kernel arguments are immutable except for listed address
// fields. Use one object per owner and stream. No pointer survives a rebind.
class Program {
    friend class ta50::Driver;
    struct Patch {U* field; unsigned base; U offset;};
    std::array<U,5> extents{};
    const Destination destination;
    std::vector<Patch> patches;
    pair52::Commands commands;
    std::array<std::size_t,2> ta_norm{},ta_pack{};
    std::size_t tm_entry{},transition_end{};
    bool carry_plan{};
    std::vector<b48::Region> slots;
    void relocate(const Inputs&);
public:
    explicit Program(unsigned n,const b49::Library&,b49::Target,Destination=Destination::separate);
    Program(const Program&)=delete;
    Program& operator=(const Program&)=delete;
    Program(Program&&)=delete;
    Program& operator=(Program&&)=delete;
    U layer_bytes()const{return extents[0];}
    U workspace_bytes()const{return extents[1];}
    U patch_count()const{return patches.size();}
    U command_count()const{return commands.size();}
    const auto& weight_slots()const &{return slots;}
    // By-value snapshot for independent host comparison. Never used in dispatch.
    pair52::Commands snapshot(const Inputs& buffers){relocate(buffers);return commands;}
};
}
