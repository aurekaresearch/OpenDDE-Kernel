#pragma once
#include "b48.hpp"
// One block, one stream, one in-flight invocation. Only temporary buffers
// are placed here. External callbacks must not retain pointers after use.
namespace arena {
using b48::U;
struct Layout {
    U bytes=0,peak_live=0;
    std::vector<b48::Region> relative; // offset from aligned arena base
};
Layout plan(const b48::Plan&,const b48::Route&);
// Resolution-only layout. The last n*n*1024 bytes represent a private
// output plane held by the caller and remain disjoint during validation.
// peak_live here counts only the other temporary buffers.
Layout private_result(const b48::Plan&,const b48::Route&);
std::vector<b48::Region> bind(const b48::Plan&,const b48::Route&,const Layout&,
                             U base,U size,const std::vector<b48::Region>& external);
}
