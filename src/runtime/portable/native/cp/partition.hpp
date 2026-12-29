#pragma once
#include <algorithm>
#include <cstddef>
#include <stdexcept>

namespace ode_cp {
struct Rows {
    std::size_t start, count;
    std::size_t end() const noexcept { return start + count; }
};

// The first remainder ranks own one extra row. Empty ranks still
// participate in collectives, including the five-draw diffusion stage.
inline Rows partition(std::size_t rows, unsigned size, unsigned rank) {
    if (!size || rank >= size) throw std::invalid_argument("invalid context partition");
    const auto q = rows / size;
    const auto r = rows % size;
    return {q * rank + std::min<std::size_t>(rank, r), q + (rank < r)};
}
}
