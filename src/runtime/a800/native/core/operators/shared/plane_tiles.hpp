#pragma once
#include <cstdint>
#include <stdexcept>
namespace tile_geometry {
// Split independent rows at whole-CTA boundaries. This keeps the
// specialization of a row count divisible by the kernel alignment.
struct RowBands {
    unsigned rows, capacity;
    RowBands(unsigned total, unsigned tile, unsigned grid_limit, unsigned alignment):
        rows(total), capacity(0) {
        const std::uint64_t cap=std::uint64_t(tile)*grid_limit;
        if (!total || !alignment || !cap || cap>UINT32_MAX || tile%alignment)
            throw std::invalid_argument("row band limits");
        capacity=unsigned(cap);
    }
    template<class Emit> void visit(Emit&& emit) const {
        for (unsigned first=0;first<rows;) {
            const unsigned count=rows-first<capacity?rows-first:capacity;
            emit(first,count);
            first+=count;
        }
    }
};
struct Square {
    unsigned width, pitch, group, pages, tiles, spans;
    Square(unsigned width_,unsigned group_,unsigned page_):
        width(width_), pitch((width_+15u)/16u*16u), group(group_) {
        if(!width || width>65535 || !group || !page_)
            throw std::invalid_argument("invalid logical tile extent");
        auto ceildiv=[](std::uint64_t x,unsigned y){return unsigned((x+y-1)/y);};
        pages=ceildiv(width,page_);
        tiles=ceildiv(width,group);
        spans=ceildiv(std::uint64_t(width)*pitch,group);
    }
    // Runtime integer attributes of the precompiled projection kernels.
    // If the tile count does not fit the row specialization, choose a
    // flattened masked launch. It covers the storage padding with zeros.
    bool use_span()const{
        // Flatten the padded domain if a per-row projection would exceed grid.y.
        return tiles%16==0 || std::uint64_t(width)*tiles>65535;
    }
    // Only for the row-major projection with one outer row per
    // program group. Keep the logical inner width and channel pitch.
    bool band_projection()const{
        return use_span() && spans>65535;
    }
    RowBands projection_bands()const{
        if (!band_projection() || !tiles || tiles%16==0)
            throw std::invalid_argument("no banded row image");
        return {width,1,65535u/tiles,1};
    }
    bool supports_projection()const{
        if(band_projection())return tiles && tiles%16!=0 && tiles<=65535;

        if(!use_span())return std::uint64_t(width)*tiles<=65535;
        const auto plane=std::uint64_t(pitch)*pitch;
        return pitch>=group && plane%group==0 && spans<=65535 &&
               std::uint64_t(spans)*group<=plane && 2ull*spans*group>=plane;
    }
    // The packed bias member takes a non-16-divisible head stride.
    // Extra elements separate heads only, never extending the key axis.
    unsigned head_stride()const{
        const unsigned count=width*width;
        return count+(count%16==0?8u:0u);
    }
};
} // namespace tile_geometry
