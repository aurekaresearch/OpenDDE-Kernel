"""Split TM out before CUDA grid.y overflows.

The logical M argument and the program's one-command-per-residual mapping
stay intact. The physical launch grid stored in each command is for its
first band. Subsequent disjoint bands use the same image, rebasing each
row operand, not the two weight pointers. This is shared by the trunk,
alignment stack and confidence, which have different launch adapters.
"""

_ROWS = r"""
// The dense expanded pair has 256 lanes. Its last element, not its
// one-past count, has a u32 bound. TM/column-LN use widened channel
// offsets; their full 512-channel storage must NOT be sized using u32.
inline constexpr bool expanded_width(std::uint64_t w) {
    return w && w<=(std::uint64_t(UINT32_MAX)+1)/256/w;
}
inline std::uint64_t expanded_channel_bytes(std::uint64_t pitch) {
    if(!expanded_width(pitch) || pitch%16)
        throw std::invalid_argument("refiner channel pitch");
    return pitch*pitch*2;
}

// The TM out images use 64 flattened rows per CTA. When a full Y grid
// cannot fit, launch in aligned bands; all seven typed arguments retain
// their pointer/scalar specialization. The two scratch slots stay zero.
inline unsigned output_grid(std::uint64_t rows) {
    if(!rows || rows>(std::uint64_t(UINT32_MAX)+1)/512)
        throw std::invalid_argument("TM output extent");
    return rows>65535ull*64 ? 32768u : unsigned((rows+63)/64);
}
template<class Emit>
inline void split_output(unsigned image, unsigned grid, unsigned slots,
                         void** params, Emit&& emit) {
    // Preserve the exact specialization (residual on/off and rows%16).
    const bool aligned=image==36 || image==39;
    if((!aligned && image!=17 && image!=52) || slots!=9 || !params)
        throw std::invalid_argument("TM output signature");
    std::uint64_t src[9]{}, dst[9]{};
    void* argv[9]{};
    for(unsigned i=0;i<9;++i){
        if(!params[i])throw std::invalid_argument("TM output slot");
        std::memcpy(src+i,params[i],i==6?4:8);
        argv[i]=dst+i;
    }
    const auto rows=src[6];
    const auto rem=rows%16;
    if(grid!=output_grid(rows) || rows<=65535ull*64 || aligned!=(rem==0) ||
       (rem && rem!=1 && rem!=4 && rem!=9) || src[7] || src[8])
        throw std::invalid_argument("TM output band grid");
    for(unsigned i=0;i<6;++i){
        const auto extent=(i==3 || i==4)?512ull*1024:rows*1024;
        if(!src[i] || src[i]%16 || src[i]>UINT64_MAX-extent)
            throw std::invalid_argument("TM output address");
    }
    // Unaligned N² has residue 1, 4 or 9. Removing 8 mod 16 rows
    // cannot produce an aligned tail. Masked rows belong to no writer.
    const auto step=grid*64u-(aligned?0u:8u);
    for(std::uint64_t first=0;first<rows;first+=step){
        const auto left=rows-first;
        const auto count=left>step ? step : left;
        for(unsigned i=0;i<6;++i)dst[i]=src[i]+((i==3 || i==4)?0:first*1024);
        dst[6]=count;
        emit(unsigned((count+63)/64),argv);
    }
}
"""


def apply(files):
    def edit(path, *changes):
        key = "core/" + path
        code = files[key].decode()
        for old, new in changes:
            if code.count(old) != 1:
                raise ValueError((key, old, code.count(old)))
            code = code.replace(old, new)
        files[key] = code.encode()

    edit("operators/shared/plane_tiles.hpp",
         ("#include <cstdint>", "#include <cstdint>\n#include <cstring>"),
         ("namespace tile_geometry {", "namespace tile_geometry {\n" + _ROWS))
    edit("adapter/shared/b63.h",
         ("(uint64_t(INT32_MAX)/512)*4*39", "((uint64_t(INT32_MAX)+1)/512)*4*39"))
    edit("adapter/shared/geometry.hpp",
         ("!width || width>UINT32_MAX/256/width", "!tile_geometry::expanded_width(width)"),
         ("uint64_t(shape.pitch)*shape.pitch*256<=UINT32_MAX", "tile_geometry::expanded_width(shape.pitch)"),
         ("n>INT32_MAX/512/n", "n>(uint64_t(INT32_MAX)+1)/512/n"),
         ("The dense row count above stays signed.", "The last dense element index above stays signed."))
    edit("adapter/shared/input.cpp",
         ("n<=uint64_t(INT32_MAX)/512/n", "n<=(uint64_t(INT32_MAX)+1)/512/n"))
    for path in ("operators/large/ta_driver.cpp", "operators/large-medium/range_driver.inc",
                 "operators/large-medium/f116.hpp", "operators/large-medium/a104_rows.hpp",
                 "model/large-medium/a90_embed.hpp", "operators/shared/b66_single.hpp",
                 "operators/large-medium/a72_row.hpp"):
        bound = ("2147483647" if "b66_single" in path else
                 "INT32_MAX" if "a72_row" in path else "2147483647u")
        limit = "1ll" if "b66_single" in path or "a90_embed" in path else "1ull"
        edit(path, ("n<="+bound+"/512/n", f"n<=({limit}<<31)/512/n"))
    edit("engine/large-medium/b48.cpp",
         ('#include "b48.hpp"', '#include "b48.hpp"\n#include "plane_tiles.hpp"'),
         ("n<=2147483647u/512/n", "n<=(1ull<<31)/512/n"),
         ("m<=2147483647u/512", "m<=(1ull<<31)/512"),
         ("(compact || !(g==old&&px==n))", "(compact || ceildiv(n,128)%16==0 || !(g==old&&px==n))"),
         ("{4,ceildiv(m,64),1},{post", "{4,tile_geometry::output_grid(m),1},{post"))
    edit("engine/large/b114_plan.hpp",
         ("{4,blocks,1},{v[0],v[1],v[2],v[3],v[4],v[5],m,0,0}",
          "{4,tile_geometry::output_grid(m),1},{v[0],v[1],v[2],v[3],v[4],v[5],m,0,0}"))
    edit("operators/large/ta_driver.cpp",
         ('#include "ta_driver.hpp"', '#include "ta_driver.hpp"\n#include "plane_tiles.hpp"'),
         ("                cu(cuLaunchKernel(functions.at(op.index),m,n,k,obj.threads,1,1,obj.shared,",
          '''                if((op.index==39 || op.index==52) && a.at(6).bits>65535ull*64){
                    ensure(m==4 && k==1 && obj.name=="_k_out9","TM band route");
                    tile_geometry::split_output(op.index,n,a.size(),fields.data(),[&](unsigned y,void** slots){
                        cu(cuLaunchKernel(functions.at(op.index),m,y,k,obj.threads,1,1,obj.shared,
                                          nullptr,slots,nullptr));
                    });
                    break;
                }
                cu(cuLaunchKernel(functions.at(op.index),m,n,k,obj.threads,1,1,obj.shared,'''))
    edit("engine/large/device.inc",
         ("        cuda_ok(cuLaunchKernel(modules[v.index].fn,v.grid[0],v.grid[1],v.grid[2],v.threads,1,1,",
          '''        if((v.index==17 || v.index==36 || v.index==39 || v.index==52) && values[6]>65535ull*64){
            need(v.grid[0]==4 && v.grid[2]==1,"aux TM band route");
            tile_geometry::split_output(v.index,v.grid[1],v.args.size(),params.data(),[&](unsigned y,void** slots){
                cuda_ok(cuLaunchKernel(modules[v.index].fn,4,y,1,v.threads,1,1,
                                      v.smem,nullptr,slots,nullptr),"auxiliary TM band");
            });
            return;
        }
        cuda_ok(cuLaunchKernel(modules[v.index].fn,v.grid[0],v.grid[1],v.grid[2],v.threads,1,1,'''))
