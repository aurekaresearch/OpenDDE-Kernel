"""Keep the CPU-only bond plane and atom-window contracts separate from MSA."""


def apply(files):
    def edit(path, *changes):
        key = "core/" + path
        code = files[key].decode()
        for old, new in changes:
            if code.count(old) != 1:
                raise ValueError((key, old, code.count(old)))
            code = code.replace(old, new)
        files[key] = code.encode()

    edit("adapter/shared/b63.h",
         ('return uint64_t(name=="bond_mask" ? 2048 : 512)<<20;',
          '''// One private calloc, carried as a CPU view until retire::release.
    // B63 uses uint64_t descriptors. Keep even this allocation below 4 GiB.
    if(name=="bond_mask")return UINT32_MAX;
    return uint64_t(512)<<20;'''),
         ("inline bool valid_storage(", '''inline constexpr bool atom_capacity(uint64_t atoms) {
    if(!atoms || atoms>allocation_limit("bond_mask")/sizeof(int64_t)/atoms)return false;
    // The five-sample A95 gate uses 256 slots per atom. The shared
    // atom-pair input is FP32, with 32 x 128 positions and 16 channels.
    const uint64_t windows=(atoms+31)/32;
    return atoms*5*256<=INT32_MAX && windows*20<=INT32_MAX &&
           windows*32*128*16*sizeof(float)<=INT32_MAX;
}
inline bool valid_storage('''),
         ("info.atoms && info.atoms<=16384", "atom_capacity(info.atoms)"))
    edit("adapter/shared/geometry.hpp",
         ('#include "plane_tiles.hpp"', '#include "plane_tiles.hpp"\n#include "b63.h"'),
         ('domain(atoms<=16384,"atom dispatch extent")',
          'domain(b63::atom_capacity(atoms),"atom dispatch extent")'),
         ('atoms>=4*n && atoms<=16384', 'atoms>=4*n && b63::atom_capacity(atoms)'))
    edit("adapter/shared/input.cpp",
         ("a<=16384 && a*a*8<=size_t(2)<<30", "b63::atom_capacity(a)"))
    edit("adapter/large-medium/p21_cif.hpp", ("a<=16384", "b63::atom_capacity(a)"))
    edit("model/large-medium/a90_embed.hpp",
         ('#include "embed.hpp"', '#include "embed.hpp"\n#include "b63.h"'),
         ("a<=16384", "b63::atom_capacity(a)"))
    edit("model/large/b109_expand.hpp", ("a>0 && a<=16384", "b63::atom_capacity(a)"))
    edit("model/large/b111_heads.hpp", ("coords.size(1)<=16384", "b63::atom_capacity(coords.size(1))"))
