"""Long chains: decompose only the kernels whose address domain is too small.

No new image, collective or token. Host byte lengths are 64 bit. GPU kernel
element indices, pitched grids and expanded geometry have separate bounds.
"""

def _edit(files, path, *changes):
    key = 'core/' + path
    code = files[key].decode()
    for old, new, *n in changes:
        if code.count(old) != (n[0] if n else 1):
            raise ValueError((path, old, code.count(old)))
        code = code.replace(old, new)
    files[key] = code.encode()


_BANDS = r"""

// One logical full-grid unmasked TM projection. Kernel 15/56 decodes
// i=pid_y/kt and never uses gridDim.y for the physical plane. A partial
// last key tile is masked by N, exactly as for an unsplit launch.
inline unsigned residue_grid(unsigned n) {
    if(!n || n>65535)throw std::invalid_argument("TM row count");
    const unsigned kt=(n+127)/128, cap=65535/kt;
    return (n<cap?n:cap)*kt;
}

template<class Emit>
inline void split_residue(unsigned id,unsigned grid,unsigned slots,void** params,Emit emit){
    using U=std::uint64_t;
    if(slots!=9 || !params)throw std::invalid_argument("TM row slots");
    U src[9]{}, dst[9]{};
    void* argv[9]{};
    for(unsigned i=0;i<9;++i){
        if(!params[i])throw std::invalid_argument("TM row argument");
        std::memcpy(src+i,params[i],i>=4 && i<=6?4:8);
        argv[i]=dst+i; dst[i]=src[i];
    }
    const U n=src[4], p=(n+15)/16*16, kt=(n+127)/128;
    if(!n || p>(U(UINT32_MAX)+1)/512/p || n*kt<=65535 || grid!=residue_grid(n)
       || kt%16==0 || src[5]!=p/8 || src[6]!=kt || src[7] || src[8]
       || id!=(n%16?15u:56u))throw std::invalid_argument("TM row signature");
    const U extent[]={n*n*1024,2048*1024,n*n*1024,p*p*2048};
    for(unsigned i=0;i<4;++i)
        if(!src[i] || src[i]%16 || src[i]>UINT64_MAX-extent[i])
            throw std::invalid_argument("TM row span");
    // Keep weights, HAS_MASK=false placeholder, P/8, NKT and scratch
    // unchanged. Offset the destination inside *each* full channel plane.
    const U cap=65535/kt;
    for(U first=0;first<n;first+=cap){
        const U count=n-first<cap?n-first:cap;
        dst[0]=src[0]+U(first)*n*1024;
        dst[3]=src[3]+U(first)*p*2;
        emit(unsigned(count*kt),argv);
    }
}
// proj's transposed residual maps (i,j) to (j,i). Rebasing its base
// pointer alone cannot shrink that stride. Use the non-transposed twin
// and explicitly pack/scatter the same outer rows in the reverse case.
template<class Emit>
inline void project_bands(unsigned n,unsigned image,Emit emit){
    using U=std::uint64_t;
    const U rows=U(n)*n;
    const unsigned start=n%16==0?49:rows%16==0?47:45;
    if(rows<=(1ull<<31)/512 || rows>(1ull<<32)/512 ||
       (image!=start && image!=start+1))
        throw std::invalid_argument("wide TA projection geometry");
    for(unsigned i=0;i<n;){
        unsigned count=n-i;
        if(count>19){
            if(rows%16==0)count=16;
            else {
                // For odd n, or n=2 mod 4, leave an unaligned tail.
                count=(n-i-17)*n%16 ? 17 : 18;
            }
        }
        const unsigned m=count*n;
        if(!count || (m%16==0)!=(rows%16==0) || m>65536)
            throw std::invalid_argument("wide TA projection specialization");
        emit(i,count,start);
        i+=count;
    }
}
"""

# The operator driver and the ATen worker are distinct translation units.
# Keep allocation and copies on the worker's current, checked default stream.
_DECL = r"""
extern "C" void ode_wide_project(CUfunction,unsigned,unsigned,unsigned,unsigned,
                                  std::uint64_t,std::uint64_t,std::uint64_t,std::uint64_t);
"""

_PROJECT = r"""
extern "C" void ode_wide_project(CUfunction fn,unsigned threads,unsigned shared,
        unsigned image,unsigned n,std::uint64_t h,std::uint64_t weight,
        std::uint64_t z,std::uint64_t output){
    using I=std::int64_t;
    using U=std::uint64_t;
    const bool transpose=image%2==0;
    const auto options=at::TensorOptions().device(at::kCUDA,0).dtype(at::kBFloat16);
    auto view=[&](U ptr){
        return at::from_blob(reinterpret_cast<void*>(ptr),{I(n),I(n),I(512)},options).transpose(0,1);
    };
    at::Tensor src,dst,packed,result;
    if(transpose){
        src=view(z);dst=view(output);
        packed=at::empty({19,I(n),512},options);
        result=at::empty_like(packed);
    }
    tile_geometry::project_bands(n,image,[&](unsigned first,unsigned count,unsigned){
        const U offset=U(first)*n*1024;
        U q=h+offset,x=z+offset,y=output+offset,scratch=0;
        unsigned rows=count*n;
        if(transpose){
            packed.narrow(0,0,count).copy_(src.narrow(0,first,count));
            x=reinterpret_cast<U>(packed.data_ptr());
            y=reinterpret_cast<U>(result.data_ptr());
        }
        void* args[]={&q,&weight,&x,&y,&n,&rows,&scratch,&scratch};
        a84::cuda_ok(cuLaunchKernel(fn,64,(rows+2047)/2048,1,threads,1,1,shared,
                                    nullptr,args,nullptr),"wide TA residual");
        if(transpose)dst.narrow(0,first,count).copy_(result.narrow(0,0,count));
    });
}
"""

_ROUTE = r"""                if((op.index==15 || op.index==56) && a.at(4).bits*a.at(6).bits>65535){
                    ensure(m==16 && k==1 && obj.name=="_k_proj14","TM projection bands");
                    tile_geometry::split_residue(op.index,n,a.size(),fields.data(),[&](unsigned y,void** slots){
                        cu(cuLaunchKernel(functions.at(op.index),m,y,k,obj.threads,1,1,obj.shared,
                                          nullptr,slots,nullptr));
                    });
                    break;
                }
                if(op.index>=45 && op.index<=50 && a.at(5).bits>(1ull<<31)/512){
                    const unsigned tokens=a.at(4).bits;
                    const auto& forward=pair52::image(op.index-(op.index%2==0));
                    ensure(a.size()==8 && !a[6].bits && !a[7].bits && obj.name=="proj" &&
                           forward.name==obj.name && m==64 && k==1 && n==(a[5].bits+2047)/2048 &&
                           uint64_t(tokens)*tokens==a[5].bits,"TA residual band route");
                    ode_wide_project(functions.at(op.index-(op.index%2==0)),forward.threads,forward.shared,
                                     op.index,tokens,a[0].bits,a[1].bits,a[2].bits,a[3].bits);
                    break;
                }
"""

_FEED = r"""        const unsigned step=uint64_t(rows)*512>(1ull<<31)?524288u:rows;
        for(unsigned first=0;first<rows;first+=step){
            unsigned part=std::min<unsigned>(step,rows-first);
            const V offset=V(first)*1024;
            V x0=x+offset,u0=u+offset,z0=z+offset,r0=next?r+offset:r;
            void* args[]={&x0,&u0,&z0,&a,&b,&g,&d,&r0,&part,&eps,&scratch,&scratch};
            cu(cuLaunchKernel(functions.at(2870+unsigned(next)),(part+7)/8,1,1,64,1,1,64,nullptr,args,nullptr));
        }"""

def frontend(files):
    _edit(files,'adapter/shared/b63.h',
          ('if(name=="template_distogram")return ((uint64_t(INT32_MAX)+1)/512)*4*39*sizeof(float);', '''// Only this private CPU plane has >4 GiB storage. Bounds are checked
    // by valid_storage with exact dtype and extents before borrowing.
    static_assert(sizeof(void*)==8 && sizeof(float)==4);
    if(name=="template_distogram")
        return ((uint64_t(UINT32_MAX)+1)/512)*4*39*sizeof(float);'''))
    _edit(files,'adapter/shared/geometry.hpp',
          ('A single TM plane uses signed 32-bit element offsets. Both planes',
           'TM output bands use signed element offsets. Both source sides'),
          ('n>(uint64_t(INT32_MAX)+1)/512/n', 'n>b63::allocation_limit("template_distogram")/624/n'),
          ("""    // The last dense element index above stays signed. Padding is storage
    // only: the kernel forms a zero-based per-side element index.
    // No one-past extent is passed as an i32.
    return pitch*pitch*512-1<=INT32_MAX;""",
           """    // Every input fits the quantizer's unsigned BF16 index. Physical
    // output shards never exceed 256 channels on the extended path.
    return pitch*pitch*512-1<=UINT32_MAX &&
           // Bias storage is dynamically sized; guard its signed byte offset.
           ((n+63)/64)*((n+63)/64)*4096*32<=INT32_MAX;"""))
    _edit(files,'adapter/shared/input.cpp',
          ('n<=(uint64_t(INT32_MAX)+1)/512/n', 'n<=b63::allocation_limit("template_distogram")/624/n'))
    _edit(files,'adapter/shared/json81.hpp',
          ('<=2048*2048', '<=(1ll<<32)/512',3))
    _edit(files,'operators/shared/plane_tiles.hpp',
          ('namespace tile_geometry {','namespace tile_geometry {\n'+_BANDS))


def trunk(files):
    # Input rows in quant25 are uint4-indexed; tm115 uses unsigned
    # source offsets. mm115 and natural_k widen KVQG before multiplying.
    for path in ('operators/large/ta_driver.cpp','operators/large-medium/f116.hpp',
                 'operators/large-medium/a72_row.hpp'):
        _edit(files,path,('n<=(1ull<<31)/512/n','n<=(1ull<<32)/512/n'))
    _edit(files,'operators/shared/b66_single.hpp',
          ('n<=(1ll<<31)/512/n','n<=(1ll<<32)/512/n'))
    _edit(files,'engine/large-medium/b48.cpp',
          ('n<=(1ull<<31)/512/n','n<=(1ull<<32)/512/n'),
          ('m<=(1ull<<31)/512','m<=(1ull<<32)/512'),
          ('max(last,(n-1)*n+last/n)',
           '(m>(1ull<<31)/512 ? ceildiv(19*n,2048)*2048-1 : max(last,(n-1)*n+last/n))'),
          ('old=n*ceildiv(n,128)', 'old=tile_geometry::residue_grid(n)'),
          ('p.span?ceildiv(n*px,128):n*ceildiv(n,128)',
           'p.span?ceildiv(n*px,128):tile_geometry::residue_grid(n)'),
          ('bool span=(!compact','bool span=m<=(1ull<<31)/512 && (!compact'))
    # The resolver's sentinel addresses are not allocated memory. Leave
    # room for the single-device virtual scratch BEFORE lowering for CP.
    _edit(files,'engine/large-medium/pair_program.cpp',
          ('1ull<<36,1ull<<37,1ull<<38','1ull<<37,1ull<<38,1ull<<39'))
    _edit(files,'operators/large/ta_driver.cpp',
          ('#include "context.hpp"','#include "context.hpp"\n'+_DECL),
          ('                const unsigned span=(m==2048', '''                if(n==16 && k==512 && uint64_t(m)*k>(1ull<<31)){
                    // W16 @ X.T. Rebase the row dimension, not K. Bias
                    // remains [16,N*N], so ldc is the full row stride.
                    for(unsigned first=0;first<m;first+=524288){
                        const unsigned count=std::min<unsigned>(524288,m-first);
                        auto src=static_cast<unsigned char*>(ptr(0))+uint64_t(first)*k*2;
                        auto dst=static_cast<unsigned char*>(ptr(2))+uint64_t(first)*2;
                        blas(api.mm(handle,CUBLAS_OP_T,CUBLAS_OP_N,count,n,k,&one,
                            src,CUDA_R_16BF,k,ptr(1),CUDA_R_16BF,k,&zero,dst,CUDA_R_16BF,m,
                            CUBLAS_COMPUTE_32F,CUBLAS_GEMM_DEFAULT));
                    }
                    break;
                }
                const unsigned span=(m==2048'''),
          ('                if((op.index==39','%s                if((op.index==39'%_ROUTE))
    _edit(files,'engine/large/device.inc',
          ('void dispatch(const Invocation& v){', 'void dispatch(const Invocation& v,bool refiner=false){'),
          ('dispatch(v);++refine_count;', 'dispatch(v,true);++refine_count;'),
          ('        if((v.index==17 || v.index==36', r'''        if(!refiner && (v.index==15 || v.index==56) && values[4]*values[6]>65535){
            need(v.grid[0]==16 && v.grid[2]==1 && values[4]==tokens,"aux TM projection bands");
            tile_geometry::split_residue(v.index,v.grid[1],v.args.size(),params.data(),[&](unsigned y,void** slots){
                cuda_ok(cuLaunchKernel(modules[v.index].fn,16,y,1,v.threads,1,1,
                                      v.smem,nullptr,slots,nullptr),"auxiliary TM projection band");
            });
            return;
        }
''' + '        if((v.index==17 || v.index==36'),
          ('namespace a108 {',_PROJECT+'\nnamespace a108 {'))
    old = '        void* args[]={&x,&u,&z,&a,&b,&g,&d,&r,&rows,&eps,&scratch,&scratch};\n'
    call = '        cu(cuLaunchKernel(functions.at(2870+unsigned(next)),(rows+7)/8,1,1,64,1,1,64,nullptr,args,nullptr));'
    stream = _FEED.replace('void* args[]={&x0', 'V h0=h+V(first)*32;\n            void* args[]={&x0')
    stream = stream.replace('&d,&r0','&d,&w,&h0,&r0').replace('(part+7)/8,1,1,64,1,1,64,',
                                                            '(part+15)/16,1,1,128,1,1,32768,')
    _edit(files,'operators/large-medium/range_driver.inc',
          ('n<=(1ull<<31)/512/n && pitch381*pitch381*512-1<=2147483647ull',
           'n<=(1ull<<32)/512/n && pitch381*pitch381*512-1<=UINT32_MAX'),
          ('U117(a.rows)*512-1<=INT32_MAX','U117(a.rows)*512-1<=UINT32_MAX'),
          ('combine_norm_bias=(uint64_t(n)*n*512*2>',
           'combine_norm_bias=(uint64_t(n)*n*512<=(1ull<<31) && uint64_t(n)*n*512*2>',2),
          (old+call,_FEED),
          (old.replace('&d,&r','&d,&w,&h,&r')+
           call.replace('(rows+7)/8,1,1,64,1,1,64,','(rows+15)/16,1,1,128,1,1,32768,'),stream))


def auxiliary(files):
    # TM input, column LN and the general row LN form int64_t offsets.
    # Use the row projection with its physical stride and the original
    # banded confidence/OPM paths; never issue an oversized span image.
    _edit(files,'operators/large-medium/a104_rows.hpp',
          ('n<=(1ull<<31)/512/n','n<=(1ull<<32)/512/n'))
    _edit(files,'model/large-medium/a90_embed.hpp',
          ('n<=(1ll<<31)/512/n','n<=(1ll<<32)/512/n'))
    # The direct MSA image derives its row count from the slab start.
    # Confidence may borrow rows for its tail, but direct MSA must never
    # size the producer from that borrowed interval.
    _edit(files,'model/large/b106.hpp',
          ('geo.bands([&](I first,I r){','geo.msa_rows([&](I first,I r){'),
          ('                issue(geo.gate(first,ptr(mat),ptr(tiles),ptr(out)));',
           """                auto direct=geo.gate(first,ptr(mat),ptr(tiles),ptr(out));
                need(I(direct.grid[1])==4*r,"MSA direct row extent");
                issue(direct);"""))
    _edit(files,'engine/large/b114_schedule.hpp',
          ('geo.bands([&](unsigned first,unsigned count){',
           'geo.msa_rows([&](unsigned first,unsigned count){'),
          ('geo.slices(n,geo.slab,[&](unsigned first,unsigned){',
           'geo.msa_rows([&](unsigned first,unsigned){'))
    _edit(files,'engine/large/b114_plan.hpp',
          ('    template<class F>void bands(F&& f)const{',
           """    template<class F>void msa_rows(F&& f)const{
        if(guarded())bands(f);
        else slices(n,slab,f);
    }
    template<class F>void bands(F&& f)const{"""),
          ('U(t)*t*4096*32<=(256ull<<20)', 'U(t)*t*4096*32<=INT32_MAX'),
          ('{16,n*kt,1}', '{16,tile_geometry::residue_grid(n),1}'),
          ('U(p)*p*512-1<=INT32_MAX','U(p)*p*512-1<=UINT32_MAX'),
          ('        if(n%slab==1){',"""        if(wide_aligned() && n%slab && n%slab<64){
            // No admissible uniform slab left a complete last G4 pair.
            // Borrow one 64-row page; MSA still uses its regular slabs.
            require(slab>=128,"confidence spill band");
            if(i+2==parts())count-=64;
            if(i+1==parts()){first-=64;count+=64;}
        }else if(n%slab==1){"""),
          ('require(first%slab==0 && (first/slab+1<parts() || wide_aligned()) &&\n                band(first/slab)==',
           'const unsigned index=ceildiv(first,slab);\n        require((index+1<parts() || wide_aligned()) &&\n                band(index)=='))
    _edit(files,'model/large/b111_launch.hpp',
          (' || 100*groups<=96*n*((n+127)/128)', ' || (U(n)*n*512<=(1ull<<31) && 100*groups<=96*n*((n+127)/128))'))


def apply(files):
    frontend(files)
    trunk(files)
    auxiliary(files)
