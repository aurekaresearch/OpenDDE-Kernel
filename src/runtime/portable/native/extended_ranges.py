"""Single-device large requests. Preserve the existing launch plan for smaller inputs."""


def apply(files, once):
    def edit(name, *patches):
        key = 'core/' + name
        s = files[key].decode()
        for old, new in patches:
            s = once(s, old, new)
        files[key] = s.encode()

    edit("operators/shared/plane_tiles.hpp",
         ("""// The dense expanded pair has 256 lanes. Its last element, not its
// one-past count, has a u32 bound. TM/column-LN use widened channel
// offsets; their full 512-channel storage must NOT be sized using u32.""",
          """// The 256-channel conditioning plane uses int64 storage and bounded
// projection bands. Bound 16-head bias bytes and attention launch rows.
// Keep 512-channel TM products wide, including the physical pitch."""),
         ("return w && w<=(std::uint64_t(UINT32_MAX)+1)/256/w;",
          """return w && w<=std::uint64_t(INT32_MAX)/32/w &&
           w<=524288/64;"""))
    edit("engine/large/b93_image.hpp",
         ("if(!n || n>4096)", "if(!tile_geometry::expanded_width(n))"),
         ("n2<=1 || n2>4096", "n2<=1 || !tile_geometry::expanded_width(n2)"))
    edit("engine/large/b115_routes.hpp",
         ("constexpr U x=1ull<<34", "constexpr U x=1ull<<37"))
    edit("model/large-medium/expanded_launch.hpp",
         ("    explicit Plan(unsigned n,unsigned world=1)", """    // A row LN consumes one contiguous band in true [outer,M,C] layout.
    // Keep a multiple of 16 outer rows except at the tail and dispatch
    // using the actual divisibility of the local flat count.
    template<class F> void norm_bands(F&& emit) const {
        if (U(rows)*256 <= (U(1)<<32)) { emit(0u,rows); return; }
        const unsigned height=flat_limit/m/16*16;
        require(height>0,"refiner normalization height");
        for(unsigned i=0;i<m;i+=height)
            emit(i*m,std::min(height,m-i)*m);
    }
    explicit Plan(unsigned n,unsigned world=1)"""),
         ("steps.push_back({Role::ta,18,rows});", """norm_bands([&](unsigned,unsigned r){
                steps.push_back({Role::ta,r%16?18u:(m%16?7u:51u),r});
            });"""),
         ("steps.push_back({Role::apb,19,rows});", """norm_bands([&](unsigned,unsigned r){
            steps.push_back({Role::apb,r%16?19u:(m%16?32u:9u),r});
        });"""))
    edit("model/large-medium/expanded_refine.hpp",
         ("issue(p,kind,{ptr(x),ptr(w),ptr(b),ptr(y)});", """if(kind==Role::pt)issue(p,kind,{ptr(x),ptr(w),ptr(b),ptr(y)});
        else p.norm_bands([&](unsigned first,unsigned rows){
            need(p.step(count).size==rows && U(first)+rows<=p.rows,"norm slice");
            const U offset=U(first)*1024;
            issue(p,kind,{ptr(x)+offset,ptr(w),ptr(b),ptr(y)+offset});
        });"""))
    edit("model/shared/b94_token.hpp",
         ("        auto norm=pair.numel()>INT32_MAX/4 ?", """        if(pair.numel()>int64_t(UINT32_MAX)+1){
            // Preserve complete 256-wide reductions. Tile only independent
            // pairs so local RHS and GEMM results fit signed 32-bit offsets.
            detail::NoAmp disable(d);
            const int64_t m=pair.size(0), rows=m*m;
            auto input=pair.view({rows,256});
            auto bias=at::empty({24*16,rows},pair.options());
            for(int64_t start=0;start<rows;start+=262144){
                const int64_t count=std::min<int64_t>(262144,rows-start);
                auto rhs=at::layer_norm(input.narrow(0,start,count).to(at::kFloat),{256})
                    .to(at::kBFloat16).t().contiguous();
                bias.narrow(1,start,count).copy_(at::mm(w_->folded_,rhs));
            }
            bias_=bias.view({24,16,m,m});
            bias_.add_(extra.view({1,1,m,m}));
            return;
        }
        auto norm=pair.numel()>INT32_MAX/4 ?"""))

    # Above the W8A8 address range keep the original BF16 fallback.
    # The row and column kernels use i64; pair-add indexes packed pairs.
    # The next input limit is the ordinary 48-byte/template-pair field.
    edit("adapter/shared/b63.h", ("((uint64_t(UINT32_MAX)+1)/512)*4*39*sizeof(float)",
         "((uint64_t(512)<<20)/48)*4*39*sizeof(float)"))
    edit("adapter/shared/geometry.hpp",
         ("Every input fits the quantizer's unsigned BF16 index.",
          "The quantizer checks its own narrower domain at dispatch."),
         ("pitch*pitch*512-1<=UINT32_MAX", "pitch*pitch*256-1<=UINT32_MAX"),
         ("4096*32<=(256ull<<20)", "4096*32<=(512ull<<20)"))
    edit("engine/large/b114_plan.hpp",
         ("chunk=n<=948?512:(n<=1341?256:128);", "chunk=n<=948?512:(n<=1341?256:128);\n        if(U(2)*chunk*n*n>INT32_MAX)chunk=64;"),
         ("U(p)*p*512-1<=UINT32_MAX", "U(p)*p*256-1<=UINT32_MAX"))
    edit("operators/shared/plane_tiles.hpp",
         ("p>(U(UINT32_MAX)+1)/512/p", "p>(U(UINT32_MAX)+1)/256/p"),
         ("rows>(1ull<<32)/512", "rows>(1ull<<32)/256"),
         ("rows>(std::uint64_t(UINT32_MAX)+1)/512","rows>(std::uint64_t(UINT32_MAX)+1)/256"))
    for path in ("operators/large-medium/a72_row.hpp","operators/large-medium/a104_rows.hpp",
                 "operators/large-medium/f116.hpp","operators/large/ta_driver.cpp"):
        edit(path, ("n<=(1ull<<32)/512/n", "n<=(1ull<<32)/256/n"))
    edit("engine/large-medium/b48.cpp", ("n<=(1ull<<32)/512/n","n<=(1ull<<32)/256/n"),
         ("m<=(1ull<<32)/512","m<=(1ull<<32)/256"))
    for path in ("model/large-medium/a90_embed.hpp","operators/shared/b66_single.hpp"):
        edit(path, ("n<=(1ll<<32)/512/n","n<=(1ll<<32)/256/n"))
    edit("adapter/shared/json81.hpp",*((f"{x}.numel()<=(1ll<<32)/512",
                                        f"{x}.numel()<=(1ll<<32)/256") for x in ("value","t","ref")))

    # Do not transfer the single-rank layout changes to the CP workspace.
    edit("adapter/shared/inspect.inc",
         ('#include "geometry.hpp"', '#include "geometry.hpp"\n#include <cstdlib>'),
         ('    if(depth_check || entries.arr.size()>1 || result.chains>2){',
          '''    if(std::getenv("ODE_CP_WORLD")){
        const auto pitch=(uint64_t(result.n)+15)/16*16;
        domain(pitch*pitch*512-1<=UINT32_MAX && uint64_t(result.m)*result.m*256-1<=UINT32_MAX,
               "CP pair workspace extent");
    }
    if(depth_check || entries.arr.size()>1 || result.chains>2){'''))
    # The contiguous TM bank can exceed 32 GiB. Avoid splitting large
    # blocks across live allocations in the single-job child only.
    edit("adapter/frontend/entry.cpp",
         ('int main(int argc,char** argv){', '''static void configure_large_blocks(size_t width){
    if(width<=4096 || getenv("PYTORCH_CUDA_ALLOC_CONF") || getenv("PYTORCH_ALLOC_CONF")
       || getenv("ODE_CP_WORLD"))return;
    if(setenv("PYTORCH_ALLOC_CONF","max_split_size_mb:8192",0))
        throw std::system_error(errno,std::generic_category(),"worker allocator setting");
}
int main(int argc,char** argv){'''),
         ('        argv[0]=worker.data();', '''        configure_large_blocks(shape.m);
        argv[0]=worker.data();'''),
         ('    size_t n=0;', '    size_t n=0, expanded=0;'),
         ('            n+=p.at("sequence").str().size()*std::min<size_t>(std::stoul(p.at("count").value),1537);',
          '''            const auto copies=std::min<size_t>(std::stoul(p.at("count").value),1537);
            const auto seq=p.at("sequence").str();
            n+=seq.size()*copies;
            for(char residue:seq)expanded+=copies*(residue=='G'?1:2);'''),
         ('n=0; } // hint only;', 'n=expanded=0; } // hint only;'),
         ('        execl(worker.c_str(),worker.c_str(),"--cold227",(char*)nullptr);',
          '''        if(expanded>4096 && !getenv("PYTORCH_CUDA_ALLOC_CONF") && !getenv("PYTORCH_ALLOC_CONF")
           && !getenv("ODE_CP_WORLD") && setenv("PYTORCH_ALLOC_CONF","max_split_size_mb:8192",0))_exit(125);
        execl(worker.c_str(),worker.c_str(),"--cold227",(char*)nullptr);'''))
