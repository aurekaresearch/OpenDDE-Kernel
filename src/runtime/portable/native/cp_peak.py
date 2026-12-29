"""Bound the working sets of the large worker.

These rewrites act on the generated sources, not on the image bank. Neither
collective payloads nor GEMM shapes are changed. The projection
scratch owner is independent of the MSA and confidence lifetimes.
"""


# At the signed 32-bit offset boundary a BF16 pair plane occupies 4 GiB.
# Above it each replicated FP32 temporary alone costs more than 8 GiB.
# Keep the ordinary single-device layout below that boundary.
def _bound_peak(owner):
    return f"{owner}.refiner_degree()>1 || z.numel()>(1LL<<31)"


def _edit(files, path, *changes):
    key = "core/" + path
    text = files[key].decode()
    for old, new, *count in changes:
        if text.count(old) != (count[0] if count else 1):
            raise ValueError((path, old, text.count(old)))
        text = text.replace(old, new)
    files[key] = text.encode()


_HEAD_ARENA = r"""// Only Steps::tm requires one contiguous 2*p*p*512 BF16 destination.
// Reserve it before contact. All users are serial on the noncaptured owner
// stream. No returned prediction or watched block may retain a scratch view.
struct PairArena {
    T ab{};
    void reserve(const T& z,I p){
        const I n=z.size(0);
        need(!ab.defined() && n>0 && p==((n+15)/16)*16 && !at::GradMode::is_enabled(),
             "B111 arena pitch/owner");
        dense(z,{n,n,512},z.device(),bf);
        ab=at::empty({1024,p,p},z.options());
        dense(ab,{1024,p,p},z.device(),bf);
    }
    void check(const T& z)const{
        need(ab.defined() && ab.device()==z.device() && !ab.is_alias_of(z) &&
             z.scalar_type()==bf && z.is_contiguous() && z.numel()<=ab.numel()/2,
             "B111 arena alias/extent");
    }
    T plane(const T& z,I lane=0)const{
        check(z);
        need(lane==0 || lane==1,"B111 arena lane");
        return ab.view({-1}).narrow(0,lane*(ab.numel()/2),z.numel()).view_as(z);
    }
    T floats(const T& z)const{
        check(z);
        return ab.view({-1}).narrow(0,0,2*z.numel()).view(fp).view_as(z);
    }
};
"""


_HEADS = r"""
// Keep the full, contiguous FP32 projection input, but do not retain
// FP32 Z, Z+Z.T and LN(Z+Z.T) concurrently. Each LN sees exactly the
// original 512 lanes and the output GEMMs receive the original shapes.
inline void pair_scores(const a75::Group& post,const T& z,
                        std::vector<T>& ae,std::vector<T>& de,const PairArena& arena){
    const I n=z.size(0);
    need(n>0 && z.sizes().equals({n,n,512}) && z.is_contiguous() &&
         z.scalar_type()==bf && !at::GradMode::is_enabled() &&
         !at::autocast::is_autocast_enabled(z.device().type()),"CP head policy");
    const I step=std::max<I>(1,65536/n);
    auto norm=arena.ab.defined()?arena.floats(z):at::empty(z.sizes(),z.options().dtype(fp));
    for(bool symmetric:{false,true}){
        const auto before=norm._version();
        for(I first=0;first<n;first+=step){
            const I len=std::min(step,n-first);
            auto v=z.narrow(0,first,len).to(fp);
            if(symmetric)v.add_(z.narrow(1,first,len).transpose(0,1).to(fp));
            norm.narrow(0,first,len).copy_(post.ln(v,symmetric?"pde_ln":"pae_ln"));
        }
        need(norm._version()-before==(n+step-1)/step,"CP head coverage");
        auto result=post.linear(norm,symmetric?"linear_no_bias_pde":"linear_no_bias_pae");
        need(result.scalar_type()==fp && !result.is_alias_of(norm),"CP head output");
        (symmetric?de:ae).push_back(std::move(result));
    }
}
"""


def confidence(files):
    # Reuse the projected input as BMM destination only when the wide
    # arena exists. Count the repeated input LN through the regular plan,
    # including preflight and both directions in each confidence block.
    _edit(files, "model/large/b111_launch.hpp",
          ("    const unsigned groups,per_block,per_seed;",
           """    const bool replay=U(tm.m)*512>(1ull<<31);
    const unsigned groups,per_block,per_seed;"""),
          ("per_block((local_tiles?15:17)", "per_block(2*unsigned(replay)+(local_tiles?15:17)"),
          ("    unsigned logical_slot(unsigned pos)const{",
           """    // Per TM: input LN, PG, [input LN replay], column LN, residual.
    // Fold physical ordinals back to the original plan before decoding TA/PT.
    unsigned original_slot(unsigned pos)const{
        const unsigned i=pos%per_block;
        if(!replay)return i;
        if(i>=10)return i-2;
        constexpr unsigned slots[]={0,1,0,2,3,4,5,4,6,7};
        return slots[i];
    }
    unsigned logical_slot(unsigned pos)const{"""),
          ("const unsigned k=pos%per_block;", "const unsigned k=original_slot(pos);"),
          ("const unsigned k=pos%per_block,d=", "const unsigned k=original_slot(pos),d="))
    # Last consumer of the residue pair: transfer the caller's handle. The
    # medium overload still takes const T&, so no move takes place there.
    _edit(files, "model/large-medium/a99_result.inc",
          ("confidence.run(fields,embedded,s,z,coordinates,*head_driver)",
           "confidence.run(fields,embedded,s,std::move(z),coordinates,*head_driver)"))
    _edit(files, "model/large/b111_heads.hpp",
          ("    Weights run(const Weights& f,const T& embedded,const T& s,const T& z,const T& coords,",
           "    Weights run(const Weights& f,const T& embedded,const T& s,T z,const T& coords,"),
          ("struct Silent {", _HEADS + "struct Silent {"),
          ("inline T contact(const Weights& w,const T& pair){",
           _HEAD_ARENA + "inline T contact(const Weights& w,const T& pair,const PairArena& arena){"),
          ("    auto z=pair.to(fp);", """    auto z=arena.ab.defined()?arena.floats(pair):pair.to(fp);
    if(arena.ab.defined())z.copy_(pair);"""),
          ("    unsigned count=0,local_packs=0;", "    unsigned count=0,local_packs=0;\n    PairArena arena{};"),
          ("        Steps<F> op{launch,plan};", """        // contact() and (l+r)+z have both read z on the owner stream.
        // Releasing a handle never overwrites other owners' data.
        if(striped)z.reset();"""),
          ('        pred.emplace("contact_probs",contact(w,z));', """        const bool striped=[&](){
            if constexpr(requires{launch.stack.refiner_link().refiner_degree();})
                return """ + _bound_peak("launch.stack.refiner_link()") + """;
            return false;
        }();
        Steps<F> op{launch,plan};
        if(striped && z.numel()>(1LL<<31)){
            need(plan.tm.split_confidence(),"B111 arena requires banded attention");
            op.arena.reserve(z,plan.tm.p);
            std::fprintf(stderr,"HEAD_ARENA n=%lld bytes=%lld\\n",(long long)n,
                         (long long)op.arena.ab.nbytes());
        }
        pred.emplace("contact_probs",contact(w,z,op.arena));"""),
          ('            auto zi=base+c.linear(bins,"linear_no_bias_d",512);',
           '''            auto zi=base+c.linear(bins,"linear_no_bias_d",512);
            if(striped && sample+1==5)base.reset();'''),
          ("            auto si=single;", """            if(striped){distance.reset();bins.reset();}
            auto si=single;"""),
          ("                zi=op.pair(g,stacks[i],zi);", """                if(striped)zi=op.pair(g,stacks[i],std::move(zi));
                else zi=op.pair(g,stacks[i],zi);"""),
          ("""            auto zu=zi.to(fp),su=si.to(fp);
            Exclude off(zu);
            const a75::Group post{w,c.p};
            ae.push_back(post.linear(post.ln(zu,"pae_ln"),"linear_no_bias_pae"));
            de.push_back(post.linear(post.ln(zu+zu.transpose(0,1),"pde_ln"),"linear_no_bias_pde"));""",
           """            Exclude off(zi);
            const a75::Group post{w,c.p};
            T su,zu;
            if(striped){
                pair_scores(post,zi,ae,de,op.arena);
                su=si.to(fp);
            }else{
                zu=zi.to(fp);
                su=si.to(fp);
                ae.push_back(post.linear(post.ln(zu,"pae_ln"),"linear_no_bias_pae"));
                de.push_back(post.linear(post.ln(zu+zu.transpose(0,1),"pde_ln"),"linear_no_bias_pde"));
            }"""),
          ("        need(op.count==plan.per_seed", """        op.arena.ab.reset(); // release before stacking full predictions
        if(striped)std::fprintf(stderr,"CP_SCORE n=%lld rows=%lld samples=5\\n",
                                (long long)n,(long long)(65536/n));
        need(op.count==plan.per_seed"""))
    _edit(files, "model/large/b111_heads.hpp",
          ("        T xo;", "        T xo,out;"),
          ("            auto x=at::empty({512,p,p},z.options());",
           """            // Match the A105 lifetime: the PG projection is the last
            // reader of this LN until the output gate. Full-K BMM overwrites
            // its storage, never either of its own two inputs.
            need(plan.replay==arena.ab.defined(),"confidence replay arena");
            auto x=plan.replay?xin.view({512,p,p}):at::empty({512,p,p},z.options());"""),
          ("                auto ab=at::empty({1024,p,p},z.options());",
           """                if(arena.ab.defined())arena.check(z);
                auto ab=arena.ab.defined()?arena.ab:at::empty({1024,p,p},z.options());"""),
          ("            xo=at::empty_like(xin);",
           """            // Both A and B have retired at the full-K BMM. LN writes the
            // first half; after LN, x itself becomes the fresh residual output.
            xo=arena.ab.defined()?arena.plane(xin):at::empty_like(xin);
            if(plan.replay){
                // The BMM retired both lanes on this same stream. Recreate
                // exactly the original row LN in B; A is reserved for xo.
                xin=arena.plane(xin,1);
                issue({ptr(z),affine("in.weight"),affine("in.bias"),ptr(xin)});
            }"""),
          ('issue({ptr(x),affine("out.weight"),affine("out.bias"),ptr(xo)});',
           '''issue({ptr(x),affine("out.weight"),affine("out.bias"),ptr(xo)});
            if(arena.ab.defined())out=x.view({-1}).narrow(0,0,z.numel()).view_as(z);'''),
          ("        auto out=at::empty_like(z);\n        issue({ptr(xo)",
           "        if(!out.defined())out=at::empty_like(z);\n        issue({ptr(xo)"),
          ("auto y=at::empty_like(base);",
           "auto y=arena.ab.defined()?arena.plane(base):at::empty_like(base);"),
          ("auto joined=at::empty_like(base);",
           "auto joined=arena.ab.defined()?arena.plane(base,1):at::empty_like(base);"),
          ("delta=at::empty_like(flat);",
           """delta=arena.ab.defined()?arena.plane(flat):at::empty_like(flat);
        const auto initial=delta._version();"""),
          ("unsigned(delta._version())==", "unsigned(delta._version()-initial)=="),
          ("        auto out=at::empty_like(z);\n        issue({ptr(z),ptr(gamma)",
           "        auto out=arena.ab.defined()?arena.plane(z):at::empty_like(z);\n        issue({ptr(z),ptr(gamma)"))


_LOAN = r"""
// A72 is idle between recycles. This is a non-owning scope, not a graph
// cache. Only the three slots below are addressable, even if more fit.
struct Loan {
    const I plane; // BF16 elements, including both padded spatial axes
    I slots=0;
    T bank;
    Loan(const T* bytes,const T& z,I p):plane(p*p*512){
        if(!bytes)return;
        need(bytes->scalar_type()==at::kByte && bytes->device()==z.device() &&
             bytes->is_contiguous() && bytes->dim()==1 && !bytes->storage_offset() &&
             bytes->storage().nbytes()==bytes->nbytes() && !bytes->is_alias_of(z) &&
             plane>0 && bytes->numel()%2==0 && !(ptr(*bytes)%16),"MSA loan storage");
        if(bytes->numel()>=4*plane){
            slots=std::min<I>(3,bytes->numel()/(2*plane));
            bank=bytes->view(at::kBFloat16);
        }
    }
    T take(unsigned slot,b66::D dims,const T& like)const {
        if(!bank.defined())return at::empty(dims,like.options());
        need(slot<3 && like.device()==bank.device() && like.scalar_type()==bf &&
             !like.is_alias_of(bank),"MSA loan owner");
        I count=1;
        for(I width:dims){
            need(width>0 && count<=2*plane/width,"MSA loan shape");
            count*=width;
        }
        need(count<=plane || (slot==0 && count==2*plane),"MSA loan interval");
        // Tighter CP layouts may only hold two padded planes. In that
        // case slot 2 is separately allocated, never a partial view.
        if(slot>=slots)return at::empty(dims,like.options());
        auto view=bank.narrow(0,I(slot)*plane,count).view(dims);
        need(ptr(view)==ptr(bank)+2*U(slot)*plane && view.is_contiguous(),"MSA loan offset");
        return view;
    }
};
"""


def msa(files):
    # The stack replaces z at every layer. Keep no extra caller reference
    # to layer zero's input during the other 47 layers.
    _edit(files, "operators/large/a88_recycle.hpp",
          ("std::tie(s,z)=stack(s,z);", "std::tie(s,z)=stack(s,std::move(z));"))
    # A72's only asynchronous producer joins the default stream before
    # returning from produce(). No layer in this window is being captured.
    _edit(files, "engine/large-medium/a72_device.hpp",
          ("    void release_workspace(){", """    template<class Cycle,class W>
    T run_msa(Cycle& cycle,const W& weights,T m,T z){
        if constexpr(requires{cycle.msa(weights,m,z,nullptr);}){
            if(""" + _bound_peak("driver") + """){
                device();
                if(!scratch.defined())
                    scratch=at::empty({int64_t(program.workspace_bytes())},bank.options());
                auto exclusive=[&]{
                    require(scratch.use_count()==1 && scratch.storage().unique() &&
                            !scratch.is_view() && scratch.nbytes()==program.workspace_bytes(),
                            "MSA loan leaked");
                };
                exclusive();
                require(!m.is_alias_of(scratch) && !z.is_alias_of(scratch),"MSA loan input");
                auto out=cycle.msa(weights,std::move(m),std::move(z),&scratch);
                exclusive();
                return out;
            }
        }
        return cycle.msa(weights,std::move(m),std::move(z));
    }
    void release_workspace(){"""))
    _edit(files, "model/large-medium/prediction.inc",
          ("auto r=ops.msa(w,std::move(m),std::move(z));",
           "auto r=owner->stack.run_msa(ops,w,std::move(m),std::move(z));"))
    _edit(files, "model/large/a105_cycle.hpp",
          ("T msa(const Weights& w,T m,T z){", "T msa(const Weights& w,T m,T z,const T* bytes=nullptr){"),
          ("        auto emit=[&]", """        const Loan loan(bytes,z,b114::Geo(plan.n).p);
        if(bytes)std::fprintf(stderr,"CP_MSA_LEASE n=%u slots=%d bytes=%llu\\n",plan.n,
            int(loan.slots),(unsigned long long)(2*loan.slots*loan.plane));
        auto emit=[&]"""),
          ("std::move(z),emit,i);", "std::move(z),emit,i,loan);", 2))
    # Slots [0,1]=AB + [2]=xin, then contract AB into dead xin. After
    # contraction [0]=replay, [1]=xo, and only after column LN [2]=update.
    _edit(files, "operators/large/a105_tm.hpp",
          ("namespace detail {", _LOAN+"namespace detail {"),
          ("bool incoming,Launch& issue){","bool incoming,Launch& issue,const Loan& loan){"),
          ("Launch&& issue,unsigned block){","Launch&& issue,unsigned block,const Loan& loan){"),
          ("z,false,issue);","z,false,issue,loan);"),
          ("mid,true,issue);","mid,true,issue,loan);"),
          ("at::empty({1024,p,p},z.options())","loan.take(0,{1024,p,p},z)"),
          ("auto xin=at::empty({p*p,512},z.options());","auto xin=loan.take(2,{p*p,512},z);"),
          ("auto replay=at::empty({p*p,512},z.options());","auto replay=loan.take(0,{p*p,512},z);"),
          ("auto xo=at::empty_like(replay);","auto xo=loan.take(1,{p*p,512},z);"),
          ("auto update=at::empty_like(z);","auto update=loan.take(2,{n,n,512},z);"))
    _edit(files, "model/large/b106.hpp",
          ("#include <b88_aux.hpp>", '#include <b88_aux.hpp>\n#include "a105_tm.hpp"'),
          ("    b114::Geo geo;", "    b114::Geo geo;\n    const a105::Loan& loan;"),
          ("Issue&& issue,unsigned block){", "Issue&& issue,unsigned block,const a105::Loan& loan){"),
          ("{issue,unsigned(n),geo}", "{issue,unsigned(n),geo,loan}"),
          ("auto out=at::empty_like(x);", "auto out=flat?at::empty_like(x):loan.take(0,{n,n,512},x);"),
          ("T tiles,dst;", "T tiles,dst;\n        int64_t before=0;"),
          ("if(!first)dst=piece.new_empty({n,n,512});",
           "if(!first){dst=loan.take(1,{n,n,512},piece);before=dst._version();}"),
          ("auto dst=at::empty({m,512},z.options());",
           "auto dst=loan.take(0,{m,512},z);\n        const auto before=dst._version();"),
          ("unsigned(dst._version())", "unsigned(dst._version()-before)", 2))


def activation_pool(files):
    """Reuse cached CUDA memory when raw driver space cannot fit projection scratch.

    The large worker uses one visible device per rank, including the local-only
    case. Keep the driver allocation when it fits. Both regular retire
    paths and exception cleanup must release through the original owner.
    """
    _edit(files, "operators/large/ta_driver.cpp",
          ('#include <cuda.h>',
           '#include <cuda.h>\n#include <ATen/ops/empty.h>'),
          ('#include "range_driver.inc"',
           '#define ODE_CP_POOL\n#include "range_driver.inc"\n#undef ODE_CP_POOL'))
    _edit(files, "operators/large-medium/range_driver.inc",
          ('    void cleanup117() noexcept {',
           r"""#ifdef ODE_CP_POOL
    // The large worker only submits work to the default stream, with no graph capture.
    // This storage holds bytes, never a tensor used by another operator.
    at::Tensor activation_pool;
#endif
    void cleanup117() noexcept {
#ifdef ODE_CP_POOL
        if(activation_pool.defined()){
            if(temp117)cuStreamSynchronize(nullptr);
            temp117=0;
            activation_pool.reset();
        }
#endif"""),
          ('            cu(cuMemAlloc(&fresh,tempBytes117));',
           r"""#ifdef ODE_CP_POOL
            size_t available=0,total=0;
            cu(cuMemGetInfo(&available,&total));
            if(available<tempBytes117){
                ensure(!activation_pool.defined(),"overlapping projection activation");
                activation_pool=at::empty({static_cast<int64_t>(tempBytes117)},
                    at::TensorOptions().device(at::kCUDA,0).dtype(at::kByte));
                fresh=reinterpret_cast<CUdeviceptr>(activation_pool.data_ptr());
                std::fprintf(stderr,"CP_ACTIVATION_POOL rank=%u bytes=%llu available=%zu\n",
                    unsigned(cp.rank()),(unsigned long long)tempBytes117,available);
            }else
#endif
            cu(cuMemAlloc(&fresh,tempBytes117));"""),
          ('                cu(cuMemFree(old_x));',
           r"""#ifdef ODE_CP_POOL
                if(activation_pool.defined())activation_pool.reset();
                else
#endif
                cu(cuMemFree(old_x));"""),
          ('                cu(cuMemFree(temp117));temp117=0;',
           r"""#ifdef ODE_CP_POOL
                if(activation_pool.defined())activation_pool.reset();
                else
#endif
                cu(cuMemFree(temp117));
                temp117=0;"""))


def apply(files):
    confidence(files)
    msa(files)
    activation_pool(files)
