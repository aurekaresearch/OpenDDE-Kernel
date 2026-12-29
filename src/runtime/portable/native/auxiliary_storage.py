"""Bound the large worker's template and MSA temporaries on one ordered stream.

Apply after CP scratch selection and input retirement. The trunk owns the
arena. Reuse it only within the existing template/one-block lifetime; no
change to CP collectives, row limits, weights or image selection.
"""

ENGINE = "core/engine/large-medium/a72_device.hpp"
PRED = "core/model/large-medium/prediction.inc"
CYCLE = "core/model/large/a105_cycle.hpp"
TEMPLATE = "core/model/large/b103_template.hpp"

OPM = "core/operators/large/a104_msa.hpp"
PAIR = "core/model/large/b106.hpp"
RECYCLE = "core/operators/large/a88_recycle.hpp"
TM = "core/operators/large/a105_tm.hpp"

ENGINE_CODE = r"""    // Only the large worker exposes the fourth argument. Never extend
    // scratch lifetime into a seed that has not needed the stack yet.
    template<class Cycle,class W>
    T run_template(Cycle& cycle,const W& weights,const W& fields,const T& z){
        if constexpr(requires{cycle.templates(weights,fields,z,&scratch);}){
            if(z.numel()>(1LL<<31) && driver.refiner_degree()==1 && scratch.defined()){
                device();
                require(scratch.use_count()==1 && scratch.storage().unique() &&
                        !scratch.is_view() && scratch.nbytes()==program.workspace_bytes() &&
                        !scratch.is_alias_of(z),"template scratch not exclusive");
                auto result=cycle.templates(weights,fields,z,&scratch);
                require(result.is_alias_of(scratch) && result.const_data_ptr()==scratch.const_data_ptr()
                        && result.nbytes()==z.nbytes(),"template scratch escaped");
                // A88 reads this contribution once into a fresh z+temp. Its
                // scope ends before run_msa's existing exclusivity check.
                return result;
            }
        }
        return cycle.templates(weights,fields,z);
    }
"""

BORROW = r"""        T out;
        if(bytes){
            const Loan loan(bytes,z,b114::Geo(plan.n).p);
            need(loan.slots>=2,"template arena extent");
            out=loan.take(0,{plan.n,plan.n,512},z);
        }
        return b103::templates(w,f,z,dummy_projection,checked,std::move(out));"""

FINAL = r"""    if(!row.slot.defined())
        return g.linear(at::relu(at::div(sum,4.+1e-7)),"linear_no_bias_u",512);
    // Bias-free linear on contiguous [N,N,64] folds to mm([N*N,64],W.T).
    // Explicit BF16 weight conversion replaces autocast for the out variant.
    // Do not fuse the separate BF16 residual in A88.
    y.reset();
    auto activation=at::relu(at::div(sum,4.+1e-7));
    sum.reset();
    dense(activation,{n,n,64},g.dev,bf);
    auto weight=g.get("linear_no_bias_u.weight",{512,64}).to(bf);
    auto dst=row.slot.view({n*n,512});
    const auto before=dst._version();
    Exclude guard(activation);
    at::mm_out(dst,activation.view({n*n,64}),weight.t());
    need(dst._version()==before+1 && ptr(dst)==ptr(row.slot),"template output placement");
    return std::move(row.slot);"""

NORM_BEFORE = """    auto norm=row(g,z,"layernorm_z");
    auto v=g.linear(norm,"linear_no_bias_z",64);
    v=v+constant;
    auto y=row(g,stack(g,v,row),"layernorm_v");"""
NORM_AFTER = """    auto norm=row(g,z,"layernorm_z");
    auto v=g.linear(norm,"linear_no_bias_z",64);
    // The projection is the last reader of the private 512-wide norm.
    // All producers and consumers use the same default stream.
    norm.reset();
    v=v+constant;
    auto y=row(g,stack(g,std::move(v),row),"layernorm_v");"""

OPM_OWNER = r"""// Only production's empty observer can consume the delta in-place.
// Never mutate z, a saved observation, a slice, or an A72 loan.
struct NoObservation { void operator()(const T&)const{} };

inline bool owned_opm(const T& x){
    return x.defined() && x.scalar_type()==bf && x.is_contiguous() && !x.is_view() &&
           !x.requires_grad() && !x.is_inference() && x.storage_offset()==0 &&
           x.use_count()==1 && x.storage().unique() && x.nbytes()==x.storage().nbytes();
}

inline T residual_opm(const T& z,T delta){
    require(owned_opm(delta) && !delta.is_alias_of(z) &&
            delta.sizes().equals(z.sizes()) && delta.device()==z.device() &&
            z.scalar_type()==bf,"OPM residual ownership");
    // Keep operand order and the separate BF16 division rounding.
    at::add_out(delta,z,delta);
    return delta;
}

"""
OPM_END = r"""    auto denominator=at::einsum("...abc,...adc->...bdc",{mask,mask})+1e-3;
    if(!consume)return out/denominator;
    // Every copy_ writes a disjoint complete interval, including the final tail.
    require(owned_opm(out) && out._version()==(n+chunk-1)/chunk &&
            denominator.scalar_type()==bf && denominator.sizes().equals(b66::D{n,n,1}) &&
            !out.is_alias_of(denominator),"OPM normalization ownership");
    out.div_(denominator);
    return out;"""

LEASED_PAIR = r"""// The last TM step returned a fresh z+update. Nothing else may retain
// this result. Neither the next block nor the trunk may receive a loan view.
template<class Attention,class Transition>
T leased_pair(T z,const a105::Loan& loan,Attention&& attention,Transition&& transition){
    auto owner=[&](int writes){
        need(z.defined() && z.dim()==3 && z.size(0)==z.size(1) && z.size(2)==512 &&
             z.is_contiguous() && !z.storage_offset() && z.scalar_type()==bf &&
             !z.requires_grad() && !z.is_inference() && !z.is_view() && !z.is_neg() &&
             z.use_count()==1 && z.storage().unique() && z.storage().nbytes()==z.nbytes() &&
             z._version()==writes,"MSA residual ownership");
    };
    owner(0);
    need(loan.bank.defined() && loan.slots>=2 && z.numel()<=loan.plane &&
         !z.is_alias_of(loan.bank),"MSA residual arena");
    const auto original=ptr(z);
    auto check=[&](const T& d,int slot){
        need(d.defined() && d.scalar_type()==bf && d.device()==z.device() &&
             d.is_contiguous() && !d.requires_grad() && !d.is_inference() && !d.is_neg() &&
             d.sizes().equals(z.sizes()) && d.is_alias_of(loan.bank) && !d.is_alias_of(z) &&
             d.storage_offset()==slot*loan.plane &&
             ptr(d)==ptr(loan.bank)+2*U(slot)*loan.plane,"MSA residual slot");
    };
    int writes=0;
    for(auto name:{"tri_att_start","tri_att_end"}){
        auto d=attention(name,z);
        owner(writes);
        check(d,1);
        // All slabs, including O, have finished issuing reads on this stream.
        // Keep the BF16 rounding before transposition and the original operand order.
        const auto before=d._version();
        at::add_out(d,z,d);
        z.copy_(d.transpose(0,1));
        need(d._version()==before+1,"MSA attention residual");
        ++writes;
    }
    auto d=transition(z);
    owner(2);
    check(d,0);
    const auto before=d._version();
    at::add_out(z,z,d);
    owner(3);
    need(d._version()==before && ptr(z)==original,"MSA leased completion");
    return z;
}

"""
LEASED_CALL = r"""        if(loan.bank.defined()){
            need(block<4,"MSA PT block");
            return leased_pair(std::move(z),loan,
                [&](const char* key,const T& x){return attention(local.sub(key),x);},
                [&](const T& x){return transition(local.sub("pair_transition"),x);});
        }
"""


def apply(files):
    # Stage changes atomically. Refuse a renamed producer, changed lifetime
    # boundary or an already transformed snapshot instead of guessing.
    updated = {}

    def edit(key, *pairs):
        text = files[key].decode()
        for old, new in pairs:
            if text.count(old) != 1 or new in text:
                raise ValueError((key, old, "unexpected auxiliary source"))
            text = text.replace(old, new)
        updated[key] = text.encode()

    def ordered(key, *steps):
        text = files[key].decode()
        pos = 0
        for step in steps:
            if text.count(step) != 1 or text.find(step, pos) < 0:
                raise ValueError((key, step, "unverified ownership"))
            pos = text.index(step, pos) + len(step)

    ordered(ENGINE, "T run_msa(", "MSA loan leaked", "exclusive();\n                return out;")
    ordered(PRED, 'f.erase("relp")', "auto r=ops.templates(w,f,z);", "field=src;")
    ordered(RECYCLE, "auto temp=tm(z);", "z=z+temp;\n        }\n        T ids=pool.draw();",
            "z=msa(std::move(m),std::move(z));", "std::tie(s,z)=stack(s,std::move(z));")
    ordered(TM, "return z+update;", 'return detail::step(pair.sub("tri_mul_in"),mid,true,issue,loan);')
    ordered(CYCLE, "z=both(pair,std::move(z),emit,i,loan);", "z=b106::run(local,std::move(z),emit,i,loan);")
    ordered(PAIR, "dst=loan.take(1,", "TA assembly version", "dst=loan.take(0,", "MSA PT version",
            "z=(z+delta).transpose(0,1).contiguous();")
    ordered(TEMPLATE, "T stack(const Group& root,T z,Norm& norm)", NORM_BEFORE)

    # A72's optional fourth argument exists only for the large cycle.
    hook = "    template<class Cycle,class W>\n    T run_msa("
    # Ordinary single-device cycles may borrow idle scratch after the first
    # stack. The template and MSA paths share the same minimum extent:
    # two padded BF16 planes of width 512. Keep the original wide and CP
    # allocation policies when the stack has not created scratch yet.
    wide = "z.numel()>(1LL<<31)"
    pitch = "((z.size(0)+15)/16*16)"
    resident = f"(scratch.defined() && scratch.nbytes()>=2ULL*{pitch}*{pitch}*1024)"
    eligible = f"({wide} || {resident})"
    edit(ENGINE, (f"driver.refiner_degree()>1 || {wide}",
                  f"driver.refiner_degree()>1 || {eligible}"),
         (hook, ENGINE_CODE.replace(wide, eligible) + hook))
    edit(PRED, ("auto r=ops.templates(w,f,z);", "auto r=owner->stack.run_template(ops,w,f,z);"))
    edit(CYCLE,
         ("T templates(const Weights& w,const Weights& f,const T& z){",
          "T templates(const Weights& w,const Weights& f,const T& z,const T* bytes=nullptr){"),
         ("        return b103::templates(w,f,z,dummy_projection,checked);", BORROW))
    # Reducing a count can expand every flag to int64 before summing.
    # Inspect all bits (including the sign of zero) with a Boolean reduction.
    edit(TEMPLATE,
         ('at::count_nonzero(x.view(at::kInt)).eq(0)', 'x.view(at::kInt).any().logical_not()'),
         (NORM_BEFORE, NORM_AFTER),
         ("    unsigned ordinal=0;","    unsigned ordinal=0;\n    T slot{};"),
         ("        auto out=at::empty_like(x);",'''        T out;
        if(!ordinal && slot.defined()){
            dense(slot,{n,n,512},g.dev,bf);
            need(!flat && !slot.is_alias_of(x),"template input overlap");
            out=slot;
        }else out=at::empty_like(x);'''),
         ('    return g.linear(at::relu(at::div(sum,4.+1e-7)),"linear_no_bias_u",512);', FINAL),
         ('T& constant,Fn&& issue){','T& constant,Fn&& issue,T slot={}){'),
         ('    detail::Rows<Fn> row{issue,n};','    detail::Rows<Fn> row{issue,n,0,std::move(slot)};'))

    # OPM: preserve saved observations. Only consume the private numerator
    # for the production no-observer route.
    edit(OPM,
         ("inline T opm(", OPM_OWNER + "inline T opm("),
         ("const T& mask,I chunk){", "const T& mask,I chunk,bool consume=false){"),
         ("if(!first)out=piece.new_zeros({n,n,512});",
          "if(!first)out=consume?piece.new_empty({n,n,512}):piece.new_zeros({n,n,512});"),
         ('    auto delta=out/(at::einsum("...abc,...adc->...bdc",{mask,mask})+1e-3);\n    return delta;',
          OPM_END),
         ("    auto delta=opm(g,a,b,mask,geo.chunk);\n    observe(delta);",
          """    constexpr bool consume=!cpu && std::is_same_v<std::remove_cvref_t<Observe>,NoObservation>;
    auto delta=opm(g,a,b,mask,geo.chunk,consume);
    observe(delta);
    if constexpr(consume)return {m,residual_opm(z,std::move(delta))};"""),
         ("root,m,z,issue,[](const T&){});", "root,m,z,issue,detail::NoObservation{});"))

    # B106: both TA directions, followed by PT. Leave no-loan code intact.
    loop = '        for(auto name:{"tri_att_start","tri_att_end"}){'
    steps = "template<class Issue> struct Steps"
    edit(PAIR, (loop, LEASED_CALL + loop), (steps, LEASED_PAIR + steps))
    # After template returns, only the freshly allocated cycle state may be overwritten.
    ordered(RECYCLE, "z=zi+update;", "visit(z);\n        {", "auto temp=tm(z);", "visit(temp);", "z=z+temp;")
    edit(RECYCLE, ("            z=z+temp;\n", r"""            // A third full plane can exceed the largest reusable allocation
            // on the wide path. For ordinary planes keep the allocation order
            // that lets the caching allocator reuse blocks later in the seed.
            if(medium && z.numel()>INT32_MAX){
                // Large CUDA recycle: z is the new, unobserved result of zi+update.
                // The template projection and Visit have finished reading it. Keep
                // the borrowed contribution read-only and preserve BF16 add order.
                check(z,dev,dt,{n,n,512});
                need(z.scalar_type()==at::kBFloat16 && !z.is_view() &&
                     z.storage_offset()==0 && z.nbytes()==z.storage().nbytes() &&
                     z.use_count()==1 && z.storage().unique() &&
                     !z.is_alias_of(zi) && !z.is_alias_of(temp),
                     "template residual ownership");
                const auto address=z.const_data_ptr();
                const auto before=z._version(), contribution=temp._version();
                at::add_out(z,z,temp);
                need(z.const_data_ptr()==address && z._version()==before+1 &&
                     temp._version()==contribution,"template residual placement");
            }else z=z+temp;
"""))
    files.update(updated)
