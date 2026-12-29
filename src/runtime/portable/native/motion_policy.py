"""Use measured pair drift to defer lossy head selection during active refinement."""
def apply(files, once):
    def edit(key, before, after):
        files[key] = once(files[key].decode(), before, after).encode()

    for size in ("small","medium","large"):
        edit(f"core/operators/{size}/a88_recycle.hpp","Monitor monitor(chain_ids);",
             "Monitor monitor(chain_ids,pool.count,depth);")
    key = "core/operators/shared/recycle_monitor.hpp"
    edit(key, "    explicit Monitor(const at::Tensor& ids):local(ids) {", """    bool assess;
    int64_t drawn,population,interfaces=0;
    Monitor(const at::Tensor& ids,int64_t rows,int64_t depth):local(ids),assess(false),drawn(rows),population(depth) {
        if(compress()){
            check375(ids.device().is_cpu() && ids.scalar_type()==at::kLong && ids.numel()>0 &&
                     drawn>0 && drawn<=population);
            std::map<int64_t,bool> seen;
            auto seq=ids.contiguous();
            for(int64_t i=0;i<seq.numel();++i)seen.emplace(seq.data_ptr<int64_t>()[i],true);
            const auto chains=int64_t(seen.size());
            interfaces=chains*(chains-1)/2;
            assess=interfaces>0;
        }""")
    edit(key, "        if(adapt() && k>=2){", """        if((adapt() && k>=2) || (assess && k<=6)){""")
    edit(key, "            if(local.active()){", """            if(adapt() && local.active()){""")
    edit(key, "            }else if(k>=3){","            }else if(adapt() && k>=3){")
    edit(key, "            previous_s=std::move(sn);", """            if(assess && k>=2 && k<=6){
                // Sum the redraw proxy across unordered chain pairs. This is a heuristic,
                // not the actual overlap after filtering or row pairing.
                const double delta=(adapt() && k>=3) ? dz :
                    (zn-previous_z).square().mean().item<double>();
                check375(std::isfinite(delta) && delta>=0);
                // Discount draws with little non-query evidence. One nominal
                // observation per standard amino acid is a smoothing prior.
                // Both sides of a pair need support. This estimates no contacts.
                const double support=(drawn-1.0)/(drawn-1.0+20.0);
                const double exposure=support*std::min(population,drawn*interfaces)/population;
                const bool full=delta*exposure*exposure*332.0>0.02*1536.0;
                if(full)state.protect[state.calls-1]|=1u<<k;
                std::fprintf(stdout,"PAIR_MOTION %u %u %lld %lld %.17g %u\\n",
                    state.calls,k,(long long)drawn,(long long)population,delta,unsigned(full));
            }
            previous_s=std::move(sn);""")
    key = "runtime/cli.py"
    edit(key, "def schedule375(find, n, choice):", "def schedule375(find, n, choice, chains=1):")
    edit(key, "    depths=schedule375(find,req.n,choice)", """    depths=schedule375(find,req.n,choice,
                       sum(x["proteinChain"]["count"] for x in req.stock["sequences"]) if choice&1 else 1)""")
    edit(key, "    expected=attention_counts375((a,b),terminal_masks) if choice&1 else [0,0,0]", """    protected=[0,0]
    records=iter(find("PAIR_MOTION"))
    if chains>1 and choice&1:
        for seed,steps,offset in ((0,a,0),(1,b,a)):
            depth=int(find("START")[seed][4])
            for k in range(2,min(steps,6)+1):
                row=next(records,None)
                require(row and len(row)==6 and list(map(int,row[:4]))==
                        [seed+1,k,min(1280,depth),depth] and depth>0,"pair motion order")
                delta=float(row[4])
                require(math.isfinite(delta) and delta>=0 and (k==2 or choice==1 or
                        delta==float(logs[offset+k-1][3])),"invalid motion")
                support=(min(1280,depth)-1.0)/(min(1280,depth)-1.0+20.0)
                exposure=support*min(1280*(chains*(chains-1)//2),depth)/depth
                full=delta*exposure*exposure*332.0>0.02*1536.0
                require(int(row[5])==int(full),"motion policy")
                if full:protected[seed]|=1<<k
    require(next(records,None) is None,"unexpected motion")
    expected=attention_counts375((a,b),terminal_masks,protected) if choice&1 else [0,0,0]""")
