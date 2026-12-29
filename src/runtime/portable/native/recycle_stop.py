"""Final-pass checks for the native single-device schedule and its receipt."""


def apply(files, once):
    """Validate a tentative stop after the full-width pass and track every attempt."""
    def edit(path, pairs):
        text = files[path].decode()
        for before, after in pairs:
            text = once(text, before, after)
        files[path] = text.encode()

    edit('core/model/large-medium/prediction.inc', [
        (r"""            return pair;
        };
        auto [s,z]=a88::run(w,f,embedded,tm,msa,stack,observe,normalize);
        need(ops.reused_projection==(ops.dummy_projection.defined()?recycle36::rounds()-1:0),"template count");
        std::fprintf(stderr,"TEMPLATE304 %u %u\n",seed,ops.reused_projection);
#endif
""",
         r"""            return pair;
        };
        auto [s,z]=a88::run(w,f,embedded,tm,msa,stack,observe,normalize);
        // Retire only after Monitor has accepted the seed's actual final pass,
        // before refiner/confidence allocate their suffix workspaces.
        if(recycle36::adapt())owner->stack.sync();
        need(ops.reused_projection==(ops.dummy_projection.defined()?recycle36::rounds()-1:0),"template count");
        std::fprintf(stderr,"TEMPLATE304 %u %u\n",seed,ops.reused_projection);
#endif
"""),
    ])

    edit('core/model/shared/recycle.hpp', [
        (r"""inline Mode mode51(){return adapt()?Mode::adapt:Mode::control;}
struct Protocol {
    unsigned depth[2]={10,10}, calls=0, count=0, completed=0;
    bool stable=false;
    void begin(){
        check375(calls==completed && calls<2);
        ++calls; count=0; stable=false;
    }
    unsigned current()const{return depth[calls==2];}
    void check(unsigned k,double a,double b,Mode mode){
        check375(calls==completed+1 && ++count==k && k<=current() &&
                 std::isfinite(a) && std::isfinite(b) && a>=0 && b>=0);
        const bool ok=k>=3 && a<=0.02 && b<=0.02;
        if(mode==Mode::adapt && stable && ok && k<current())depth[calls-1]=k+1;
        stable=ok;
        if(k==current())++completed;
""",
         r"""inline Mode mode51(){return adapt()?Mode::adapt:Mode::control;}
struct Protocol {
    unsigned depth[2]={10,10}, calls=0, count=0, completed=0;
    unsigned last_strict=0;
    unsigned terminal_masks[2]={0,0}, protect[2]={0,0};
    bool stable=false;
    void begin(){
        check375(calls==completed && calls<2);
        ++calls; count=0; stable=false; last_strict=0; terminal_masks[calls-1]=protect[calls-1]=0;
    }
    unsigned current()const{return depth[calls==2];}
    void check(unsigned k,double a,double b,Mode mode){
        check375(calls==completed+1 && ++count==k && k<=current() &&
                 std::isfinite(a) && std::isfinite(b) && a>=0 && b>=0);
        // Both schedules recheck the full-width pass using their respective
        // stability criteria before accepting the tentative depth.
        const bool combined=mode==Mode::adapt && compress();
        const double threshold=!combined && k==current() && k<10 ? 0.015 : 0.02;
        // The two observations plus their full-width confirmation must
        // include at least one strict observation. A relaxed-only plateau
        // does not establish convergence of the pair representation.
        if(k>=3 && a<=threshold && b<=threshold)last_strict=k;
        const bool recent_strict=k<=last_strict+2;
        const bool ok=k>=3 && (last_strict==k ||
            (combined && a<=0.001 && b<=0.04 && (k!=current() || recent_strict)));
        // A tentative final pass has already executed full attention. Keep
        // that fact even if its certificate fails and the cycle cap grows.
        if(k==current())terminal_masks[calls-1]|=1u<<(k-1);
        if(mode==Mode::adapt && k==current() && k<10 && !ok){
            depth[calls-1]=10;
            stable=false;
            return;
        }
        if(mode==Mode::adapt && stable && ok && k<current())depth[calls-1]=k+1;
        stable=ok;
        if(k==current())++completed;
"""),
        (r"""    {0x2fbf,0x37fe}, // 47

};
inline unsigned heads(unsigned layer,unsigned d,unsigned r,unsigned cap){
    check375(layer<48 && d<2 && r<cap && cap<=10);
    if(!compress() || r+1==cap)return 16;
    unsigned width=std::popcount(mask[layer][d]);
    check375(width==8 || width==12 || width==16);
    return width;
""",
         r"""    {0x2fbf,0x37fe}, // 47

};
inline unsigned heads(unsigned layer,unsigned d,unsigned r,unsigned cap,unsigned prior_full=0){
    check375(layer<48 && d<2 && r<cap && cap<=10);
    if(!compress() || r+1==cap || (prior_full&(1u<<r)))return 16;
    unsigned width=std::popcount(mask[layer][d]);
    check375(width==8 || width==12 || width==16);
    return width;
"""),
    ])

    edit('core/operators/large-medium/range_driver.inc', [
        (r"""    }
    void end117(){
        if(mode117 && (blocks23==recycle36::first() || blocks23==recycle36::blocks())){
            cu(cuStreamSynchronize(nullptr));
            if(mode117==4){
                // The original stream fence above covers the last projection,
""",
         r"""    }
    void end117(){
        if(mode117 && (blocks23==recycle36::first() || blocks23==recycle36::blocks())){
            // Monitor observes after the last layer. Do not retire a tentative
            // seed boundary before that full pass has been certified.
            if(recycle36::adapt()){
                const unsigned seed_end=blocks23==recycle36::blocks()?2u:1u;
                if(recycle36::state.completed<seed_end || freed117>=seed_end)return;
            }
            cu(cuStreamSynchronize(nullptr));
            if(mode117==4){
                // The original stream fence above covers the last projection,
"""),
        (r"""        end117();
    }
    void finish23() {
        if(report23 || !pair23 || blocks23<recycle36::blocks())return;
        ensure(blocks23==recycle36::blocks() && use23[0]==blocks23 && use23[1]==blocks23,"range totals");
        std::fprintf(stdout,"RANGE23 %u %u %u %u %s %s\n",length23,blocks23,use23[0],use23[1],
""",
         r"""        end117();
    }
    void finish23() {
        // The owner calls synchronize after a certified seed, before suffix
        // allocations. This also commits the first seed's deferred scratch.
        if(recycle36::adapt() && !report23)end117();
        if(report23 || !pair23 || blocks23<recycle36::blocks())return;
        ensure(blocks23==recycle36::blocks() && use23[0]==blocks23 && use23[1]==blocks23,"range totals");
        std::fprintf(stdout,"RANGE23 %u %u %u %u %s %s\n",length23,blocks23,use23[0],use23[1],
"""),
        (r"""#endif
            unsigned active=0,short_count=0;
            if(recycle36::compress()){
                for(auto cap:recycle36::state.depth)
                    for(unsigned r=0;r<cap;++r)for(unsigned l=0;l<48;++l)for(unsigned d=0;d<2;++d){
                        auto h=recycle36::heads(l,d,r,cap);
                        active+=h;short_count+=(h<16);
                    }
            }
            ensure(heads375==active && short375==short_count && final375==(recycle36::compress()?192u:0u),
                   "optional attention coverage");
            std::fprintf(stdout,"OPTIONS375 %u %u %u %u %u %u\n",recycle36::options(),recycle36::state.depth[0],
                         recycle36::state.depth[1],heads375,short375,final375);
""",
         r"""#endif
            unsigned active=0,short_count=0;
            if(recycle36::compress()){
                for(unsigned seed=0;seed<2;++seed)
                    for(unsigned r=0;r<recycle36::state.depth[seed];++r)for(unsigned l=0;l<48;++l)for(unsigned d=0;d<2;++d){
                        auto h=recycle36::heads(l,d,r,recycle36::state.depth[seed],
                                                recycle36::state.terminal_masks[seed] | recycle36::state.protect[seed]);
                        active+=h;short_count+=(h<16);
                    }
            }
            const unsigned terminal_passes=std::popcount(recycle36::state.terminal_masks[0])+
                                           std::popcount(recycle36::state.terminal_masks[1]);
            ensure(heads375==active && short375==short_count && final375==(recycle36::compress()?96u*terminal_passes:0u),
                   "optional attention coverage");
            std::fprintf(stdout,"OPTIONS375 %u %u %u %u %u %u\n",recycle36::options(),recycle36::state.depth[0],
                         recycle36::state.depth[1],heads375,short375,final375);
"""),
    ])

    edit('core/operators/shared/recycle_monitor.hpp', [
        (r"""            previous_s=std::move(sn);
            previous_z=std::move(zn);
        }
        state.check(k,ds,dz,mode51());
        std::fprintf(stdout,"DRIFT375 %u %u %.17g %.17g %u\n",state.calls,k,ds,dz,rounds());
    }
    template<class Pool> void finish(Pool& pool) const {
""",
         r"""            previous_s=std::move(sn);
            previous_z=std::move(zn);
        }
        const unsigned before=rounds();
        state.check(k,ds,dz,mode51());
        if(adapt() && k==before && before<10)
            std::fprintf(stdout,"STOPCHECK7 %u %u %u %u %u\n",state.calls,k,before,rounds(),
                         unsigned(state.completed==state.calls));
        std::fprintf(stdout,"DRIFT375 %u %u %.17g %.17g %u\n",state.calls,k,ds,dz,rounds());
    }
    template<class Pool> void finish(Pool& pool) const {
"""),
    ])

    edit('runtime/cli.py', [
        (r"""    if args.early_stop:out.append("--early-stop")
    return out

def schedule375(find, n, choice):
    if not choice:
        require(not find("OPTIONS375") and not find("DRIFT375"),"unexpected optimization")
        return [10,10]
    result=find("OPTIONS375")
    require(len(result)==1 and len(result[0])==6,"missing options coverage")
""",
         r"""    if args.early_stop:out.append("--early-stop")
    return out

def attention_counts375(depths, terminal_masks, protected=(0,0)):
    attempts=sum(bin(mask).count("1") for mask in terminal_masks)
    terminal_masks=[a|b for a,b in zip(terminal_masks,protected)]
    full=sum(bool(mask & (1 << r))
             for cap,mask in zip(depths,terminal_masks) for r in range(cap))
    total=sum(depths)
    return [(total-full)*1204+full*1536,(total-full)*77,96*attempts]


def schedule375(find, n, choice):
    if not choice:
        require(not find("OPTIONS375") and not find("DRIFT375") and not find("STOPCHECK7"),"unexpected optimization")
        return [10,10]
    result=find("OPTIONS375")
    require(len(result)==1 and len(result[0])==6,"missing options coverage")
"""),
        (r"""    require(selected==choice and 5<=a<=10 and 5<=b<=10,"option mismatch")
    logs=find("DRIFT375")
    require(len(logs)==a+b,"missing drifts")
    for ordinal,steps,offset in ((1,a,0),(2,b,a)):
        cap=10
        last=False
        for k,row in enumerate(logs[offset:offset+steps],1):
            require(len(row)==5 and row[:2]==[str(ordinal),str(k)],"drift order")
""",
         r"""    require(selected==choice and 5<=a<=10 and 5<=b<=10,"option mismatch")
    logs=find("DRIFT375")
    require(len(logs)==a+b,"missing drifts")
    terminal_masks=[]
    require(not find("ASSEMBLY_DRIFT"),"unexpected assembly probe")
    certificates=[]
    for ordinal,steps,offset in ((1,a,0),(2,b,a)):
        cap=10
        terminal_mask=0
        last_strict=0
        last=False
        for k,row in enumerate(logs[offset:offset+steps],1):
            require(len(row)==5 and row[:2]==[str(ordinal),str(k)],"drift order")
"""),
        (r"""            if k<3 or not choice&2:
                require(s==z==0,"unexpected measurement")
            stable=bool(choice&2) and k>=3 and max(s,z)<=0.02
            if stable and last and k<cap:cap=k+1
            require(k<=cap and int(row[4])==cap,"bad stopping point")
            last=stable
        require(cap==steps,"wrong depth")
    expected=[(a+b-2)*1204+3072,(a+b-2)*77,192] if choice&1 else [0,0,0]
    require([heads,short,final]==expected,"attention coverage")
    k=(a+b)*48
    if n<=128:
""",
         r"""            if k<3 or not choice&2:
                require(s==z==0,"unexpected measurement")
            threshold=0.015 if choice==2 and k==cap and cap<10 else 0.02
            if k>=3 and max(s,z)<=threshold:last_strict=k
            stable=bool(choice&2) and k>=3 and (
                last_strict==k or (choice==3 and s<=0.001 and z<=0.04 and
                                   (k!=cap or last_strict>=k-2)))
            before=cap
            if k==before:terminal_mask|=1<<(k-1)
            if choice&2 and k==before and before<10:
                accepted=stable
                certificates.append([str(ordinal),str(k),str(before),
                                     str(before if accepted else 10),str(int(accepted))])
            if choice&2 and k==before and before<10 and not stable:
                cap=10
                last=False
            else:
                if stable and last and k<cap:cap=k+1
                last=stable
            require(k<=cap and int(row[4])==cap,"bad stopping point")
        require(cap==steps,"wrong depth")
        terminal_masks.append(terminal_mask)
    require(find("STOPCHECK7")==certificates,"missing or inconsistent final-pass certificate")
    expected=attention_counts375((a,b),terminal_masks) if choice&1 else [0,0,0]
    require([heads,short,final]==expected,"attention coverage")
    k=(a+b)*48
    if n<=128:
"""),
    ])


def chain_drift(files, once):
    """Bind immutable CPU chain IDs to each per-seed adaptive monitor."""
    from pathlib import Path

    def edit(key, before, after):
        files[key] = once(files[key].decode(), before, after).encode()

    for size in ("small", "medium", "large"):
        key = f"core/operators/{size}/a88_recycle.hpp"
        edit(key, "const Weights& f,const T& inputs,",
             "const Weights& f,const T& inputs,const T& chain_ids,")
        edit(key, "recycle36::Monitor monitor;", "recycle36::Monitor monitor(chain_ids);")
    for key in ("core/model/large-medium/prediction.inc", "core/model/small/prefix91.cpp"):
        edit(key, "a88::run(w,f,embedded,tm,msa,stack,",
             'a88::run(w,f,embedded,job.fields.at("asym_id"),tm,msa,stack,')
    key = "core/operators/shared/recycle_monitor.hpp"
    edit(key, "#include <cstdio>", "#include <cstdio>\n#include <map>\n#include <vector>")
    code = Path(__file__).with_name("chain_drift.inc").read_text()
    edit(key, "class Monitor {", code + "\nclass Monitor {\n    ChainDrift local;")
    edit(key, "    Monitor() {", "    explicit Monitor(const at::Tensor& ids):local(ids) {")
    edit(key, "            if(k>=3){", """            if(local.active()){
                local.observe(k,z,sn,zn,previous_s,previous_z,normalized,ds,dz);
            }else if(k>=3){""")
    key = "runtime/cli.py"
    edit(key, "    depths=schedule375(find,req.n,choice)", """    depths=schedule375(find,req.n,choice)
    strata=find("CHAIN_DRIFT")
    if choice==2:
        chains=sum(row["proteinChain"]["count"] for row in req.stock["sequences"])
        if chains>1:
            measured=[r for r in find("DRIFT375") if int(r[1])>=3]
            require(len(strata)==len(measured),"missing per-chain measurements")
            for r,obs in zip(strata,measured):
                require(len(r)==8 and r[:2]==obs[:2] and
                        r[2:4]==[str(chains),str(max(1,64//chains))],"chain geometry")
                raw=list(map(float,r[4:]))
                require(all(math.isfinite(x) and x>=0 for x in raw),"invalid chain drift")
                require(all(max(raw[j],1.5*raw[j+2])==float(obs[j+2]) for j in (0,1)),
                        "inconsistent chain drift")
        else:
            require(not strata,"unexpected monomer chain measurements")
    else:
        require(not strata,"unexpected adaptive measurements")""")
