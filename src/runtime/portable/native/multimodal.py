"""Enable full-modality (protein, RNA, DNA, ligand, PTM) hybrid native builds.

Call apply(files) at materialization. Every multimodal C++ branch in shared
headers is strictly guarded by `#ifdef MM_BRIDGE`, leaving all standalone
pure-protein worker binaries (`entry`, `worker-small`, `worker-medium`,
`worker-large`) compiled without `-DMM_BRIDGE` with 100% original pure-protein
and 2-seed invariants intact.

Multimodal extensions (`mm_small.so`, `mm_medium.so`, `mm_large.so`) are built
with `-DMM_BRIDGE` and LibTorch `TORCH_LIBRARY` (zero `Python.h` / `pybind11` /
`libtorch_python.so` dependency) so `py3-none` wheels remain CPython-ABI
independent across Python 3.12–3.14.
"""
from __future__ import annotations

from pathlib import Path


def _once(text: str, old: str, new: str, label: str) -> str:
    if text.count(old) != 1:
        raise ValueError(f"multimodal patch anchor mismatch in {label}: {old!r} (count={text.count(old)})")
    return text.replace(old, new, 1)


def apply(files: dict[str, bytes]) -> None:
    def bridge(original: str, alternative: str, *, indent: int = 0,
               shared_first_line: bool = False) -> tuple[str, str]:
        """Keep the standalone branch identical to the exact match anchor."""
        prefix = original[:original.index("\n") + 1] if shared_first_line else ""
        fallback = " " * indent + original[len(prefix):]
        return original, (prefix + "#ifdef MM_BRIDGE\n" + alternative +
                          "#else\n" + fallback + "\n#endif")

    def edit(rel: str, *pairs: tuple[str, str]) -> None:
        text = files[rel].decode("utf-8")
        for old, new in pairs:
            text = _once(text, old, new, rel)
        files[rel] = text.encode("utf-8")

    # 1. Relax geometry bounds under #ifdef MM_BRIDGE only (1-atom-per-token ligands,
    # single-window small molecules A<=32, ions, and medium-token nucleic acids).
    edit(
        "core/adapter/shared/geometry.hpp",
        bridge(
            '            domain(n>4 && n<32 && chains==1 && atoms>=4*n+1 && windows()==1,\n'
            '                   "single atom window");',
            '            domain(n>4 && n<=32 && chains>=1 && chains<=n && atoms>=n && windows()==1,\n'
            '                   "single atom window");\n',
        ),
        bridge(
            'domain(n>4 && residue_capacity(n) && m>=n && m<=2*n && atoms>=4*n && b63::atom_capacity(atoms) &&\n'
            '               (chains>=1 && chains<=n/5),"protein geometry");',
            '        domain(n>4 && residue_capacity(n) && m>=n && m<=2*n && m<=atoms && atoms>=n && b63::atom_capacity(atoms) &&\n'
            '               (chains>=1 && chains<=n),"multimodal geometry");\n',
            indent=8,
        ),
        bridge(
            'domain(atoms<=8192 && bridge_refiner(m),"medium refiner and atom signature");',
            '            domain(b63::atom_capacity(atoms) && bridge_refiner(m),"medium refiner and atom signature");\n',
            indent=12,
        ),
    )

    # 2. Match medium worker atom capacity to b63::atom_capacity under #ifdef MM_BRIDGE.
    edit(
        "core/model/medium/b109_expand.hpp",
        bridge(
            'need(a>0 && ((n>=2 && n<=512 && m>=1 && m<=1024 && a<=8192) ||\n'
            '          (ode_request::bridge_pair(n) && ode_request::bridge_refiner(m) && a<=8192)),"B109 geometry");',
            '    need(a>0 && ((n>=2 && n<=512 && m>=1 && m<=1024 && b63::atom_capacity(a)) ||\n'
            '          (ode_request::bridge_pair(n) && ode_request::bridge_refiner(m) && b63::atom_capacity(a))),"B109 geometry");\n',
            indent=4,
        ),
    )
    edit(
        "core/model/medium/b111_heads.hpp",
        bridge(
            'coords.size(1)>=s.size(0) && coords.size(1)<=8192,"B111 geometry");',
            '        coords.size(1)>=s.size(0) && b63::atom_capacity(coords.size(1)),"B111 geometry");\n',
            indent=8,
        ),
    )

    # 3. Strict 1-seed execution checks under #ifdef MM_BRIDGE while keeping 100% original
    # strict 2-seed standalone worker invariants untouched under #else.
    for fam in ("small", "medium", "large"):
        edit(
            f"core/model/{fam}/a96.hpp",
            bridge(
                'need(seeds==2 && reduce==a84::device_policy(),"sampling coverage");',
                '        need(seeds==1 && reduce==a84::device_policy(),"sampling coverage");\n',
                indent=8,
            ),
        )
    edit(
        "core/model/shared/a96_local.hpp",
        bridge(
            'need(launches==384 && atom_calls==48,"atom graph submissions");',
            '        need(launches==192 && atom_calls==24,"atom graph submissions");\n',
            indent=8,
        ),
    )
    edit(
        "core/engine/small/device.inc",
        bridge(
            'need(!failed && !closed && count==recycle36::blocks() && total==count,"compact coverage");',
            '            need(!failed && !closed && count==recycle36::first() && total==count,"compact coverage");\n',
            indent=12,
        ),
        bridge(
            'need(refine_count==128,"incomplete refiner");\n'
            '            stats=main.finish(recycle36::blocks());',
            '            need(refine_count==64,"incomplete refiner");\n'
            '            stats=main.finish(recycle36::first());\n',
            indent=12,
        ),
    )

    # 3b. Run FULL range/feed/joint117/mixed driver verification at the certified seed boundary under #ifdef MM_BRIDGE
    # (and immediately retire cache117 after 1 seed when ODE_JOINT117=all5 is enabled).
    rd_rel = "core/operators/large-medium/range_driver.inc"
    rd_pairs = [
        # Each invocation of the bridge owns exactly one recycle protocol.
        bridge(
            'ensure(recycle36::state.completed==2,"optional inference schedule");',
            '            ensure(recycle36::state.completed==1,"optional inference schedule");\n',
            indent=12,
        ),
        bridge(
            'for(unsigned seed=0;seed<2;++seed)\n                    for(unsigned r=0;r<recycle36::state.depth[seed];++r)for(unsigned l=0;l<48;++l)for(unsigned d=0;d<2;++d){',
            '                for(unsigned seed=0;seed<1;++seed)\n'
            '                    for(unsigned r=0;r<recycle36::state.depth[seed];++r)for(unsigned l=0;l<48;++l)for(unsigned d=0;d<2;++d){\n',
            indent=16,
        ),
        bridge(
            'std::fprintf(stdout,"OPTIONS375 %u %u %u %u %u %u\\n",recycle36::options(),recycle36::state.depth[0],\n'
            '                         recycle36::state.depth[1],heads375,short375,final375);',
            '            recycle36::state.executed_heads = recycle36::compress() ? heads375 : blocks23*32u;\n',
            indent=12,
        ),
        bridge(
            'if(blocks23==recycle36::blocks()){cu(cuMemFree(cache117));cache117=0;}',
            '                if(blocks23==recycle36::first()){cu(cuMemFree(cache117));cache117=0;}\n',
            indent=16,
        ),
        bridge(
            '        if(guarded_tail207){\n'
            '            ensure(tail_counts207[0]==48*full_recycles220 && tail_counts207[1]==48*full_recycles220,"full precision final recycles");\n'
            '            std::fprintf(stdout,"PRECISION207 %u %u %u %u %u\\n",mode117,10-full_recycles220,full_recycles220,tail_counts207[0],tail_counts207[1]);\n'
            '        }\n'
            '        const unsigned k=mode117 && recycle36::options()?recycle36::blocks():mode117?(guarded_tail207?(10-full_recycles220)*96:960):0,pt=mode117==5?slices:0;\n'
            '        for(unsigned j=0;j<4;++j)ensure(counts117[j]==k,"joint117 direction");\n'
            '        ensure(!temp117 && !cache117 && counts117[4]==k*pt && qw117==(mode117==4?384u:48*mode117)\n'
            '            && qx117==k*(2+2*slices+pt) && checks117==k*(4+pt)\n'
            '            && freed117==(mode117?2u:0u),"joint117 coverage");',
            '        if(guarded_tail207){\n'
            '            ensure(tail_counts207[0]==48*full_recycles220 && tail_counts207[1]==0,"full precision final recycles");\n'
            '            std::fprintf(stdout,"PRECISION207 %u %u %u %u %u\\n",mode117,10-full_recycles220,full_recycles220,tail_counts207[0],tail_counts207[1]);\n'
            '        }\n'
            '        const unsigned k=mode117?recycle36::first()-(guarded_tail207?full_recycles220*48:0):0,pt=mode117==5?slices:0;\n'
            '        for(unsigned j=0;j<4;++j)ensure(counts117[j]==k,"joint117 direction");\n'
            '        ensure(!temp117 && !cache117 && counts117[4]==k*pt && qw117==(mode117==4?192u:48*mode117)\n'
            '            && qx117==k*(2+2*slices+pt) && checks117==k*(4+pt)\n'
            '            && freed117==(mode117?1u:0u),"joint117 coverage");\n',
        ),
        bridge(
            '        if(report23 || !pair23 || blocks23<recycle36::blocks())return;\n'
            '        ensure(blocks23==recycle36::blocks() && use23[0]==blocks23 && use23[1]==blocks23,"range totals");',
            '        if(report23 || !pair23 || blocks23<recycle36::first())return;\n'
            '        ensure(blocks23==recycle36::first() && use23[0]==blocks23 && use23[1]==blocks23,"range totals");\n',
        ),
    ]
    if 'const auto expected=mixed_enabled ? (blocks23-2*base_passes*48)*2 : 0u;' in files[rd_rel].decode("utf-8"):
        rd_pairs.append(bridge(
            'const auto expected=mixed_enabled ? (blocks23-2*base_passes*48)*2 : 0u;',
            '        const auto expected=mixed_enabled ? (blocks23-base_passes*48)*2 : 0u;\n',
            indent=8,
        ))
    edit(rd_rel, *rd_pairs)
    edit("core/model/shared/recycle.hpp", bridge(
        "unsigned last_strict=0;",
        "    unsigned last_strict=0, executed_heads=0;\n", indent=4,
    ))

    # 4. Support non-uniform dummy template_aatype (e.g., UNK=20 + GAP=31 in modified/ligand systems
    # like OpenBench 9dui) under #ifdef MM_BRIDGE while preserving exact uniform [64] constant shortcut
    # when all-31 and keeping standalone pure-protein builds untouched.
    for fam in ("large", "medium"):
        edit(
            f"core/model/{fam}/b103_template.hpp",
            bridge(
                '    need(at::stack({aa.eq(31).all(),vis.lt(0).all(),token.any().logical_not(),\n'
                '            zero(dist),zero(beta),zero(unit),zero(back)}).all().template item<bool>(),"non-dummy template");',
                '    const bool uniform_gap=aa.eq(31).all().template item<bool>();\n'
                '    const bool same_slots=aa.eq(aa[0].unsqueeze(0)).all().template item<bool>();\n'
                '    need(at::stack({aa.ge(0).all(),aa.lt(32).all(),vis.lt(0).all(),token.any().logical_not(),\n'
                '            zero(dist),zero(beta),zero(unit),zero(back)}).all().template item<bool>() && same_slots,"non-dummy template");\n',
            ),
            bridge(
                '        auto a=g.linear(features,"linear_no_bias_a",64);\n'
                '        auto one=a[0][0].clone();\n'
                '        need(a.scalar_type()==bf && a.view(at::kShort).eq(one.view(at::kShort)).all().template item<bool>(),\n'
                '             "validated dummy projection not uniform");\n'
                '        constant=std::move(one);\n'
                '    }\n'
                '    dense(constant,{64},g.dev,bf);',
                '        if(uniform_gap){\n'
                '            auto one=a[0][0].clone();\n'
                '            need(a.scalar_type()==bf && a.view(at::kShort).eq(one.view(at::kShort)).all().template item<bool>(),\n'
                '                 "validated dummy projection not uniform");\n'
                '            constant=std::move(one);\n'
                '        }else{\n'
                '            dense(a,{n,n,64},g.dev,bf);\n'
                '            constant=std::move(a);\n'
                '        }\n'
                '    }\n'
                '    if(constant.dim()==1)dense(constant,{64},g.dev,bf);\n'
                '    else dense(constant,{n,n,64},g.dev,bf);\n',
                shared_first_line=True,
            ),
        )
    for rel in ("core/operators/small/b88_aux.hpp", "core/operators/large-medium/b88_aux.hpp"):
        edit(
            rel,
            bridge(
                '    need(at::stack({aa.eq(31).all(),vis.lt(0).all(),token.any().logical_not(),\n'
                '            zero(dist),zero(beta),zero(unit),zero(back)}).all().item<bool>(),"non-dummy template");',
                '    const bool same_slots=aa.eq(aa[0].unsqueeze(0)).all().item<bool>();\n'
                '    need(at::stack({aa.ge(0).all(),aa.lt(32).all(),vis.lt(0).all(),token.any().logical_not(),\n'
                '            zero(dist),zero(beta),zero(unit),zero(back)}).all().item<bool>() && same_slots,"non-dummy template");\n',
            ),
        )

    # 5. Stage multimodal C++ bridge outside core/ (leaving core/units.json & standalone builds untouched)
    bridge_src = (Path(__file__).with_name("multimodal") / "mm_bridge.cpp").read_bytes()
    files["multimodal/mm_bridge.cpp"] = bridge_src

    # 6. Extend generated build_runtime.py to build Python-ABI-independent mm_{small,medium,large}.so
    # using TORCH_LIBRARY (no Python.h, no libtorch_python.so) + -DMM_BRIDGE + -fvisibility=hidden -Wl,-Bsymbolic.
    edit(
        "build_runtime.py",
        (
            '    return exe\n\n\ndef main():',
            '''    return exe


def compile_multimodal(name,paths,out,sdk,headers):
    if name=="frontend":
        return None
    bridge=BASE/"multimodal/mm_bridge.cpp"
    if not bridge.is_file():
        raise FileNotFoundError(f"missing multimodal bridge source: {bridge}")
    cwd=out/("mm_"+name)
    cwd.mkdir()
    for folder in ("lib","include","cu13"):
        (cwd/folder).symlink_to(sdk/folder)
    (cwd/"cuda-headers").symlink_to(headers)
    (cwd/"openssl").mkdir()
    (cwd/"openssl/evp.h").write_bytes(EVP)
    for rel in paths:
        (cwd/Path(rel).name).write_bytes((CORE/rel).read_bytes())
    (cwd/"mm_bridge.cpp").write_bytes(bridge.read_bytes())
    base_cmds=compile_args(name)
    base_cc=base_cmds[0]
    cut=base_cc.index("-c")
    common=[]
    for tok in base_cc[:cut]:
        if tok=="-Werror":
            continue
        common.append(tok)
    common+=["-fPIC","-fvisibility=hidden","-Wno-unused-function",
             "-isystem","include/torch/csrc/api/include",
             "-DMM_BRIDGE","-DMM_FAMILY_"+name.upper()]
    objs=[s for s in SOURCES[name].split() if s not in ("prefix91","input")]+["mm_bridge"]
    env=dict(os.environ,TMPDIR=str(cwd))
    for var in ("CPATH","CPLUS_INCLUDE_PATH","C_INCLUDE_PATH","LIBRARY_PATH"):
        env.pop(var,None)
    so=cwd/f"mm_{name}.so"
    with (cwd/"compiler.log").open("xb") as log:
        for obj in objs:
            extra=["-ffp-contract=off"] if obj=="mm_bridge" else []
            cmd=common+["-c",obj+".cpp","-o",obj+".o"]+extra
            print("mm_"+name,obj+".o",flush=True)
            subprocess.run(cmd,cwd=cwd,check=True,timeout=420,env=env,stdout=log,stderr=subprocess.STDOUT)
        link=["g++","-shared","-fPIC","-Wl,-Bsymbolic",*[s+".o" for s in objs],"lib/libnpyrandom.a",
              "-Llib","-Wl,--allow-shlib-undefined","-ltorch_cpu","-lc10",
              "-Wl,--no-as-needed","-ltorch_cuda","-lc10_cuda","-l:libcublas.so.13",
              "-l:libcudart.so.13","-l:libcuda.so.1","-l:libcrypto.so.3","-ldl","-o",so.name]
        print("mm_"+name,so.name,flush=True)
        subprocess.run(link,cwd=cwd,check=True,timeout=180,env=env,stdout=log,stderr=subprocess.STDOUT)
    return so


def main():''',
        ),
        (
            '    binaries={}\n'
            '    with concurrent.futures.ThreadPoolExecutor(a.jobs) as pool:\n'
            '        jobs={k:pool.submit(compile_one,k,v,out,sdk,headers) for k,v in units().items()}\n'
            '        for k,task in jobs.items():\n'
            '            key="entry" if k=="frontend" else "worker-"+k\n'
            '            shutil.copy2(task.result(),stage/key)\n'
            '            binaries[key]=digest((stage/key).read_bytes())',
            '    binaries={}\n'
            '    mm_exts={}\n'
            '    all_units=units()\n'
            '    with concurrent.futures.ThreadPoolExecutor(a.jobs) as pool:\n'
            '        jobs={k:pool.submit(compile_one,k,v,out,sdk,headers) for k,v in all_units.items()}\n'
            '        mm_jobs={k:pool.submit(compile_multimodal,k,v,out,sdk,headers) for k,v in all_units.items() if k!="frontend"}\n'
            '        for k,task in jobs.items():\n'
            '            key="entry" if k=="frontend" else "worker-"+k\n'
            '            shutil.copy2(task.result(),stage/key)\n'
            '            binaries[key]=digest((stage/key).read_bytes())\n'
            '        for k,task in mm_jobs.items():\n'
            '            so=task.result()\n'
            '            if so is None:\n'
            '                raise RuntimeError(f"multimodal extension build returned None for {k}")\n'
            '            shutil.copy2(so,stage/so.name)\n'
            '            mm_exts[so.name]=digest((stage/so.name).read_bytes())',
        ),
        (
            '    save(stage/"manifest.json",dict(schema=1,',
            '    manifest_payload=dict(schema=1,',
        ),
        (
            '         launcher={rel:digest((stage/rel).read_bytes()) for rel in ENTRY}))',
            '         launcher={rel:digest((stage/rel).read_bytes()) for rel in ENTRY})\n'
            '    if set(mm_exts.keys()) != {"mm_small.so","mm_medium.so","mm_large.so"}:\n'
            '        raise RuntimeError(f"incomplete multimodal extensions: {sorted(mm_exts)}")\n'
            '    manifest_payload["multimodal_extensions"]=mm_exts\n'
            '    save(stage/"manifest.json",manifest_payload)',
        ),
    )
