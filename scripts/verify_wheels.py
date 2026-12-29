"""Offline final-wheel qualification. No imports from wheel, installation or CUDA execution."""
import argparse, base64, collections, configparser, csv, email, hashlib, io, json, re, struct, zipfile
import runpy
from pathlib import Path

_contract = runpy.run_path(str(Path(__file__).with_name("wheel_contract.py")))
MM_EXTENSIONS = _contract["MM_EXTENSIONS"]
BASE_CORES = _contract["BASE_CORES"]
PINNED_ABI_FIELDS = _contract["PINNED_ABI_FIELDS"]

def sha(b): return hashlib.sha256(b).hexdigest()
def elf_sections(b):
    assert b[:6] == b'\x7fELF\x02\x01', 'expected ELF64 little endian'
    start=struct.unpack_from('<Q',b,40)[0]; step,n,idx=struct.unpack_from('<HHH',b,58)
    assert step>=64 and 0<idx<n and start+step*n<=len(b)
    hs=[struct.unpack_from('<IIQQQQIIQQ',b,start+i*step) for i in range(n)]
    st=hs[idx]; names=b[st[4]:st[4]+st[5]]; result={}
    for h in hs:
        assert h[0]<len(names)
        name=names[h[0]:].split(b'\0',1)[0].decode('ascii')
        assert h[1]==8 or h[4]+h[5]<=len(b)
        result[name]=h
    return hs,result

def elf_dynamic_deps(b):
    hs,ss=elf_sections(b)
    deps=[];paths=[]
    if '.dynamic' in ss:
        h=ss['.dynamic']; st=hs[h[6]]; strings=b[st[4]:st[4]+st[5]]
        for off in range(h[4],h[4]+h[5],16):
            tag,val=struct.unpack_from('<qQ',b,off)
            if tag in (1,15,29):
                text=strings[val:].split(b'\0',1)[0].decode()
                (deps if tag==1 else paths).append(text)
    return deps,paths

def audit(w, cpu, *, expected_core=None):
    if not __debug__: raise RuntimeError("Use normal Python without -O")
    report={'wheel':str(w.resolve()),'wheel_sha256':sha(w.read_bytes()),'cpu':cpu,'scope':'STATIC ONLY; no load, op execution, model, quality or performance qualification','warnings':[]}
    with zipfile.ZipFile(w) as z:
        names=z.namelist(); assert len(names)==len(set(names)) and all(not n.startswith('/') and '..' not in Path(n).parts for n in names)
        rec,=[n for n in names if n.endswith('.dist-info/RECORD')]
        rows=list(csv.reader(io.StringIO(z.read(rec).decode()))); assert len(rows)==len(names) and {r[0] for r in rows}==set(names)
        for n,h,size in rows:
            if n==rec: continue
            b=z.read(n); assert int(size)==len(b) and h=='sha256='+base64.urlsafe_b64encode(hashlib.sha256(b).digest()).decode().rstrip('='),n
        dist=rec[:-6]; wh=email.message_from_bytes(z.read(dist+'WHEEL')); meta=email.message_from_bytes(z.read(dist+'METADATA'))
        assert wh['Root-Is-Purelib']=='false'
        tags=wh.get_all('Tag'); assert tags and all(t.endswith('_'+cpu) for t in tags), 'WHEEL platform tag excludes target CPU'
        assert any(w.name.endswith('-'+t+'.whl') for t in tags), 'filename/WHEEL tag mismatch'
        abi=json.loads(z.read('opendde_kernel/native_abi.json')); core=z.read('opendde_kernel/lib/'+'lifernel_cuda.so')
        core_sha=sha(core)
        assert abi.get('cpu_arch','x86_64')==cpu and abi['schema_version']==1 and core_sha==abi['core_sha256'] and core_sha==(expected_core or BASE_CORES[cpu])
        for k,expected in PINNED_ABI_FIELDS.items():
            assert abi.get(k)==expected, f'unexpected native_abi {k}: {abi.get(k)!r}'
        assert struct.unpack_from('<H',core,18)[0]=={'aarch64':183,'x86_64':62}[cpu], 'wrong host ELF machine'
        hs,ss=elf_sections(core)
        deps,paths=elf_dynamic_deps(core)
        assert all('/' not in d for d in deps), 'absolute/path DT_NEEDED'
        if cpu=='aarch64': assert not any('x86-64' in d or 'x86_64' in d for d in deps+paths), 'x86 loader/dependency in ARM object'
        for member in names:
            if re.search(r'\.so(?:\.[0-9.]+)?$',member):
                payload=z.read(member)
                assert payload[:6]==b'\x7fELF\x02\x01' and struct.unpack_from('<H',payload,18)[0]=={'aarch64':183,'x86_64':62}[cpu], 'foreign host ELF: '+member
        assert not any(any(s in p for s in ('/tmp/','/Users/','/home/')) for p in paths), 'build-host RPATH'
        versions=[]
        if '.gnu.version_r' in ss:
            h=ss['.gnu.version_r']; st=hs[h[6]]; strings=core[st[4]:st[4]+st[5]]; p=h[4];end=p+h[5]
            while p<end:
                ver,count,file,aux,nxt=struct.unpack_from('<HHIII',core,p); assert ver==1
                q=p+aux
                for _ in range(count):
                    _,_,_,name,anext=struct.unpack_from('<IHHII',core,q)
                    versions.append(strings[name:].split(b'\0',1)[0].decode());q+=anext
                if not nxt:break
                p+=nxt
        glibc=[tuple(map(int,x.split('_')[1].split('.'))) for x in versions if re.fullmatch(r'GLIBC_[0-9.]+',x)]
        floors=[tuple(map(int,re.search(r'manylinux_(\d+_\d+)_',t)[1].split('_'))) for t in tags if re.search(r'manylinux_(\d+_\d+)_',t)]
        assert not floors or not glibc or max(glibc)<=min(floors), 'GLIBC requirement exceeds wheel tag'
        h=ss['.nv_fatbin']; fat=core[h[4]:h[4]+h[5]]; p=0; counts=collections.Counter();text_count=0;blocks=0
        while p<len(fat):
            magic,ver,head,size=struct.unpack_from('<IHHQ',fat,p);assert magic==0xba55ed50 and ver==1
            end=p+head+size;assert end<=len(fat);q=p+head;blocks+=1
            while q<end:
                kind,ver,head,size=struct.unpack_from('<HHIQ',fat,q);assert kind in (1,2) and head>=32 and q+head+size<=end
                sm=struct.unpack_from('<I',fat,q+28)[0];body=fat[q+head:q+head+size]
                if kind==2:
                    assert body[:6]==b'\x7fELF\x02\x01', 'compressed/unrecognized cubin: needs independent cuobjdump; not proven'
                    assert struct.unpack_from('<H',body,18)[0]==190 and (struct.unpack_from('<I',body,48)[0]>>8)&255==sm
                    _,sects=elf_sections(body);texts=[h for h in sects.values() if h[2]&4 and h[5]]; assert texts; text_count+=len(texts)
                counts[kind,sm]+=1;q+=head+size
            assert q==end
            if end<len(fat):
                alignment=h[8]
                assert alignment>0 and alignment&(alignment-1)==0, 'unknown fatbinary section alignment'
                nxt=((h[4]+end+alignment-1)//alignment)*alignment-h[4]
                assert end<=nxt<=len(fat), 'invalid padding extent'
                assert not any(fat[end:nxt]), 'nonzero unknown fatbinary padding'
                report.setdefault('fatbinary_padding_bytes',[]).append(nxt-end)
                p=nxt
            else:p=end
        arch=lambda x:int(x.split('.')[0])*10+int(x.split('.')[1])
        assert all(counts[2,a]>0 for a in (80,90,100,120)), 'missing required SM cubin'
        assert all(counts[2,arch(x)]>0 for x in abi['gpu_arches'])
        assert all(counts[1,arch(x)]>0 for x in abi.get('ptx_arches',[]))
        reqs=meta.get_all('Requires-Dist') or []
        torch_reqs=[r for r in reqs if re.match(r'torch\b',r) and 'extra ==' not in r]
        assert any('platform_machine' not in r or cpu in r for r in torch_reqs), 'default Torch dependency excludes target CPU'
        report.update(tags=tags,requires_python=meta['Requires-Python'],requires_dist=reqs,native_abi=abi,host_elf_machine=struct.unpack_from('<H',core,18)[0],native_bytes=len(core),needed=deps,runpaths=paths,required_symbol_versions=sorted(set(versions)),fatbinary_blocks=blocks,executable_sections=text_count,objects=[{'kind':k,'sm':s,'count':n} for (k,s),n in sorted(counts.items())],record_entries=len(rows),python_sha256={n:sha(z.read(n)) for n in names if n.endswith('.py')})
        report['warnings']=['PTX-type records counted by header; body not decoded','Torch marker check is conservative syntax screening, not dependency resolution','Host dependencies, libtorch ABI and dynamic loader origin still require target-host validation','No native/driver instruction execution; no device support claim']
    return report


if __name__ == "__main__":
    import runpy
    import subprocess
    import tempfile

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arch", choices=("all", "x86_64", "aarch64"), default="all",
                        help="target architecture to verify (default: all)")
    cli_args = parser.parse_args()

    root = Path(__file__).resolve().parents[1]
    verify_source = runpy.run_path(str(root / "scripts/bundle_workers.py"))["verify_worker_source"]
    packages = root / "wheels"
    index = json.loads((packages / "manifest.json").read_bytes())
    assert set(index) == {"aarch64", "x86_64"}
    selected = index.items() if cli_args.arch == "all" else [(cli_args.arch, index[cli_args.arch])]
    for cpu, entry in selected:
        path = packages / entry["filename"]
        result = audit(path, cpu)
        assert result["wheel_sha256"] == entry["sha256"]
        if cpu == "x86_64":
            assert result["tags"] == ["py3-none-linux_x86_64"]
            bioir = [d for d in result["requires_dist"] if d.startswith("bionemo-ir")]
            assert len(bioir) == 1 and 'extra == "bioir"' in bioir[0]
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp) / "opendde_kernel"
            for source in (root / "src/opendde_kernel").rglob("*.py"):
                if not source.is_file():
                    continue
                copy = base / source.relative_to(root / "src/opendde_kernel")
                copy.parent.mkdir(exist_ok=True, parents=True)
                copy.write_bytes(source.read_bytes())
            if cpu == "aarch64":
                subprocess.run(["git", "apply", str(root / "packaging/arm64/capacity.patch")],
                               cwd=base, check=True)
                (base / "ops/refiner_capacity.py").write_bytes(
                    (root / "packaging/arm64/refiner_capacity.py").read_bytes())
            sources = {p.relative_to(tmp).as_posix(): sha(p.read_bytes()) for p in base.rglob("*.py")}
            core_sources = {k: v for k,v in result["python_sha256"].items() if k.startswith("opendde_kernel/")}
            assert sources == core_sources, sorted(k for k in sources.keys() | core_sources.keys()
                                                    if sources.get(k) != core_sources.get(k))
            with zipfile.ZipFile(path) as archive:
                prefix = "opendde_runtime/"
                inventory = json.loads(archive.read(prefix + "inventory.json"))
                assert archive.read(prefix+"__init__.py") == (root/"src/runtime/portable/ode_portable/launch.py").read_bytes()
                scripts, = (k for k in archive.namelist() if k.endswith(".dist-info/entry_points.txt"))
                ep = configparser.ConfigParser()
                ep.optionxform = str
                ep.read_string(archive.read(scripts).decode("utf-8"))
                assert ep.get("console_scripts", "opendde-kernel").strip() == "opendde_runtime:main"
                assert {n[len(prefix):] for n in archive.namelist() if n.startswith(prefix)} == set(inventory)|{"inventory.json"}
                for name, digest in inventory.items():
                    data = archive.read(prefix + name)
                    assert sha(data) == digest, name
                    if name.startswith(("portable/", "a800/")):
                        assert (root/"src/runtime"/name).read_bytes() == data, name
                assert "portable/ode_portable/multimodal.py" in inventory
                assert inventory["mixed/core.txt"] == sha((root/"experiments/mixed-worker/core.txt").read_bytes())
                raw = prefix+"mixed/raw"
                binary = archive.read(raw)
                assert inventory["mixed/raw"] == entry["adapter_sha256"]
                assert binary[:6] == b"\x7fELF\x02\x01"
                assert int.from_bytes(binary[18:20], "little") == {"x86_64":62, "aarch64":183}[cpu]
                assert (archive.getinfo(raw).external_attr >> 16) & 0o111
                deps, _ = elf_dynamic_deps(binary)
                assert "libtorch_cuda.so" in deps and not any("libpython" in d or "libtorch_python" in d for d in deps)
                targets = {n.split("/")[0] for n in inventory if n.startswith("native-")}
                assert targets == {f"native-{cpu}-sm{sm}" for sm in (80,90,100,120)}
                for target in targets:
                    sm = int(target.split("-sm")[1])
                    spec = json.loads(archive.read(prefix+target+"/manifest.json"))
                    assert (spec["host"], spec["target_sm"], spec["capacity_policy"]) == (cpu, sm, "cuda-allocator-v1")
                    verify_source(spec)
                    assert len(spec["binaries"]) == 4 and len(spec["assets"]) == 73
                    for key,digest in spec["binaries"].items():
                        member = prefix+target+"/"+key
                        data = archive.read(member)
                        assert sha(data)==digest and data[:6]==b"\x7fELF\x02\x01"
                        assert int.from_bytes(data[18:20],"little")=={"x86_64":62,"aarch64":183}[cpu]
                        assert (archive.getinfo(member).external_attr >> 16) & 0o111 == 0o111
                    mm_exts = spec.get("multimodal_extensions")
                    assert isinstance(mm_exts, dict) and set(mm_exts.keys()) == set(MM_EXTENSIONS), (target, mm_exts)
                    for key in MM_EXTENSIONS:
                        digest = mm_exts[key]
                        member = prefix+target+"/"+key
                        data = archive.read(member)
                        assert sha(data)==digest and inventory[target+"/"+key]==digest
                        assert data[:6]==b"\x7fELF\x02\x01"
                        assert int.from_bytes(data[18:20],"little")=={"x86_64":62,"aarch64":183}[cpu]
                        ext_deps, ext_rpaths = elf_dynamic_deps(data)
                        assert not any("libtorch_python" in d or "libpython" in d for d in ext_deps), (member, ext_deps)
                        assert not any(any(s in p for s in ('/tmp/','/Users/','/home/')) for p in ext_rpaths), (member, ext_rpaths)
                    for key,digest in spec["assets"].items():
                        assert inventory[target+"/assets/"+key] == digest
                        if key.endswith(".cubin"):
                            assert sha((root/"src/runtime/portable/native/images"/str(sm)/key).read_bytes())==digest
        print(cpu, result["record_entries"], result["wheel_sha256"], result["objects"])
