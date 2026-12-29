"""Cross-build the bundled core for Linux SBSA. No GPU, no model assets."""
from pathlib import Path as P
import os,hashlib,json,subprocess as sp,concurrent.futures as cf,sys,time,struct
base=P.cwd(); root=base/'root';kit=base/'kit/usr/local/cuda-13.0';target=kit/'targets/sbsa-linux'
lib=root/'torch/lib';ti=root/'torch/include'
os.environ.update(LD_LIBRARY_PATH=str(root/'usr/lib/x86_64-linux-gnu'),PATH=str(root/'usr/bin')+':/usr/bin:/bin',TMPDIR=str(base/'tmp'),CUDA_VISIBLE_DEVICES='')
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def arm(p):
    with p.open('rb') as f:b=f.read(20)
    assert b[:6]==b'\x7fELF\x02\x01' and struct.unpack_from('<H',b,18)[0]==183,p
cfg=json.load(open('sources.json'));h=hashlib.sha256()
for f in cfg['CORE_SOURCES']+cfg['CORE_HEADERS']:h.update(f.encode()+b'\0'+P(f).read_bytes())
assert h.hexdigest()==cfg['source_sha256']=='b8547570c10ac81447012f26bb557a59a00ace40235c85e226fe0578acd2615b'
for libname in ['c10','c10_cuda','torch_cpu','torch_cuda','torch']:arm(lib/('lib'+libname+'.so'))
arm(target/'lib/libcudart.so')
assert "'2.12.1+cu130'" in (root/'torch/version.py').read_text()
nv=str(kit/'bin/nvcc');cc=str(root/'usr/bin/aarch64-linux-gnu-g++-11')
sysroot='--sysroot='+str(root)
common=['-O3','-std=c++17','-D_GLIBCXX_USE_CXX11_ABI=1','-DTORCH_EXTENSION_NAME=lifernel_cuda','-DTORCH_API_INCLUDE_EXTENSION_H']+['-I'+str(p) for p in [ti,ti/'torch/csrc/api/include',target/'include',target/'include/cccl',base/'headers']]
gpu=[nv,'-ccbin',cc,'-target-dir','sbsa-linux','-Xcompiler',sysroot,'-Xcompiler','-fPIC','--extended-lambda','--expt-relaxed-constexpr','-D__CUDA_NO_HALF_OPERATORS__','-D__CUDA_NO_HALF_CONVERSIONS__','-D__CUDA_NO_BFLOAT16_CONVERSIONS__','-D__CUDA_NO_HALF2_OPERATORS__']+['-gencode=arch=compute_'+k+',code='+t+'_'+k for k in ('80','90','100','120') for t in (['sm','compute'] if k in ('80','120') else ['sm'])]
host=[cc,sysroot,'-fPIC']
build=base/'obj';build.mkdir(exist_ok=True)
def compile_one(f):
    obj=build/(P(f).name+'.o')
    cmd=(gpu if f.endswith('.cu') else host)+common+['-c',f,'-o',str(obj)]
    log=obj.with_suffix('.log')
    lock=hashlib.sha256(json.dumps([cmd,sha(P('build.py')),h.hexdigest()]).encode()).hexdigest()
    info=obj.with_suffix('.json')
    if obj.is_file() and info.exists() and json.loads(info.read_text()).get('identity')==[lock,sha(obj)]:arm(obj);return str(obj)
    t=time.monotonic()
    with log.open('w') as out:
        res=sp.run(cmd,stdout=out,stderr=sp.STDOUT,timeout=1100)
    print(f,res.returncode,round(time.monotonic()-t,2),flush=True)
    if res.returncode:
        print(log.read_text()[:700],flush=True);raise RuntimeError(f)
    arm(obj)
    info.write_text(json.dumps(dict(identity=[lock,sha(obj)],argv=cmd)))
    return str(obj)
if 'probe' in sys.argv:
    with cf.ThreadPoolExecutor(2) as pool:list(pool.map(compile_one,[cfg['CORE_SOURCES'][0],cfg['CORE_SOURCES'][5]]))
    sys.exit(0)
with cf.ThreadPoolExecutor(3) as pool:obs=list(pool.map(compile_one,cfg['CORE_SOURCES']))
out=P('lifernel_cuda.so')
cmd=host+['-shared','-Wl,-z,defs','-Wl,--as-needed','-Wl,-rpath,$ORIGIN/../../torch/lib:$ORIGIN/../../nvidia/cu13/lib','-Wl,--enable-new-dtags']+obs+['-L'+str(lib),'-L'+str(target/'lib'),'-lc10','-lc10_cuda','-ltorch_cpu','-ltorch_cuda','-ltorch','-lcudart','-o',str(out)]
sp.run(cmd,check=True);arm(out)
print(sha(out),out.stat().st_size)
P('link.json').write_text(json.dumps(dict(argv=cmd,source=h.hexdigest(),core=sha(out),objects={P(f).name:sha(P(f)) for f in obs}),indent=2))
