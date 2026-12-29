from pathlib import Path as P
import json,subprocess as sp,concurrent.futures as cf,hashlib,zipfile,io,tarfile,os
def sha(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for b in iter(lambda:f.read(4<<20),b''):h.update(b)
 return h.hexdigest()
def run(*args):sp.run(args,check=True)
for d in ['dl','root','kit','tmp','headers']:P(d).mkdir(exist_ok=True)
config=json.loads(P('locked.json').read_text()); hdr=json.loads(P('headers.json').read_text())
def fetch(t):
 k,(url,h,size)=t
 f=P('dl')/k
 if not f.exists() or sha(f)!=h:
  run('curl','--retry','2','--connect-timeout','12','--max-time','520','-fsSL',url,'-o',str(f))
 assert sha(f)==h and (size==0 or size==f.stat().st_size),(k,h,f.stat().st_size)
 print(k,f.stat().st_size,flush=True)
 return f
def prepare(t):
 k=t[0]
 f=fetch(t)
 if k=='torch.whl':
  with zipfile.ZipFile(f) as z:
   for n in z.namelist():
    if n.startswith(('torch/include/','torch/lib/','torch/version.py')):z.extract(n,'root')
 elif k.endswith('.conda'):
  with zipfile.ZipFile(f) as z:
   pkg,=[n for n in z.namelist() if n.startswith('pkg-') and n.endswith('.tar.zst')]
   with tarfile.open(fileobj=io.BytesIO(sp.check_output(['zstd','-d','-q','-c'],input=z.read(pkg)))) as tf:
    for i in tf:
     if i.isfile() and '/include/' in '/'+i.name and i.name.endswith(('.h','.hpp','.cuh')):
      n=('/'+i.name).split('/include/',1)[1]; assert '..' not in n and not n.startswith('/')
      p=P('headers')/n;p.parent.mkdir(parents=True,exist_ok=True);p.write_bytes(tf.extractfile(i).read())
 else:run('dpkg-deb','-x',str(f),'kit' if k.endswith('13-0') else 'root')
torch={'torch.whl':['https://download-r2.pytorch.org/whl/cu130/torch-2.12.1%2Bcu130-cp313-cp313-manylinux_2_28_aarch64.whl','2a2bb858316615b90b14ff27d0c732d5af85d066f5ee7bf81fad2c9215839be7',0]}
with cf.ThreadPoolExecutor(5) as pool:
 results={k:pool.submit(prepare,(k,v)) for k,v in {**torch,**config,**hdr}.items()}
 for k,r in results.items():
  if r.exception():print('FAILED',k,r.exception(),flush=True)
assert all(not r.exception() for r in results.values())
print('READY',flush=True)
