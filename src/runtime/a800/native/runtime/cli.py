"""One fresh OpenDDE v2 job. Keep model setup, every seed and output in one worker."""
from __future__ import annotations

import argparse
import importlib.metadata
import math
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import time

from . import device
from .request import Request, require, require_opendde, sha

CHECKPOINT = "7befb64c6007abc3c76bad105e9bb9ab44130eab937e82b85d4f65d4662fe492"


def verify(runtime):
    manifest = runtime/"manifest.json"
    payload = json.loads(manifest.read_bytes())
    binaries = payload["binaries"]
    require(payload["schema"] == 1 and set(binaries)=={
        "entry","worker-small","worker-medium","worker-large"}, "invalid runtime inventory")
    launch = payload["launcher"]
    require(set(launch)=={"opendde-kernel","predict.py","install.py","runtime/__init__.py","runtime/request.py",
                          "runtime/device.py","runtime/cli.py","runtime/adapter_fallback.py",
                          "runtime/bootstrap.py","fallback/opendde_kernel-1.1.0rc2-1sba1b9f28f6-py3-none-manylinux_2_34_x86_64.whl"}, "wrong launcher inventory")
    for name, expected in launch.items():
        installed=runtime/name
        current=Path(__file__).resolve().parents[1]/name
        require(installed.resolve()==installed and sha(installed)==expected and
                (current==installed or sha(current)==expected),f"launcher integrity failure: {name}")
    for root, members in [(runtime,binaries),(runtime/"assets",payload["assets"])]:
        if root!=runtime:
            require({p.name for p in root.iterdir()}==set(members),"unexpected runtime assets")
        for key, checksum in members.items():
            path = root/key
            if root == runtime:
                require(os.access(path, os.X_OK), f"missing execute permission: {key}")
            require(path.resolve()==path and path.parent==root and path.is_file() and
                    sha(path)==checksum, f"runtime integrity failure: {key}")
    return sha(manifest)


def command375(argv):
    """Single-GPU subset of the original opendde-kernel prediction interface."""
    launch=argparse.ArgumentParser(prog="opendde-kernel",allow_abbrev=False,
        usage="%(prog)s [--devices 0] [--attn-compression] [--early-stop] -- pred -i JOB -o OUT [options]",
        description="Single GPU OpenDDE v2. Default: 10 cycles and full attention. Use -- pred --help for inputs.")
    launch.add_argument("--devices",default="0",metavar="GPU")
    launch.add_argument("--attn-compression",action="store_true",help="experimental head selection before the final cycle")
    launch.add_argument("--early-stop",action="store_true",help="experimental convergence check, 5 to 10 cycles per seed")
    i=argv.index("--") if "--" in argv else len(argv)
    args=launch.parse_args(argv[:i])
    if not args.devices.isdecimal() or argv[i:i+2]!=["--","pred"]:
        launch.error("expected one GPU and -- pred. Use the original wheel separately for multi-GPU inference.")
    pred=argparse.ArgumentParser(prog="opendde-kernel -- pred",allow_abbrev=False)
    pred.add_argument("-i","--input",required=True)
    pred.add_argument("-o","--output")
    pred.add_argument("--seeds")
    pred.add_argument("--root")
    pred.add_argument("--checkpoint",help="default $OPENDDE_ROOT_DIR/checkpoint/opendde_v2.pt")
    pred.add_argument("--plan",action="store_true")
    pred.add_argument("-n","--model_name",choices=["opendde_v2"])
    for key,value in (("step","25"),("cycle","10"),("sample","5"),("dtype","bf16"),
                      ("use_msa","true"),("use_template","false"),("use_rna_msa","false")):
        pred.add_argument("--"+key,choices=[value])
    job=pred.parse_args(argv[i+2:])
    checkpoint=job.checkpoint
    if not job.plan:
        if not checkpoint and os.environ.get("OPENDDE_ROOT_DIR"):
            checkpoint=str(Path(os.environ["OPENDDE_ROOT_DIR"])/"checkpoint/opendde_v2.pt")
        if not checkpoint or not job.output:
            pred.error("provide -o and either --checkpoint or OPENDDE_ROOT_DIR")
    out=["--device",args.devices,"--input",job.input]
    for k,v in (("--checkpoint",checkpoint),("--root",job.root),("--output",job.output),("--seeds",job.seeds)):
        if v is not None:out.extend([k,v])
    if job.plan:out.append("--plan")
    if args.attn_compression:out.append("--attn-compression")
    if args.early_stop:out.append("--early-stop")
    return out

def schedule375(find, n, choice):
    if not choice:
        require(not find("OPTIONS375") and not find("DRIFT375"),"unexpected optimization")
        return [10,10]
    result=find("OPTIONS375")
    require(len(result)==1 and len(result[0])==6,"missing options coverage")
    selected,a,b,heads,short,final=map(int,result[0])
    require(selected==choice and 5<=a<=10 and 5<=b<=10,"option mismatch")
    logs=find("DRIFT375")
    require(len(logs)==a+b,"missing drifts")
    for ordinal,steps,offset in ((1,a,0),(2,b,a)):
        cap=10
        last=False
        for k,row in enumerate(logs[offset:offset+steps],1):
            require(len(row)==5 and row[:2]==[str(ordinal),str(k)],"drift order")
            s,z=map(float,row[2:4])
            require(all(math.isfinite(t) and t>=0 for t in (s,z)),"bad drift")
            if k<3 or not choice&2:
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
        # The compact worker keeps BF16 projections, including on short passes.
        require(not find("PRECISION207") and
                find("JOINT117")==[["off",str(n),str(k),*(["0"]*11)]] and
                find("FEED287")==[[str(n),"0","0"]],"incorrect compact projection coverage")
        return [a,b]
    p=(n*n+524287)//524288
    counts=[n,k,k,k,k,k,k*p,240,k*(2+3*p),k*(4+p),48*12288*516+256,((516*n*n+255)//256)*256,2]
    require(find("PRECISION207")==[["5","10","0","0","0"]] and
            find("JOINT117")==[["five",*map(str,counts)]] and
            find("FEED287")==[[str(n),str(k),str((a+b)*47)]],"incorrect projection coverage")
    return [a,b]

def native_report(text, req, choice=0):
    lines = [line.split() for line in text.splitlines() if line.strip()]
    def find(label):
        return [row[1:] for row in lines if row[0]==label]
    require(lines and lines[-1]==["CLOSED","run"] and find("WEIGHTS")==[["4483","93","342"]],
            "missing completion or checkpoint inventory")
    route = find("ROUTE")
    require(len(route)==2 and all(x==route[0] for x in route) and route[0][0] in {"small","medium","large"}
            and f"N={req.n}" in route[0] and f"seeds={req.seed_text}" in route[0], "wrong native route")
    depths=schedule375(find,req.n,choice)
    blocks=str(sum(depths)*48)
    require(len(find("DEVICE"))==1 and find("DEVICE")[0][0]==str(depths[1]) and
            find("DEVICE")[0][4]==blocks, "missing full-depth execution")
    for field in ("START","END","OUTPUT","ORDER","MSA","REFINER","GRAPH"):
        require(len(find(field))==2, f"wrong number of {field} records")
    family = route[0][0]
    if family=="small":
        require(len(find("COMPACT22"))==1 and find("COMPACT22")[0][:2]==[blocks,"858488832"], "compact coverage")
    if family in {"small","medium","large"}:
        counts=find("RANGE23")
        require(len(counts)==1 and len(counts[0])==6 and counts[0][:4]==[str(req.n),blocks,blocks,blocks]
                and all(re.fullmatch("[0-9a-f]{64}",v) for v in counts[0][4:]), "native attention coverage")
    forbidden={"H44","AUX57","R36","OBS","LOOP"}
    require(not any(x[0].split("=")[0] in forbidden for x in lines),"unexpected diagnostic branch")
    draws = []
    for i, seed in enumerate(map(str, req.seeds)):
        start, end, order = (find(k)[i] for k in ("START","END","ORDER"))
        require(start[:2]==[seed,str(req.n)] and end[0]==seed and
                all(re.fullmatch("[0-9a-f]{64}",x[-1]) for x in (start,end)), "seed or geometry")
        require(find("MSA")[i][0]==str(depths[i]) and find("OUTPUT")[i]==[seed,"5","5","5"] and
                order[:2]==[seed,str(depths[i])] and sorted(map(int,order[2:]))==list(range(5)), "sample inventory")
        draws.append(list(map(int,order[2:])))
    require(len({row[-1] for row in find("START")+find("END")})==4, "missing RNG advance")
    return dict(family=family,effective_cycles=depths,early_stop_triggered=min(depths)<10,
                attention_heads_executed=(int(find("OPTIONS375")[0][3]) if choice&1 else sum(depths)*1536),
                worker_lines=text.splitlines(), draw_to_rank=draws)


def check_files(req, predictions, selected):
    require(predictions.is_dir() and not predictions.is_symlink(),"missing predictions")
    found = set()
    for f in predictions.rglob("*"):
        require(not f.is_symlink(), "linked output")
        if f.is_dir():
            continue
        require(f.is_file() and f.stat().st_size>0,"empty output")
        name=f.relative_to(predictions).as_posix()
        if selected in ("torch","kernel_adapter") and name==".opendde_preprocessed/jobs_rank0.json":
            continue
        if f.name.startswith(req.name + "_summary_confidence_sample_") and f.suffix == ".json":
            score=json.loads(f.read_bytes())["ranking_score"]
            require(type(score) in (float,int) and math.isfinite(score),"nonfinite ranking score")
        found.add(name)
    require(req.outputs()==found,"unexpected prediction file inventory")
    return len(found)


def torch_reference(req, ck, dest, env, cpu):
    # Use the same interpreter as the launcher, without importing Torch in the parent.
    require(sha(ck)==CHECKPOINT,"incorrect OpenDDE v2 checkpoint")
    # opendde can auto-activate an installed extension even when both triangle
    # settings are torch. Keep the comparison independent of those plugins.
    env={k:v for k,v in env.items() if not k.startswith(("OPEN_DDE_KERNEL","OPENDDE_KERNEL","OPENDDE_RESEARCH"))}
    env["OPENDDE_KERNEL"]="0"
    with tempfile.TemporaryDirectory(prefix="opendde-") as temp:
        job = Path(temp)/"input.json"
        job.write_text(json.dumps([req.stock],allow_nan=False))
        # The reference subprocess must see the same validated distribution.
        command = [sys.executable,"-B","-c",
                   "import sys; from importlib.metadata import version; "
                   "version('opendde') == sys.argv.pop(1) or sys.exit('OpenDDE version changed'); "
                   "from runner.cli import opendde_cli; opendde_cli()",
                   require_opendde(), "pred","-i",str(job),"-o",str(dest),"-n","opendde_v2",
                   "--device","cpu" if cpu else "cuda",
                   "--dtype","fp32" if cpu else "bf16","--step","25","--cycle","10","--sample","5",
                   "--seeds",req.seed_text,"--use_msa","true","--use_template","false",
                   "--use_rna_msa","false","--trimul_kernel","torch","--triatt_kernel","torch",
                   "--load_checkpoint_path",str(ck)]
        subprocess.run(command,env=env,check=True)


def invoke(args, started, status):
    require(args.backend in ("auto","native","torch"),"unknown backend")
    runtime = args.runtime.resolve(strict=True)
    req = Request.read(args.input,args.root,args.seeds)
    choice=int(getattr(args,"attn_compression",False))+2*int(getattr(args,"early_stop",False))
    require(os.environ.get("ODE_OPTIONS375")== (str(choice) if _pending227 and choice else None),
            "use the command flags for attention compression and early stopping")
    if choice:
        require(args.backend!="torch" and args.device!="cpu" and req.n>4 and req.n*req.n<=2**21,
                "experimental options require a supported native GPU geometry")
        require(os.environ.get("ODE_JOINT117","all5")=="all5","incompatible precision override")
    status.update(requested=args.backend,n=req.n,seeds=req.seeds,inputs=req.hashes,
                  cycles=10,steps=25,samples=5,full_width=not(choice&1),early_stop=bool(choice&2),
                  compression=bool(choice&1),plan_only=args.plan,selected=None,completed=False)
    reason = "explicit reference" if args.backend=="torch" else None
    require(all(k not in os.environ for k in ("RANK","WORLD_SIZE","LOCAL_RANK","LOCAL_WORLD_SIZE")),
            "single-process command; do not launch with torchrun")
    status.update(runtime_sha256=verify(runtime),quality="not evaluated",finite_check="not evaluated")
    if not args.plan:
        require(args.output is not None and args.checkpoint is not None,"need --output and --checkpoint")
        ck = args.checkpoint.resolve(strict=True)
        require(ck.is_file(), "missing OpenDDE v2 checkpoint")
        if _pending227: early_site=Path(importlib.metadata.distribution("torch").locate_file("torch")).resolve()
        cpu = args.device=="cpu"
        if cpu:
            reason = "CPU reference requested"
            uuid = ""
            status["device"] = {"type":"cpu","dtype":"fp32"}
        else:
            require(args.device.isdecimal(),"--device expects cpu or a visible CUDA ordinal")
            uuid, info = (_pending227.query(args,runtime,status) if _pending227 else device.query(int(args.device)))
            status["device"] = info
            if not reason and not device.supports(info):
                reason = "unsupported native device capabilities"
        env = dict(os.environ,CUDA_VISIBLE_DEVICES=uuid,OMP_NUM_THREADS="4",
                   MKL_NUM_THREADS="4",OPENBLAS_NUM_THREADS="4",LD_BIND_NOW="1")
        # Prefer the libraries belonging to the current interpreter. The runtime
        # image may also supply these paths explicitly, including a mounted driver.
        paths=[]
        if not reason:
            try:
                site=early_site if _pending227 else Path(importlib.metadata.distribution("torch").locate_file("torch")).resolve()
                paths.extend([str(site/"lib"),str(site.parent/"nvidia/cu13/lib")])
            except importlib.metadata.PackageNotFoundError:
                pass
            env["LD_LIBRARY_PATH"]=":".join(paths+[x for x in env.get("LD_LIBRARY_PATH","").split(":") if x])
        dest = args.output.resolve()/"predictions"
        status["checkpoint_sha256_expected"] = CHECKPOINT
    else:
        uuid, ck, dest, env = "CPU","-", "-",dict(os.environ,CUDA_VISIBLE_DEVICES="")
    if not reason:
        env.setdefault("ODE_JOINT117","all5")
        if choice:env["ODE_OPTIONS375"]=str(choice)
        cmd = req.command(runtime,ck,uuid,dest,"plan" if args.plan else "run")
        worker_start = _pending227.trace["fork_ns"] if _pending227 else time.monotonic_ns()
        p = _pending227.dispatch(cmd,env) if _pending227 else subprocess.run(cmd,env=env,text=True,stdout=subprocess.PIPE,stderr=subprocess.PIPE)
        status.update(worker_ns=time.monotonic_ns()-worker_start,worker_exit=p.returncode)
        sys.stderr.write(p.stderr)
        sys.stderr.write(p.stdout)
        if p.returncode == 78 and p.stderr.startswith("UNSUPPORTED ") and not p.stdout.strip():
            reason = p.stderr.strip()
            require(not choice,reason)
            if args.backend=="auto" and args.plan:
                status.update(selected="kernel_adapter", reason=reason,
                              conditional_on="native SM80 device with installed dependencies")
                reason=None
            elif args.backend=="auto":
                from .adapter_fallback import run_if_eligible
                with tempfile.TemporaryDirectory(prefix="adapter-input-") as temp:
                    job = Path(temp)/"input.json"
                    job.write_text(json.dumps([req.stock],allow_nan=False))
                    result = run_if_eligible(requested=args.backend, device=info,
                        native_device_supported=device.supports(info), stage="native_admission",
                        worker_code=p.returncode, worker_stdout=p.stdout, worker_stderr=p.stderr,
                        runtime=runtime, job=job, checkpoint=ck, output=dest, env=env,
                        seeds=req.seeds, private_parent=temp)
                if result is not None:
                    status.update(selected="kernel_adapter", reason=reason, adapter=result)
                    reason=None
        else:
            require(p.returncode==0,f"native worker failed ({p.returncode}); no retry")
            if args.plan:
                parts=p.stdout.splitlines()
                require(len(parts)==3 and parts[-1].startswith("ROUTE ") and f" N={req.n} " in parts[-1]
                        and parts[-1].endswith("seeds="+req.seed_text),"unexpected input plan")
                for i,seed in enumerate(req.seeds):
                    m=re.fullmatch(f"PLAN {seed} depth=([0-9]+) sampled=([0-9]+) fields=118",parts[i])
                    require(m and 1<=int(m[1])<=16384 and int(m[2])==min(1280,int(m[1])),"MSA input plan")
                status["details"]=p.stdout.splitlines()
            else:
                status.update(native_report(p.stdout,req,choice))
            status["selected"]="native"
    if reason:
        require(not choice and args.backend!="native",reason)
        if not args.plan:
            require(not dest.exists(), "partial output before fallback")
        status.update(selected="torch",reason=reason)
        print("OpenDDE Kernel | torch | "+reason,file=sys.stderr,flush=True)
        if not args.plan:
            status["torch_requested"] = dict(OPENDDE_KERNEL="0",triatt_kernel="torch",trimul_kernel="torch")
            torch_reference(req,ck,dest,env,cpu)
    if not args.plan:
        status["output_files"] = check_files(req,dest,status["selected"])
        status["completed"] = True
    status["setup_to_check_ns"] = time.monotonic_ns()-started


def main(argv=None):
    start = _pending227.trace["bootstrap_ns"] if _pending227 else time.monotonic_ns()
    argv=list(sys.argv[1:] if argv is None else argv)
    if Path(sys.argv[0]).name=="opendde-kernel" or "--devices" in argv or "--" in argv:
        argv=command375(argv)
    parser = argparse.ArgumentParser(description=__doc__,allow_abbrev=False)
    parser.add_argument("--attn-compression",action="store_true",help="experimental head selection")
    parser.add_argument("--early-stop",action="store_true",help="experimental adaptive cycles")
    parser.add_argument("-i","--input",type=Path,required=True)
    parser.add_argument("-o","--output",type=Path,help="new run directory")
    parser.add_argument("--root",type=Path,help="immutable input root (default JSON parent)")
    parser.add_argument("--checkpoint",type=Path)
    parser.add_argument("--seeds",help="two comma-separated seeds (overrides modelSeeds)")
    parser.add_argument("--plan",action="store_true",help="CPU input plan only, no execution")
    parser.add_argument("--device",default="0",help="logical CUDA ordinal or cpu for FP32 Torch")
    parser.add_argument("--backend",choices=["auto","native","torch"],default="auto")
    parser.add_argument("--runtime",type=Path,default=Path(__file__).resolve().parents[1])
    args=parser.parse_args(argv)
    state={}
    try:
        execute(args,start,state)
    except (OSError,RuntimeError,ValueError,KeyError,IndexError,subprocess.SubprocessError):
        print(json.dumps(state,sort_keys=True,allow_nan=False))
        return 1
    print(json.dumps(state,sort_keys=True,allow_nan=False))
    return 0


def execute(args,start=None,state=None):
    if start is None:
        start=time.monotonic_ns()
    if state is None:
        state={}
    receipt = None
    try:
        if not args.plan and args.output:
            args.output.mkdir(parents=True,exist_ok=False)
            receipt=args.output/"run.json"
        invoke(args,start,state)
    except Exception as exc:
        state.update(error=str(exc),completed=False)
        if receipt:
            try:
                with receipt.open("x") as out:
                    out.write(json.dumps(state,sort_keys=True,allow_nan=False)+"\n")
            except OSError as err:
                if hasattr(exc,"add_note"):
                    exc.add_note(f"recording failure: {err}")
        raise
    text = json.dumps(state,sort_keys=True,allow_nan=False)
    if receipt:
        with receipt.open("x") as out:
            out.write(text+"\n")
    return json.loads(text)


# Opt-in split bootstrap; only the externally pinned Linux supervisor can
# negotiate it. No placement or support decision based on the loader hint.
_pending227 = None


class Cold227:
    def __init__(self, fd, pid, family, path, pin, boot_ns, fork_ns):
        import socket
        self.fd = socket.socket(fileno=int(fd))
        self.fd.set_inheritable(False)
        self.pid = int(pid)
        self.family = family
        self.path = path
        self.pin = pin
        self.trace = dict(bootstrap_ns=int(boot_ns),fork_ns=int(fork_ns),
                          cli_ready_ns=time.monotonic_ns())
        self.sent = False
        self.probed = False
        self.exitcode = None

    def finish(self):
        if self.exitcode is None:
            self.fd.close()
            _, status = os.waitpid(self.pid, 0)
            self.trace["reaped_ns"]=time.monotonic_ns()
            self.exitcode = os.waitstatus_to_exitcode(status)
        return self.exitcode

    def cancel(self):
        if self.exitcode is not None:
            return
        try:
            if not self.sent:
                self.sent = True
                self.fd.sendall(b"cancel\0")
        finally:
            code = self.finish()
        require(code == 0, "cold227 abnormal cancellation")

    def query(self, args, runtime, status):
        require(not self.probed and self.family in {"small","medium","large"} and
                not args.plan and args.backend in {"auto","native"} and args.device=="0" and
                status["runtime_sha256"]==self.pin, "cold227 request profile")
        identity = Path("/proc")/str(self.pid)
        expect = runtime/("worker-"+self.family)
        self.trace["await_probe_ns"]=time.monotonic_ns()
        # The child can still be between fork and exec. Read the probe first.
        with self.fd.makefile("rb") as r:
            row = r.readline(256)
        require(row.endswith(b"\n") and len(row)<256, "cold227 missing probe")
        parts = row.decode("ascii").split()
        require(len(parts)==11 and parts[:2]==["PROBE227",self.family] and
                re.fullmatch(r"GPU-[0-9a-f]{8}-(?:[0-9a-f]{4}-){3}[0-9a-f]{12}",parts[2])
                and parts[2]==os.environ.get("CUDA_VISIBLE_DEVICES") and
                all(x.isdecimal() for x in parts[3:]), "cold227 invalid device")
        require((identity/"exe").resolve(strict=True)==expect and
                re.search(r"^PPid:\s*"+str(os.getpid())+r"$",(identity/"status").read_text(),re.M)
                and (identity/"cmdline").read_bytes()==os.fsencode(expect)+b"\0--cold227\0",
                "cold227 child identity")
        info=dict(zip(("capacity","major","minor","sm_count","warp","shared"),map(int,parts[3:9])))
        self.trace.update(driver_start_ns=int(parts[9]),driver_end_ns=int(parts[10]),
                          read_ns=time.monotonic_ns())
        require(0<self.trace["bootstrap_ns"]<=self.trace["fork_ns"]<=int(parts[9])<=
                int(parts[10])<=self.trace["read_ns"], "cold227 clocks")
        self.probed=True
        status["cold227"] = {"family_hint": self.family,"probe":"worker","uuid":parts[2],
                             "monotonic":self.trace}
        if not device.supports(info):
            self.cancel()
        return parts[2],info

    def dispatch(self, cmd, env):
        import socket
        require(self.probed and not self.sent and self.exitcode is None and
                len(cmd)==14 and cmd[8]=="run" and cmd[10]==env["CUDA_VISIBLE_DEVICES"]
                and env["LD_LIBRARY_PATH"]==self.path, "cold227 environment")
        # Same pure C++ depth/shape admission as entry's usual run, before go.
        p=subprocess.run([cmd[0],"--admit227",*cmd[1:]],env=env,text=True,
                         stdout=subprocess.PIPE,stderr=subprocess.PIPE)
        if p.returncode:
            self.cancel()
            return p
        require(p.stdout.startswith("ROUTE "+self.family+" ") and
                p.stdout.count("\n")==1, "cold227 admission/hint mismatch")
        parts=list(map(os.fsencode,cmd[1:]))
        require(all(len(v)<=65535 and b"\0" not in v for v in parts),"cold227 frame")
        self.sent=True
        self.trace["commit_ns"]=time.monotonic_ns()
        self.fd.sendall(b"run\0"+b"\0".join(parts)+b"\0")
        self.fd.shutdown(socket.SHUT_WR)
        with self.fd.makefile("rb") as r:
            output=r.read()
        code=self.finish()
        # Include the committed first ROUTE even for child code 78: no retry.
        return subprocess.CompletedProcess(cmd,code,p.stdout+output.decode(),p.stderr)


def cold227(argv):
    global _pending227
    with_session=Cold227(*argv[:7])
    _pending227=with_session
    try:
        return main(argv[7:])
    finally:
        _pending227=None
        if with_session.exitcode is None:
            if sys.exc_info()[0] is not None:
                try:
                    with_session.cancel()
                except Exception as secondary:
                    print("cold227 cleanup:",secondary,file=sys.stderr)
            else:
                with_session.cancel()
