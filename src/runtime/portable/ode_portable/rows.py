"""Explicit, bounded-memory CP. Never used to retry a failed native job."""
from __future__ import annotations

import importlib.metadata as md
import json
import os
from pathlib import Path
import platform
import socket
import sys
import tempfile
import time

from a800.native.runtime import adapter_fallback as pinned
from a800.native.runtime import device
from a800.native.runtime.cli import CHECKPOINT, check_files
from a800.native.runtime.request import require, sha
from . import parallel


def records(log, tag):
    return [json.loads(line[len(tag)+1:]) for line in log.splitlines() if line.startswith(tag+"=")]


class RankErrors:
    """Watch only the fresh rank logs owned by this launcher.

    NCCL group destruction can block *after* the consumer logs a complete
    traceback. Let parallel._launch run its normal owned-process cleanup
    instead of waiting for another rank's collective watchdog.
    """
    def __init__(self, out, world):
        self.files = [out / f"rank{i}.log" for i in range(world)]
        self.offsets = [0] * world
        self.next_poll = 0

    def __call__(self):
        now = time.monotonic()
        if now < self.next_poll:
            return
        self.next_poll = now + 0.5
        errors = (b"torch.OutOfMemoryError: CUDA out of memory.",
                  b"torch.cuda.OutOfMemoryError: CUDA out of memory.")
        for rank, path in enumerate(self.files):
            with path.open("rb") as log:
                log.seek(self.offsets[rank])
                while True:
                    line = log.readline(65536)
                    if not line.endswith(b"\n") and len(line) < 65536:
                        break
                    self.offsets[rank] = log.tell()
                    if line.startswith(errors):
                        raise RuntimeError(f"rank {rank} CUDA out of memory, see {path}")
                    if line.startswith(b"BlockingIOError: [Errno 11]"):
                        raise RuntimeError(f"rank {rank} worker resource exhaustion, see {path}")
                    if b" ERROR runner.inference:" in line and b"] failed: " in line:
                        raise RuntimeError(f"rank {rank} prediction failed, see {path}")


def validate_rank(log, rank, world):
    active = [r for r in records(log, "OPENDDE_KERNEL_INTEGRATION") if r["status"]=="selected"]
    require(active == [dict(status="selected", cp=world, profile="source-rows-v1",
                            backend="opendde_kernel")], "expected source-row CP")
    work = records(log, "OPENDDE_KERNEL_CP_WORK_SHARING")
    calls = records(log, "OPENDDE_KERNEL_CP_SAMPLE_SHARD")
    engine = records(log, "OPENDDE_KERNEL_CP_DIFFUSION_MEMBER")
    require(len(work)==len(calls)==2, "missing two complete seed receipts")
    for w,c in zip(work,calls):
        require(w["msa"]["row_owned_block_calls"]==40 and
                w["transition"]["scope"]=="owned_valid_BF16_transition_original_LN_existing_single_card_member",
                "missing full-depth row-owned trunk")
        require(c["rank"]==rank and c["size"]==world and
                c["calls"]==c["query_sharded_calls"]==25 and
                c["global_samples"]==c["local_samples"]==125 and
                c["replica_input_broadcasts"]==50 and c["replica_output_broadcasts"]==26 and
                min(c["query_attention_calls"], c["query_output_gather_bytes"])>0,
                "incomplete CP trajectory or unintended sample partition")
    require(engine and all(e["status"]["active"]=="source-row-owned" and
                           e["status"]["fallbacks"]==0 for e in engine), "wrong diffusion provider")
    return dict(rank=rank, trajectories=calls, work=work, diffusion=engine[-1])


def plan(wheel, count, target=None):
    require(count in (2,4), "--cp-low-memory supports two or four GPUs only")
    require(target in (None,80), "--cp-low-memory requires SM80")
    require(wheel.is_file() and not wheel.is_symlink() and wheel.stat().st_size < 64 << 20
            and sha(wheel)==pinned.WHEEL_SHA256,
            f"--cp-low-memory requires the original local {pinned.WHEEL_NAME}, SHA256 {pinned.WHEEL_SHA256}")
    return wheel.resolve(strict=True)


def run(wheel,args,req,begin):
    count=len(args.ordinals)
    require(platform.system()=="Linux" and platform.machine()=="x86_64" and
            sys.implementation.name=="cpython" and sys.version_info[:2]==(3,13),
            "--cp-low-memory requires Linux x86_64 CPython 3.13")
    from .native_dispatch import host_compatible
    require(host_compatible() and md.version("opendde")=="2.0.0" and md.version("triton")=="3.7.1",
            "row-CP requires OpenDDE 2.0.0, matching PyTorch CUDA 13 and Triton 3.7.1")
    require(not any(k.startswith(("LIFERNEL_", "FOLDCP_","OPENDDE_KERNEL", "ODE_", "OPENDDE_TRUNK_CACHE")) for k in os.environ
                    if k not in ("OPENDDE_KERNEL_AUTO_BUILD","OPENDDE_KERNEL_CACHE_DIR")),
            "remove incompatible backend, CP and precision overrides for --cp-low-memory")
    ck=args.checkpoint.resolve(strict=True)
    require(sha(ck)==CHECKPOINT,"incorrect OpenDDE v2 checkpoint")
    ids=[]
    for index in args.ordinals:
        uuid,props=device.query(index)
        require(uuid not in ids and device.supports(props),"row-CP needs distinct SM80 80GB devices")
        ids.append(uuid)
    out=args.output.absolute()
    out.mkdir(exist_ok=False,parents=True)
    result=dict(completed=False, selected="source-rows-v1", context_parallel=count,
                seed_parallel=1, seeds=req.seeds, n=req.n, inputs=req.hashes,
                devices=list(args.ordinals), sm=80, cycles=10, samples=5, steps=25,
                early_stop=False, compression=False, full_width=True, checkpoint_sha256=CHECKPOINT,
                wheel_sha256=pinned.WHEEL_SHA256)
    try:
        # The output volume may be noexec. Keep only data there; load the
        # audited libraries and build Triton caches under the host TMPDIR.
        with tempfile.TemporaryDirectory(dir=out) as temp, tempfile.TemporaryDirectory() as runtime:
            root=Path(temp).resolve()
            overlay=Path(runtime).resolve()/"packages"
            members=pinned.extract_pinned(wheel,overlay)
            spec=root/"worker.json"
            spec.write_text(json.dumps(dict(root=str(overlay),members=members,
                paths=pinned.dependency_paths(),prefix=sys.prefix,exec_prefix=sys.exec_prefix)))
            env=pinned.clean_environment(os.environ,overlay)
            env.update(OPENDDE_KERNEL_CP_INFERENCE_PROFILE="source-rows-v1",
                       OPENDDE_KERNEL_CP_DIFFUSION_MEMBER="source",
                       OPENDDE_KERNEL_MEMORY_MODE="low_memory",
                       OPENDDE_KERNEL_CP_DIFFUSION_REPLICA_SYNC="1",
                       OPENDDE_KERNEL_CP_SIZE=str(count), WORLD_SIZE=str(count),
                       LOCAL_WORLD_SIZE=str(count), CUDA_VISIBLE_DEVICES=",".join(ids),
                       MASTER_ADDR="127.0.0.1", NCCL_SOCKET_IFNAME="lo", NCCL_IB_DISABLE="1",
                       PYTORCH_ALLOC_CONF="expandable_segments:True",
                       OMP_NUM_THREADS="4", MKL_NUM_THREADS="4", OPENBLAS_NUM_THREADS="4")
            with socket.socket() as s:
                s.bind(("127.0.0.1",0))
                env["MASTER_PORT"]=str(s.getsockname()[1])
            # Use only verified, resolved MSA paths under the request root.
            job=root/"request.json"
            job.write_text(json.dumps([req.stock]))
            dest=root/"predictions"
            worker=Path(__file__).with_name("row_worker.py")
            cmd=[sys.executable,"-I","-S","-B",str(worker),str(spec),"pred","-i",str(job),
                 "-o",str(dest),"--model_name","opendde_v2","--load_checkpoint_path",str(ck),
                 "--cycle","10","--step","25","--sample","5","--seeds",req.seed_text,
                 "--use_msa","true","--use_template","false","--use_rna_msa","false","--dtype","bf16"]
            commands=[(cmd,dict(env,RANK=str(i),LOCAL_RANK=str(i))) for i in range(count)]
            done=parallel._launch(commands,out,observe=RankErrors(out,count))
            reports=[]
            for rank in range(count):
                report=validate_rank((out/f"rank{rank}.log").read_text(),rank,count)
                report["done_ns"]=done[rank]
                reports.append(report)
            require(all([x["query_attention_calls"] for x in r["trajectories"]] ==
                        [x["query_attention_calls"] for x in reports[0]["trajectories"]]
                        for r in reports), "mismatched CP attention calls")
            require(not dest.is_symlink() and dest.is_dir(),"missing output root")
            for child in dest.iterdir():
                require(not child.is_symlink() and child.is_dir() and child.name in
                        (req.name, ".opendde_preprocessed", ".lifernel_cp_scratch",
                         ".opendde_kernel_cp_scratch"),"unexpected row-CP output")
            published=root/"publication"
            published.mkdir()
            (dest/req.name).rename(published/req.name)
            result["output_files"]=check_files(req,published,"native")
            (published).rename(out/"predictions")
        result.update(completed=True,reports=reports,effective_cycles=[10,10])
    finally:
        result["entry_ns"]=time.monotonic_ns()-begin
        (out/"run.json").write_text(json.dumps(result,allow_nan=False,indent=2)+"\n")
    print(json.dumps(result,allow_nan=False))
