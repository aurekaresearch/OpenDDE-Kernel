"""One user-facing prediction command. Planning never opens libcuda."""

import argparse
import json
import os
import platform
import sys
import tempfile
import time
from pathlib import Path

from . import parallel
from .native_dispatch import choose, host_compatible
from a800.native.runtime import device
from a800.native.runtime.cli import CHECKPOINT, check_files, command375
from a800.native.runtime.request import Request, require, sha

TARGETS = (80, 90, 100, 120)


def route(sm, native, props, force=False):
    require(sm in TARGETS, f"unvalidated architecture sm_{sm}")
    if not force and native and sm == 80 and props and device.supports(props):
        return "native-a800"
    return "portable-int8"


def can_delegate(args, req, *, legacy=False):
    # Both the compact BF16 worker and the mixed worker implement these options.
    if not (args.attn_compression or args.early_stop):
        return True
    if legacy:
        return req.n > 4 and req.n * req.n <= 2**21
    # Generated workers band the projections. Bound the ordinary
    # template field (48 bytes per pair). Native planning also checks pitch,
    # expanded residues, atoms and the actual MSA depth.
    return req.n > 4 and req.n**2 * 48 <= (512 << 20)


def parse(argv):
    p = argparse.ArgumentParser(
        prog="opendde-kernel",
        allow_abbrev=False,
        description="OpenDDE v2, one or more local GPUs. Append -- pred -i FILE -o FOLDER --seeds 101,102.",
    )
    p.add_argument("--devices", default="0", help="comma-separated CUDA ordinals")
    p.add_argument("--series", action="store_true",
                   help="single native GPU, full settings, same worker family; repeat -i after -- pred")
    p.add_argument("--cp", type=int, choices=(1, 2, 4, 8),
                   help="context parallel degree, must equal the number of selected devices")
    p.add_argument(
        "--portable", action="store_true", help="use the Python adapter instead of a bundled native worker"
    )
    p.add_argument(
        "--target-sm", type=int, choices=TARGETS, help="offline planning only"
    )
    p.add_argument("--cp-low-memory", type=Path, metavar="ARCHIVE",
                   help="experimental CP2/4 on 80 GB SM80, Linux x86_64 only; path to pinned row worker")
    p.add_argument("--attn-compression", action="store_true",
                   help="reduce attention heads during intermediate cycles on one GPU")
    p.add_argument("--early-stop", action="store_true",
                   help="stop after 5 to 10 cycles on one GPU when both states stabilize")
    split = argv.index("--") if "--" in argv else len(argv)
    options = p.parse_args(argv[:split])
    try:
        ordinals = parallel.devices(options.devices)
    except ValueError as error:
        p.error(str(error))
    native = ["--devices", str(ordinals[0])]
    for flag in ("attn_compression", "early_stop"):
        if getattr(options, flag):
            native.append("--" + flag.replace("_", "-"))
    native += argv[split:]
    parser = argparse.ArgumentParser(allow_abbrev=False)
    for name in ("input", "root", "output", "checkpoint"):
        parser.add_argument("--" + name, type=Path)
    for name in ("device", "seeds"):
        parser.add_argument("--" + name)
    for name in ("attn-compression", "early-stop", "plan"):
        parser.add_argument("--" + name, action="store_true")
    args = parser.parse_args(command375(native))
    if options.target_sm is not None and not args.plan:
        p.error("--target-sm only describes offline plans")
    args.ordinals = ordinals
    if options.cp_low_memory and (len(ordinals) not in (2,4) or options.target_sm not in (None,80)):
        p.error("--cp-low-memory supports two or four local SM80 GPUs only")
    if len(ordinals) > 1 and (options.portable or args.early_stop or args.attn_compression):
        p.error("multi-GPU execution cannot combine --portable, --early-stop or --attn-compression")
    return options, args, native


def predict(req, ck, dest, args, sm):
    # Some older images export a legacy cache location, even if the wheel
    # backend is disabled. This process has its own Triton cache.
    if os.environ.pop("OPEN_DDE_KERNEL_CACHE_DIR", None) is not None:
        print(
            "OpenDDE Kernel portable ignores OPEN_DDE_KERNEL_CACHE_DIR", file=sys.stderr
        )
    os.environ["OPENDDE_KERNEL"] = "0"
    from importlib.metadata import version

    require(version("opendde") == "2.0.0", "OpenDDE 2.0.0 required")
    import torch

    require(
        torch.cuda.is_available() and torch.cuda.device_count() == 1,
        "expected one CUDA device",
    )
    major, minor = torch.cuda.get_device_capability()
    require(major * 10 + minor == sm, "CUDA device changed")
    from runner import batch_inference as batch
    from runner.cli import opendde_cli

    from . import kernels, seed, startup
    from .adapter import Adapter, replace
    from .cuda_attention import Attention

    receipts = []

    class PortableRunner(batch.InferenceRunner):
        def __init__(self, configs):
            with startup.linear_init(configs.load_strict):
                super().__init__(configs)

        def run_jobs(self, jobs):
            with startup.chemistry(), seed.worker_scope():
                return super().run_jobs(jobs)

        def load_checkpoint(self):
            super().load_checkpoint()
            self.port = Adapter(
                self.model,
                kernels,
                args.attn_compression,
                args.early_stop,
                cuda_core=Attention() if torch.cuda.is_initialized() else None,
            )

        def predict_job(self, job, seed):
            with self.port.seed(seed):
                super().predict_job(job, seed)
            # Same monotonic clock as the calling launcher. The seed is
            # complete only after the dump and all outstanding device work.
            torch.cuda.synchronize()
            receipts.append(
                dict(self.port.records[-1], completed_ns=time.monotonic_ns())
            )

    with (
        tempfile.TemporaryDirectory() as tmp,
        replace(batch, "InferenceRunner", PortableRunner),
    ):
        path = Path(tmp) / "input.json"
        path.write_text(json.dumps([req.stock], allow_nan=False))
        opendde_cli.main(
            args=[
                "pred",
                "-i",
                str(path),
                "-o",
                str(dest),
                "-n",
                "opendde_v2",
                "--device",
                "cuda",
                "--dtype",
                "bf16",
                "--step",
                "25",
                "--cycle",
                "10",
                "--sample",
                "5",
                "--seeds",
                req.seed_text,
                "--use_msa",
                "true",
                "--use_template",
                "false",
                "--use_rna_msa",
                "false",
                "--trimul_kernel",
                "torch",
                "--triatt_kernel",
                "torch",
                "--load_checkpoint_path",
                str(ck),
            ],
            standalone_mode=False,
        )
    torch.cuda.synchronize()
    require([r["seed"] for r in receipts] == list(req.seeds), "missing seed receipts")
    return receipts


def enter_native(worker, argv):
    """Run the verified native Python launcher without a second CUDA-init process.

    The inner launcher still validates all input and runtime bytes and launches
    the same isolated native executable. No validation result is cached.
    """
    import runpy

    # Preserve the old clean-interpreter boundary for preloaded consumers or
    # a foreign top-level runtime package. Do not unload or overwrite them.
    if "torch" in sys.modules or any(
        n == "runtime" or n.startswith("runtime.") for n in sys.modules
    ):
        os.execv(sys.executable, [sys.executable, "-B", str(worker), *argv])
        raise RuntimeError("execv returned")
    original_argv = sys.argv
    original_path = sys.path[:]
    try:
        sys.argv = [str(worker), *argv]
        sys.path.insert(0, str(worker.parent))
        runpy.run_path(str(worker), run_name="__main__")
    finally:
        sys.argv = original_argv
        sys.path[:] = original_path


def _combined_notice(record):
    """Summarize the two opt-in flags without inferring prediction quality."""
    if not (record.get("completed") and record.get("compression") and record.get("early_stop")):
        return ""
    depths = record["effective_cycles"]
    if min(depths) == record["cycles"]:
        message = "Neither seed stopped early."
        heads = record.get("attention_heads_executed")
        if isinstance(heads, int) and heads == sum(depths) * 48 * 2 * 16:
            return message + " All passes used full attention."
        if isinstance(heads, int) and 0 < heads < sum(depths) * 48 * 2 * 16:
            return message + " Intermediate attention was compressed."
        return message
    # Use the BOTH criterion from the native schedule, including its relaxed
    # pair threshold. Older workers could certify an unstable final pass.
    for line in record["worker_lines"]:
        if not line.startswith("DRIFT375 "):
            continue
        _, ordinal, step, single, pair, _ = line.split()
        depth = depths[int(ordinal) - 1]
        if int(step) == depth and depth < record["cycles"]:
            s, z = float(single), float(pair)
            if not (max(s, z) <= 0.02 or (s <= 0.001 and z <= 0.04)):
                return ("The final full-width pass exceeded the early-stop threshold. "
                        "For a full-depth check, rerun without either optional flag.")
    return ""


def _notify_combined(output):
    # A diagnostic must never change the worker's exit status or rewrite results.
    try:
        notice = _combined_notice(json.loads((output / "run.json").read_bytes()))
        if notice:
            print("OpenDDE Kernel:", notice, file=sys.stderr)
    except (OSError, ValueError, KeyError, TypeError, IndexError, AttributeError):
        return


def _check_execution_environment():
    require(
        platform.system() == "Linux" and platform.machine() in ("x86_64", "aarch64"),
        "expected Linux x86_64 or aarch64",
    )
    require(os.environ.get("TRITON_INTERPRET", "0") == "0", "interpreter is test-only")
    require(
        not any(
            name in os.environ
            for name in ("RANK", "WORLD_SIZE", "LOCAL_RANK", "LOCAL_WORLD_SIZE")
        ),
        "use one process for this command",
    )
    require(not any(name in os.environ for name in parallel.INTERNAL),
            "use --devices and --cp to configure ranks")


def main(base, argv):
    begin = time.monotonic_ns()
    if "--series" in argv[:argv.index("--") if "--" in argv else len(argv)]:
        from . import series
        return series.run(base, argv, begin)
    opt, args, native = parse(argv)
    # A private precision override can invalidate the native execution receipt
    # after all predictions have already been written. Check the public
    # single-device contract before reading inputs or initializing CUDA.
    if len(args.ordinals) == 1 and not opt.portable:
        require(os.environ.get("ODE_JOINT117", "all5") == "all5",
                "unset ODE_JOINT117 before running single-GPU prediction")
        require("ODE_OPTIONS375" not in os.environ,
                "unset ODE_OPTIONS375 and use --attn-compression or --early-stop")
    exe = base / "native-a800/opendde-kernel"
    count = len(args.ordinals)
    degree = parallel.schedule(count, opt.cp)
    mm_eligible_flags = (
        count == 1 and not opt.portable and not opt.cp_low_memory
    )
    if mm_eligible_flags and args.input is not None and args.input.is_file():
        from . import multimodal
        kind, mm_req = multimodal.classify_input(args.input, args.root, args.seeds)
    else:
        kind, mm_req = "standalone", None
    if kind == "multimodal":
        if args.plan:
            planned = [opt.target_sm] if opt.target_sm else TARGETS
            installed = [sm for sm in planned if multimodal.available(base, sm) is not None]
            compatible = host_compatible()
            eligible_mm = bool(installed) and compatible
            single_seeds = list(mm_req.job_seeds[0]) if len(mm_req.job_seeds) == 1 else None
            print(json.dumps({
                "plan": True,
                "gpu_executed": False,
                "selected": "native-multimodal" if eligible_mm else "unsupported",
                "devices": args.ordinals,
                "job_sha256": mm_req.job_sha256,
                "jobs": len(mm_req.jobs),
                "job_plans": mm_req.planned_jobs,
                "seeds": single_seeds,
                "host_compatible": compatible,
                "installed_multimodal_targets": installed,
                "multimodal_if_eligible": eligible_mm,
                "compression": args.attn_compression,
                "early_stop": args.early_stop,
                "options375": int(args.attn_compression) | (int(args.early_stop) << 1),
            }, sort_keys=True))
            return
        _check_execution_environment()
        uuid, info = device.query(args.ordinals[0])
        sm = info["major"] * 10 + info["minor"]
        native_dir = multimodal.available(base, sm)
        require(
            native_dir is not None and host_compatible(),
            f"multimodal native extensions unavailable for sm_{sm} on {platform.machine()}",
        )
        return multimodal.run(base, native_dir, args, mm_req, sm, uuid, begin)
    req = Request.read(args.input, args.root, args.seeds)
    if opt.cp_low_memory:
        from . import rows
        wheel = rows.plan(opt.cp_low_memory, count, opt.target_sm)
        if args.plan:
            print(json.dumps(dict(plan=True, gpu_executed=False, selected="source-rows-v1",
                                  devices=args.ordinals, context_parallel=degree, seed_parallel=1,
                                  n=req.n, inputs=req.hashes, seeds=req.seeds, target_sm=80,
                                  compression=False, early_stop=False, wheel_sha256=sha(wheel))))
            return
    eligible = (
        exe.is_file() and can_delegate(args, req, legacy=True) and platform.machine() == "x86_64"
    )
    if args.plan:
        planned = [opt.target_sm] if opt.target_sm else TARGETS
        installed = [sm for sm in planned if choose(base, sm) is not None]
        print(
            json.dumps(
                {
                    "plan": True,
                    "gpu_executed": False,
                    "n": req.n,
                    "devices": args.ordinals,
                    "seed_parallel": 1,
                    "context_parallel": degree,
                    "inputs": req.hashes,
                    "seeds": req.seeds,
                    "compression": args.attn_compression,
                    "early_stop": args.early_stop,
                    "portable_targets": planned,
                    "installed_native_targets": installed,
                    "native_options_supported": can_delegate(args, req),
                    "native_if_eligible": (bool(installed) and can_delegate(args, req)
                                            or count == 1 and 80 in planned and eligible)
                    and not opt.portable,
                },
                sort_keys=True,
            )
        )
        return
    _check_execution_environment()
    if opt.cp_low_memory:
        return rows.run(wheel, args, req, begin)
    uuid, info = device.query(args.ordinals[0])
    sm = info["major"] * 10 + info["minor"]
    if count > 1:
        require(host_compatible(), "multi-GPU inference requires a compatible native installation")
        require("ODE_OPTIONS375" not in os.environ and os.environ.get("ODE_JOINT117","all5") == "all5",
                "remove external precision overrides")
        worker = choose(base, sm, props=info, n=req.n)
        require(worker is not None, f"native worker for sm_{sm} required")
        uuids = [uuid]
        for ordinal in args.ordinals[1:]:
            target, props = device.query(ordinal)
            require(target not in uuids and choose(base, sm, props=props, n=req.n) == worker,
                    "select distinct native devices of the same architecture")
            uuids.append(target)
        return parallel.run(worker, args, req, uuids, degree, sm, begin)
    if not opt.portable and can_delegate(args, req):
        worker = choose(base, sm, props=info, n=req.n)
        if worker is not None and host_compatible():
            # Only transfer after validating the host and the selected target.
            # There is no second inference if a launched worker fails.
            if not (args.attn_compression and args.early_stop):
                return enter_native(worker, native)
            try:
                result = enter_native(worker, native)
            except SystemExit as exc:
                if exc.code in (None, 0):
                    _notify_combined(args.output)
                raise
            if result in (None, 0):
                _notify_combined(args.output)
            return result
    selected = route(sm, eligible, info, opt.portable)
    if selected == "native-a800":
        os.execv(sys.executable, [sys.executable, "-B", str(exe), *native])
    require(
        not os.environ.get("OPENDDE_TRUNK_CACHE"), "disable the external trunk cache"
    )
    ck = args.checkpoint.resolve(strict=True)
    require(sha(ck) == CHECKPOINT, "expected public v2 checkpoint")
    # Only the dedicated child process uses this environment.
    os.environ["CUDA_VISIBLE_DEVICES"] = uuid
    out = args.output.absolute()
    out.mkdir(parents=True, exist_ok=False)
    state = {
        "completed": False,
        "selected": selected,
        "sm": sm,
        "n": req.n,
        "inputs": req.hashes,
        "checkpoint": CHECKPOINT,
        "compression": args.attn_compression,
        "early_stop": args.early_stop,
    }
    try:
        state["trunk"] = predict(req, ck, out / "predictions", args, sm)
        state["files"] = check_files(req, out / "predictions", "torch")
        state["completed"] = True
    finally:
        state["entry_ns"] = time.monotonic_ns() - begin
        (out / "portable.json").write_text(
            json.dumps(state, allow_nan=False, indent=2) + "\n"
        )
    print(json.dumps(state, allow_nan=False))
