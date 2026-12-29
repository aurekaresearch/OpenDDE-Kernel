"""Pinned mix18 CP1 adapter after a *pre-execution* SM80 native decline.
No import of Torch, OpenDDE or opendde_kernel in this module. No error retries.
"""
from __future__ import annotations
import hashlib
import json
from pathlib import Path, PurePosixPath
import stat
import subprocess
import sys
import tempfile
import time
import zipfile

WHEEL_NAME = 'opendde_kernel-1.1.0rc2-1sba1b9f28f6-py3-none-manylinux_2_34_x86_64.whl'
WHEEL_SHA256 = 'e8766929a1874d46160d5e92812d55fad4e48557973862a6e4848e669a31c4ac'
CHECKPOINT_SHA256 = '7befb64c6007abc3c76bad105e9bb9ab44130eab937e82b85d4f65d4662fe492'
DIST = 'opendde_kernel-1.1.0rc2.dist-info'

def require(ok, why):
    if not ok:
        raise RuntimeError(why)

def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''):
            h.update(b)
    return h.hexdigest()

def eligible(*, requested, device, worker_code, worker_stdout, worker_stderr,
             native_device_supported, stage):
    """False means this module takes no action; caller preserves original policy."""
    if requested != 'auto' or native_device_supported is not True or stage != 'native_admission':
        return False
    # Same native SM80 target as native/runtime/device.py; no other HW change.
    if not isinstance(device, dict):
        return False
    if not (device.get('major') == 8 and device.get('minor') == 0
            and device.get('sm_count') == 108 and device.get('warp') == 32
            and device.get('shared', 0) >= 163840
            and device.get('capacity', 0) >= 76 << 30):
        return False
    return (type(worker_code) is int and worker_code == 78
            and isinstance(worker_stdout, str) and not worker_stdout.strip()
            and isinstance(worker_stderr, str) and worker_stderr.startswith('UNSUPPORTED ')
            and bool(worker_stderr[len('UNSUPPORTED '):].strip()))

def clean_environment(env, overlay):
    require(not any(env.get(k) for k in ('LD_PRELOAD', 'CUDA_INJECTION64_PATH',
            'OPENDDE_KERNEL_CUDA_LIBRARY')), 'explicit loader/library override is not a fallback hint')
    bad = ('OPENDDE_KERNEL', 'OPEN_DDE_KERNEL', 'OPENDDE_RESEARCH', 'ODE_JOINT',
           'ODE_', 'RANK', 'WORLD_SIZE', 'LOCAL_RANK', 'LOCAL_WORLD_SIZE')
    out = {k: str(v) for k, v in env.items()
           if not k.startswith(bad) and k not in ('PYTHONHOME', 'PYTHONPATH', 'LD_PRELOAD')}
    out.update(OPENDDE_KERNEL='1', OPENDDE_KERNEL_BACKEND='opendde_kernel',
               OPENDDE_KERNEL_INFERENCE_BACKEND='opendde_kernel',
               OPENDDE_KERNEL_FALLBACK_BACKEND='torch', OPENDDE_KERNEL_AUX_BIOIR='0',
               OPENDDE_KERNEL_AUTO_BUILD='0', OPENDDE_KERNEL_FP8='0',
               OPENDDE_KERNEL_REPORT_BIOIR_MODULES='1',
               PYTHONNOUSERSITE='1', PYTHONDONTWRITEBYTECODE='1',
               PYTHONPATH=str(overlay),
               TRITON_CACHE_DIR=str(Path(overlay).parent/'cache/triton'),
               TORCHINDUCTOR_CACHE_DIR=str(Path(overlay).parent/'cache/inductor'),
               TORCH_EXTENSIONS_DIR=str(Path(overlay).parent/'cache/extensions'),
               OPENDDE_KERNEL_CACHE_DIR=str(Path(overlay).parent/'cache/kernel'))
    return out

def validate_members(z):
    names = set()
    total = 0
    for info in z.infolist():
        name = info.filename
        p = PurePosixPath(name)
        require(name and '\\' not in name and not p.is_absolute()
                and '..' not in p.parts and '.' not in p.parts
                and str(p) == name.rstrip('/'), 'unsafe wheel member')
        require(name not in names, 'duplicate wheel member')
        names.add(name)
        mode = info.external_attr >> 16
        require(not stat.S_ISLNK(mode), 'symlink in wheel')
        require(p.parts[0] in ('opendde_kernel', DIST), 'unexpected wheel root')
        total += info.file_size
        require(len(names) <= 4096 and info.file_size <= 256 << 20
                and total <= 512 << 20, 'wheel extent limit')
    require('opendde_kernel/__init__.py' in names
            and DIST + '/METADATA' in names, 'incomplete wheel')

def extract_pinned(wheel, overlay):
    """Only the hard-pinned official local candidate; no installer/.pth execution."""
    require(not Path(wheel).is_symlink() and sha(wheel) == WHEEL_SHA256, 'wheel SHA mismatch')
    overlay.mkdir(mode=0o700)
    members = {}
    # Re-hash the opened bytes prevents a path replacement between hashing/open.
    with Path(wheel).open('rb') as f:
        data = f.read()
    require(hashlib.sha256(data).hexdigest() == WHEEL_SHA256, 'wheel changed')
    import io
    with zipfile.ZipFile(io.BytesIO(data)) as z:
        validate_members(z)
        for info in z.infolist():
            dest = overlay / info.filename
            if info.is_dir():
                dest.mkdir(parents=True, exist_ok=True)
                continue
            dest.parent.mkdir(parents=True, exist_ok=True)
            b = z.read(info)
            with dest.open('xb') as out:
                out.write(b)
            dest.chmod(0o400)
            members[info.filename] = hashlib.sha256(b).hexdigest()
    return members

def dependency_paths(paths=None):
    """Already admitted environment roots; never run their .pth files in -S bootstraps."""
    current = Path.cwd().resolve()
    found = []
    for value in (sys.path if paths is None else paths):
        if not value:
            continue
        p = Path(value).resolve()
        if p == current or not p.exists() or p.is_symlink():
            continue
        if str(p) not in found:
            found.append(str(p))
    return found

def prepare(*, runtime, job, checkpoint, output, env, seeds, private_parent,
            paths=None, timeout=86400):
    """Context-manager object. Existing destinations and identity errors are fatal."""
    require(len(seeds) == 2 and all(type(s) is int and 0 <= s < 2**32 for s in seeds)
            and seeds[0] != seeds[1], 'two distinct uint32 seeds required')
    require(type(timeout) in (int, float) and 0 < timeout <= 7 * 86400, 'timeout')
    runtime = Path(runtime).resolve(strict=True)
    job = Path(job).resolve(strict=True)
    checkpoint = Path(checkpoint).resolve(strict=True)
    output = Path(output).absolute()
    require(job.is_file() and checkpoint.is_file(), 'job/checkpoint file')
    require(not output.exists() and not output.is_symlink(), 'partial output before adapter')
    require(sha(checkpoint) == CHECKPOINT_SHA256, 'incorrect checkpoint')
    require(not any(k in env for k in ('RANK','WORLD_SIZE','LOCAL_RANK','LOCAL_WORLD_SIZE')),
            'adapter160 does not change distributed topology')
    require(not (output.parent/'adapter-owned').exists(), 'owned log destination already exists')
    parent = Path(private_parent).resolve(strict=True)
    return Prepared(runtime, job, checkpoint, output, env, seeds, parent, paths, timeout)

class Prepared:
    def __init__(self, runtime, job, ck, dest, env, seeds, parent, paths, timeout):
        self.temp = tempfile.TemporaryDirectory(prefix='adapter160-', dir=parent)
        try:
            root = Path(self.temp.name)
            self.root = root
            self.output_parent = dest.parent
            self.overlay = root / 'overlay'
            wheel = runtime / 'fallback' / WHEEL_NAME
            require(wheel.resolve(strict=True).is_relative_to(runtime), 'wheel outside runtime')
            members = extract_pinned(wheel, self.overlay)
            self.env = clean_environment(env, self.overlay)
            # Other inherited Python children also resolve this overlay first.
            # -S controlled workers additionally avoid site/.pth startup entirely.
            (self.overlay/'sitecustomize.py').write_text(_SITE_GUARD)
            self.bootstrap = root/'bootstrap.py'
            self.bootstrap.write_bytes(Path(__file__).with_name('bootstrap.py').read_bytes())
            args = ['--devices', '0', '--log-dir', str(dest.parent/'adapter-owned'),
                    '--timeout', str(timeout), '--', 'pred', '-i', str(job), '-o', str(dest),
                    '-n', 'opendde_v2', '--device', 'cuda', '--dtype', 'bf16',
                    '--step', '25', '--cycle', '10', '--sample', '5',
                    '--seeds', ','.join(map(str, seeds)), '--use_msa', 'true',
                    '--use_template', 'false', '--use_rna_msa', 'false',
                    '--trimul_kernel', 'torch', '--triatt_kernel', 'torch',
                    '--load_checkpoint_path', str(ck)]
            self.spec = root/'spec.json'
            from .request import require_opendde
            body = dict(overlay=str(self.overlay), members=members,
                        opendde_version=require_opendde(),
                        dependency_paths=dependency_paths(paths), executable=sys.executable,
                        prefix=sys.prefix, exec_prefix=sys.exec_prefix, arguments=args,
                        wheel_sha256=WHEEL_SHA256,
                        bootstrap_sha256=sha(self.bootstrap), cwd=str(root))
            self.spec.write_text(json.dumps(body, sort_keys=True))
            self.env['ADAPTER160_OVERLAY'] = str(self.overlay)
            self.command = [sys.executable, '-S', '-s', '-B', str(self.bootstrap), str(self.spec), 'launcher']
        except BaseException:
            self.temp.cleanup()
            raise
    def __enter__(self):
        return self
    def __exit__(self, *exc):
        self.temp.cleanup()
    def host_probe(self):
        # No kernel package import, no Torch import, no CUDA query/model execution.
        cmd = self.command[:-1] + ['host']
        p = subprocess.run(cmd, env=self.env, cwd=self.root, check=True, text=True,
                           stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        return json.loads(p.stdout)
    def run(self):
        started = time.monotonic_ns()
        # stdout/stderr inherited so the existing benchmark captures all logs.
        p = subprocess.run(self.command, env=self.env, cwd=self.root, check=False)
        receipt = dict(selected='kernel_adapter', adapter='mix18-e876-cp1',
                       wheel_sha256=WHEEL_SHA256, child_returncode=p.returncode,
                       adapter_process_ns=time.monotonic_ns()-started,
                       completed=False, acceleration_verified=False,
                       validation='caller must check full outputs, finite, quality and operator counters')
        if p.returncode:
            raise subprocess.CalledProcessError(p.returncode, self.command)
        roots = list((Path(self.output_parent)/'adapter-owned').glob('*/inference-plan.json'))
        require(len(roots) == 1, 'missing or ambiguous owned admission')
        plan = json.loads(roots[0].read_text())
        terminal = json.loads(roots[0].with_name('terminal.json').read_text())
        require(plan.get('backend') == 'opendde_kernel' and terminal.get('reason') == 'PROCESS_COMPLETED',
                'adapter admission did not complete as requested')
        receipt['owned_plan_sha256'] = sha(roots[0])
        receipt['owned_terminal_sha256'] = sha(roots[0].with_name('terminal.json'))
        receipt['owned_log_root'] = str(roots[0].parent)
        return receipt

_SITE_GUARD = '''# Owned overlay guard for inherited ordinary Python children; no model imports.
import os, sys
from pathlib import Path
_r = Path(os.environ['ADAPTER160_OVERLAY']).resolve()
if not Path(__file__).resolve().is_relative_to(_r):
    os._exit(79)
for _n, _m in list(sys.modules.items()):
    if _n == 'opendde_kernel' or _n.startswith('opendde_kernel.'):
        _f = getattr(_m, '__file__', None)
        if _f is not None and not Path(_f).resolve().is_relative_to(_r):
            os.write(2, b'ADAPTER160 foreign preimport; abort\\n')
            os._exit(79)
sys.path[:] = [str(_r)] + [p for p in sys.path if p != str(_r)]
'''

def run_if_eligible(*, requested, device, worker_code, worker_stdout, worker_stderr,
                    native_device_supported, stage, runtime, job, checkpoint,
                    output, env, seeds, private_parent, paths=None, timeout=86400):
    if not eligible(requested=requested, device=device, worker_code=worker_code,
                    worker_stdout=worker_stdout, worker_stderr=worker_stderr,
                    native_device_supported=native_device_supported, stage=stage):
        return None
    started = time.monotonic_ns()
    with prepare(runtime=runtime, job=job, checkpoint=checkpoint, output=output,
                 env=env, seeds=seeds, private_parent=private_parent, paths=paths,
                 timeout=timeout) as prepared:
        receipt = prepared.run()
        receipt['adapter_total_ns'] = time.monotonic_ns() - started
        receipt['scope'] = 'includes checkpoint SHA, wheel SHA/extraction, bootstrap, owned worker and exit'
        return receipt
