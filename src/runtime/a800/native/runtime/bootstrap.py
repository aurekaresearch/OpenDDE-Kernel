"""Private -S bootstrap shared by pinned CP1 launcher and its owned worker."""
from __future__ import annotations
import hashlib
import importlib.util
import importlib.metadata
import json
import os
import platform
from pathlib import Path
import runpy
import subprocess
import sys

def require(b, text):
    if not b:
        raise RuntimeError(text)

def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()

def child_command(cp, arguments, spec_path, bootstrap):
    require(type(cp) is int and cp == 1, 'adapter160 is single-device only')
    return [sys.executable, '-S', '-s', '-B', str(bootstrap), str(spec_path), 'worker', *arguments]

def validate_runtime(versions, system, machine, implementation, py, opendde_version):
    require(system.startswith('linux') and machine == 'x86_64'
            and implementation == 'CPython' and tuple(py) == (3, 13),
            'pinned adapter requires qualified Linux x86_64 CPython 3.13')
    for name, expected in {'opendde':opendde_version, 'torch':'2.12.1+cu130', 'triton':'3.7.1'}.items():
        require(versions.get(name) == expected, 'pinned adapter dependency mismatch: ' + name)

def main():
    require(len(sys.argv) >= 3 and sys.flags.no_site and sys.flags.no_user_site,
            'adapter160 requires -S -s bootstrap')
    spec_path = Path(sys.argv[1]).resolve(strict=True)
    mode = sys.argv[2]
    spec = json.loads(spec_path.read_text())
    root = Path(spec['overlay']).resolve(strict=True)
    require(sha(__file__) == spec['bootstrap_sha256'], 'bootstrap identity changed')
    require(sys.executable == spec['executable'], 'interpreter changed')
    for key, digest in spec['members'].items():
        p = root/key
        require(not p.is_symlink() and p.resolve(strict=True).is_relative_to(root)
                and sha(p) == digest, 'extracted member mismatch: ' + key)
    # No site.main()/addsitedir(), hence no existing .pth or user-site execution.
    sys.path[:] = [str(root), *spec['dependency_paths']]
    sys.prefix, sys.exec_prefix = spec['prefix'], spec['exec_prefix']
    for name, module in list(sys.modules.items()):
        if name == 'opendde_kernel' or name.startswith('opendde_kernel.'):
            f = getattr(module, '__file__', None)
            require(f is not None and Path(f).resolve().is_relative_to(root), 'foreign preimport')
    found = importlib.util.find_spec('opendde_kernel')
    require(found is not None and found.origin is not None
            and Path(found.origin).resolve() == root/'opendde_kernel/__init__.py', 'foreign package origin')
    dist = importlib.metadata.distribution('opendde-kernel')
    require(dist.version == '1.1.0rc2'
            and Path(dist.locate_file('opendde_kernel')).resolve() == root/'opendde_kernel',
            'foreign distribution metadata')
    if mode in ('host', 'host-child'):
        # Do not import opendde_kernel: its package may import Torch.
        result = dict(package_origin=found.origin, distribution=dist.version,
                      no_site=bool(sys.flags.no_site), no_user_site=bool(sys.flags.no_user_site),
                      torch_imported=any(n == 'torch' or n.startswith('torch.') for n in sys.modules),
                      kernel_imported='opendde_kernel' in sys.modules,
                      bootstrap_sha256=spec['bootstrap_sha256'],
                      inherited_overlay=os.environ.get('ADAPTER160_OVERLAY') == str(root))
        if mode == 'host':
            cmd = child_command(1, [], spec_path, Path(__file__))
            cmd[cmd.index('worker')] = 'host-child'
            p = subprocess.run(cmd, check=True, env=os.environ, text=True,
                               stdout=subprocess.PIPE, stderr=subprocess.PIPE)
            result['child'] = json.loads(p.stdout)
        print(json.dumps(result, sort_keys=True))
        return 0
    versions = {n: importlib.metadata.version(n) for n in ('opendde','torch','triton')}
    # PyPI strips local build metadata from the distribution version.
    # Bind the installed implementation, not a guessed CUDA suffix.
    if versions['torch']=='2.12.1':
        import ast
        version_py = Path(importlib.metadata.distribution('torch').locate_file('torch/version.py'))
        require(version_py.resolve()==Path(importlib.util.find_spec('torch').origin).resolve().with_name('version.py'),'torch origin')
        tree=ast.parse(version_py.read_bytes())
        pins={}
        for a in tree.body:
            if isinstance(a,(ast.Assign,ast.AnnAssign)):
                for t in (a.targets if isinstance(a,ast.Assign) else [a.target]):
                    if isinstance(t,ast.Name) and t.id in ('__version__','cuda'):
                        pins[t.id]=ast.literal_eval(a.value)
        require(pins=={'__version__':'2.12.1+cu130','cuda':'13.0'},'Torch CUDA build mismatch')
        versions['torch']=pins['__version__']
    validate_runtime(versions, sys.platform, platform.machine(), platform.python_implementation(),
                     sys.version_info[:2], spec['opendde_version'])
    require(mode in ('launcher', 'worker'), 'unknown bootstrap mode')
    if mode == 'worker':
        sys.argv = ['opendde_kernel.runtime.owned_worker', *sys.argv[3:]]
        runpy.run_module('opendde_kernel.runtime.owned_worker', run_name='__main__')
        return 0
    from opendde_kernel.runtime import owned_launcher
    # Alter supervision transport only, leaving model/ops and admission untouched.
    original = owned_launcher.torchrun_command
    probe = original(1, ['pred'])
    require(probe == [sys.executable, '-m', 'opendde_kernel.runtime.owned_worker', 'pred'],
            'unexpected pinned CP1 launcher contract')
    owned_launcher.torchrun_command = lambda cp, args: child_command(cp, args, spec_path, Path(__file__))
    try:
        sys.argv = ['opendde-kernel', *spec['arguments']]
        from opendde_kernel.integrations.opendde import main as entry
        result = entry()
        return result
    finally:
        owned_launcher.torchrun_command = original

if __name__ == '__main__':
    raise SystemExit(main())
