"""Install matching OpenDDE inference wheels without changing the runtime.

Run inside the prepared OpenDDE environment; this is not an environment builder.
The verified binary environment is the tuple below, not all CUDA hosts.
"""
import argparse
import importlib.metadata
import platform
from pathlib import Path
import subprocess
import sys


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('wheel_directory', type=Path)
    parser.add_argument('--check-only', action='store_true')
    args = parser.parse_args()
    errors = []
    if platform.system() != 'Linux' or platform.machine() != 'x86_64':
        errors.append('This candidate wheel requires Linux x86_64.')
    if sys.version_info[:2] != (3, 14):
        errors.append('This candidate wheel requires Python 3.14.')
    try:
        import torch
        if torch.__version__.split('+')[0] != '2.15.0' or torch.version.cuda != '13.2':
            errors.append('Keep the qualified Torch 2.15.0 / CUDA 13.2 runtime; do not downgrade dependencies.')
    except ImportError:
        errors.append('Install the prepared OpenDDE runtime before this candidate.')
    for package, version in [('cuequivariance', '0.13.0'), ('bionemo-ir', '0.2.1')]:
        try:
            actual = importlib.metadata.version(package)
            if actual.split('+')[0] != version:
                errors.append(f'{package}: expected {version}, found {actual}.')
        except importlib.metadata.PackageNotFoundError:
            errors.append(f'Missing qualified dependency: {package}.')
    wheels = []
    for pattern in ('opendde_kernel-*.whl', 'opendde-*.whl'):
        matches = list(args.wheel_directory.glob(pattern))
        if len(matches) != 1:
            errors.append(f'Expected exactly one {pattern} in {args.wheel_directory}.')
        else:
            wheels.append(matches[0])
    if errors:
        parser.exit(2, '\n'.join(errors)+'\nNo packages were changed.\n')
    if args.check_only:
        print('Runtime and wheel inventory checks passed; no packages were changed.')
        return
    subprocess.check_call([sys.executable, '-m', 'pip', 'install', '--no-deps',
                           '--force-reinstall', *map(str, wheels)])
    print('Installed. Keep using the original OpenDDE command. Set OPENDDE_KERNEL=0 to disable.')


if __name__ == '__main__':
    main()
