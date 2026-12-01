import importlib.util
from pathlib import Path
import sys
from types import SimpleNamespace
from unittest.mock import patch

import pytest


@pytest.fixture
def installer():
    path = Path(__file__).resolve().parents[2] / 'scripts/install_wheels.py'
    spec = importlib.util.spec_from_file_location('native_installer', path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize('check_only', [False, True])
def test_preserves_prepared_runtime(installer, tmp_path, check_only):
    for name in ('opendde-1.1.0-py3-none-any.whl', 'opendde_kernel-cp314.whl'):
        (tmp_path / name).touch()
    torch = SimpleNamespace(__version__='2.15.0+cu132', version=SimpleNamespace(cuda='13.2'))
    args = ['install', str(tmp_path)] + (['--check-only'] if check_only else [])
    versions = {'cuequivariance': '0.13.0', 'bionemo-ir': '0.2.1'}
    with patch.object(sys, 'argv', args), patch.object(sys, 'version_info', (3, 14)), \
         patch.dict(sys.modules, {'torch': torch}), \
         patch.object(installer.platform, 'system', return_value='Linux'), \
         patch.object(installer.platform, 'machine', return_value='x86_64'), \
         patch.object(installer.importlib.metadata, 'version', side_effect=versions.__getitem__), \
         patch.object(installer.subprocess, 'check_call') as run:
        installer.main()
    if check_only:
        run.assert_not_called()
    else:
        command = run.call_args.args[0]
        assert '--no-deps' in command and '--force-reinstall' in command
        assert len([x for x in command if x.endswith('.whl')]) == 2


def test_incompatible_target_never_installs(installer, tmp_path):
    with patch.object(sys, 'argv', ['install', str(tmp_path)]), \
         patch.object(installer.platform, 'system', return_value='Darwin'), \
         patch.object(installer.subprocess, 'check_call') as run:
        with pytest.raises(SystemExit) as error:
            installer.main()
    assert error.value.code == 2
    run.assert_not_called()
