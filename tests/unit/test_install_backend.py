from __future__ import annotations

import pytest

from opendde_kernel.install_backend import (
    _cuda_family,
    _install_command,
    _python_tag,
    _remove_unrecorded_native_libraries,
    select_bioir_wheel,
)


@pytest.mark.parametrize(
    ("version", "expected"),
    [((3, 12), "cp312"), ((3, 13), "cp313"), ((3, 14), "cp314")],
)
def test_python_tag(version, expected):
    assert _python_tag(version) == expected


@pytest.mark.parametrize(
    ("version", "expected"),
    [("12.8", "cu12"), ("12.9", "cu12"), ("13.0", "cu13"), ("13.2", "cu13")],
)
def test_cuda_family(version, expected):
    assert _cuda_family(version) == expected


def test_all_six_bioir_cells_are_selectable():
    for python_minor in (12, 13, 14):
        cu12 = select_bioir_wheel(
            version_info=(3, python_minor),
            torch_version="2.11.0+cu128",
            cuda_version="12.8",
        )
        cu13 = select_bioir_wheel(
            version_info=(3, python_minor),
            torch_version="2.12.0+cu130",
            cuda_version="13.0",
        )
        assert cu12.python_tag == f"cp3{python_minor}"
        assert cu12.cuda_family == "cu12"
        assert cu13.python_tag == f"cp3{python_minor}"
        assert cu13.cuda_family == "cu13"


def test_mismatched_torch_row_is_rejected():
    with pytest.raises(RuntimeError, match="requires PyTorch 2.11"):
        select_bioir_wheel(
            version_info=(3, 12),
            torch_version="2.12.0+cu128",
            cuda_version="12.8",
        )


def test_only_unrecorded_native_libraries_are_removed(tmp_path):
    package_root = tmp_path / "opendde_kernel"
    lib_dir = package_root / "lib"
    lib_dir.mkdir(parents=True)
    current = lib_dir / "current.so"
    stale = lib_dir / "stale.so"
    current.write_bytes(b"current")
    stale.write_bytes(b"stale")

    removed = _remove_unrecorded_native_libraries(package_root, {current.resolve()})

    assert removed == [stale]
    assert current.is_file()
    assert not stale.exists()


def test_install_command_uses_pip_when_available(monkeypatch, tmp_path):
    artifact = tmp_path / "backend.whl"
    monkeypatch.setattr(
        "opendde_kernel.install_backend.importlib.util.find_spec", lambda _: object()
    )

    command = _install_command(artifact, no_deps=True)

    assert command[:4] == [__import__("sys").executable, "-m", "pip", "install"]
    assert "--no-deps" in command
    assert command[-1] == str(artifact)


def test_install_command_falls_back_to_uv(monkeypatch, tmp_path):
    artifact = tmp_path / "backend.whl"
    monkeypatch.setattr(
        "opendde_kernel.install_backend.importlib.util.find_spec", lambda _: None
    )
    monkeypatch.setattr(
        "opendde_kernel.install_backend.shutil.which", lambda _: "/usr/bin/uv"
    )

    command = _install_command(artifact, no_deps=False)

    assert command[:5] == [
        "/usr/bin/uv",
        "pip",
        "install",
        "--python",
        __import__("sys").executable,
    ]
    assert "--no-deps" not in command
    assert command[-1] == str(artifact)


def test_installer_requires_explicit_artifact_source():
    from opendde_kernel.install_backend import DEFAULT_BASE_URL, main
    assert DEFAULT_BASE_URL == ""
    with pytest.raises(SystemExit) as error:
        main(["bioir"])
    assert error.value.code == 2


def test_current_cli_cannot_silently_select_legacy_backend(capsys):
    from opendde_kernel.install_backend import main
    with pytest.raises(SystemExit) as error:
        main(["bioir", "--dry-run"])
    assert error.value.code == 2
    assert "--legacy-v040" in capsys.readouterr().err


def test_legacy_opt_in_still_requires_explicit_artifact_source(capsys):
    from opendde_kernel.install_backend import main
    with pytest.raises(SystemExit) as error:
        main(["bioir", "--legacy-v040"])
    assert error.value.code == 2
    assert "--wheelhouse" in capsys.readouterr().err
