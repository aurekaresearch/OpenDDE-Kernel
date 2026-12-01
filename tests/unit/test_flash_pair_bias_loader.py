from pathlib import Path

import pytest

from opendde_kernel.ops import flash_pair_bias_backward as module


def test_missing_flash_pair_bias_companion_is_actionable(tmp_path, monkeypatch):
    missing = tmp_path / "missing.so"
    monkeypatch.setenv("LIFERNEL_FLASH_PAIR_BIAS_LIBRARY", str(missing))

    with pytest.raises(FileNotFoundError, match="Fast backward library"):
        module.load_flash_pair_bias_library()
    assert module.flash_pair_bias_available() is False


def test_explicit_flash_pair_bias_path_wins_over_environment(
    tmp_path, monkeypatch
):
    explicit = tmp_path / "explicit.so"
    configured = tmp_path / "configured.so"
    explicit.touch()
    configured.touch()
    monkeypatch.setenv("LIFERNEL_FLASH_PAIR_BIAS_LIBRARY", str(configured))

    loaded = []

    class Ops:
        @staticmethod
        def load_library(path):
            loaded.append(Path(path))

    class Torch:
        ops = Ops()

    monkeypatch.setitem(__import__("sys").modules, "torch", Torch())
    module._LOADED.clear()
    assert module.flash_pair_bias_available(explicit) is True
    assert module.load_flash_pair_bias_library(explicit) == explicit.resolve()
    assert loaded == [explicit.resolve()]
