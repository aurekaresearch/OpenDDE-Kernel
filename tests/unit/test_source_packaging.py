"""Fast package-input contracts; the release check also builds from an sdist."""
from pathlib import Path
import runpy
from unittest.mock import patch

import pytest

ROOT = Path(__file__).resolve().parents[2]


def test_build_driver_inputs_are_shipped():
    assert (ROOT / "scripts/build_cuda_extension.py").is_file()
    assert (ROOT / "scripts/write_native_abi_manifest.py").is_file()
    for path in (
        "src/opendde_kernel/csrc/fusion/pair_gate.cpp",
        "src/opendde_kernel/csrc/triatt/head_major_projection.cu",
        "src/opendde_kernel/_vendor/flashpairformer_sm80/csrc/inst_d32.cu",
        "research/native_bioir_backward/flash_pair_bias_api.cpp",
        "research/third_party/flash-attn-source-v1/flash_attn/src/flash_bwd_hdim32_bf16_sm80.cu",
    ):
        assert (ROOT / path).is_file(), path


def test_source_only_wheel_is_pure_and_native_payload_cannot_be_mislabelled(monkeypatch):
    with patch("setuptools.setup"):
        cls = runpy.run_path(str(ROOT / "setup.py"))["BinaryDistribution"]
    assert cls().has_ext_modules() is False
    monkeypatch.setenv("LIFERNEL_PURE_PYTHON", "1")
    with patch.object(Path, "rglob", return_value=iter([Path("test.so")])):
        with pytest.raises(RuntimeError, match="native libraries"):
            cls().has_ext_modules()
