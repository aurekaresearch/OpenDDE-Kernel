"""Package tags and loader ABI contracts describe the same six cells."""
import json
import runpy
import zipfile
from pathlib import Path

ROOT = Path(__file__).parents[2]


def test_gluon_barrier_compatibility_preserves_the_builtin():
    from types import SimpleNamespace
    from opendde_kernel.runtime.triton_compatibility import gluon_cta_barrier
    old, new = lambda: None, lambda: None
    assert gluon_cta_barrier(SimpleNamespace(thread_barrier=old)) is old
    assert gluon_cta_barrier(SimpleNamespace(thread_barrier=old, barrier=new)) is new


def test_companion_wheel_tags_and_dependency_contracts(tmp_path):
    matrix = json.loads((ROOT/"packaging/inference-six.json").read_text())
    build = runpy.run_path(str(ROOT/"scripts/build_native_companion.py"))["make_wheel"]
    assert len(matrix["cells"]) == 6
    for cell in matrix["cells"]:
        row = build(b"test-core", tmp_path, cell, matrix["kernel_version"])
        with zipfile.ZipFile(tmp_path/row["filename"]) as archive:
            name, = [n for n in archive.namelist() if n.endswith("native_abi.json")]
            contract = json.loads(archive.read(name))
            assert contract["python"] == cell["python"]
            assert contract["torch"] == cell["torch"]
            assert contract["cuda_runtime"] == cell["cuda"]
            metadata_name, = [n for n in archive.namelist() if n.endswith("/METADATA")]
            metadata = archive.read(metadata_name).decode()
            assert "Requires-Python: ==" + cell["python"] + ".*" in metadata
            assert "Requires-Dist: torch==" + cell["torch"].split("+")[0] in metadata
            assert any(n.endswith("/licenses/LICENSE") for n in archive.namelist())


def test_release_artifact_inventory_covers_each_native_profile():
    matrix = json.loads((ROOT/"packaging/inference-six.json").read_text())
    inventory = json.loads((ROOT/"packaging/inference-six-artifacts.json").read_text())
    artifacts = inventory["artifacts"]
    assert len(artifacts) == 10
    assert len({a["filename"] for a in artifacts}) == 10
    for a in artifacts:
        assert len(a["sha256"]) == 64 and int(a["sha256"], 16) >= 0
        assert a["bytes"] > 0
    for cell in matrix["cells"]:
        python_tag = "cp"+cell["python"].replace(".", "")
        expected = cell["native_package"].replace("-", "_")+"-"+matrix["kernel_version"]+"-"+python_tag+"-"+python_tag+"-linux_x86_64.whl"
        assert expected in {a["filename"] for a in artifacts}


def test_bioir_cuda12_metadata_does_not_require_cuda13_bindings(tmp_path):
    repack = runpy.run_path(str(ROOT/"scripts/package_bioir_operators.py"))["repack"]
    source = tmp_path/"upstream.whl"
    with zipfile.ZipFile(source, "w") as archive:
        archive.writestr("bionemo_ir-0.2.1.dist-info/METADATA", "Name: bionemo-ir\nVersion: 0.2.1\nSummary: upstream\n")
        archive.writestr("bionemo_ir-0.2.1.dist-info/WHEEL", "Tag: cp312-abi3-manylinux_2_34_x86_64\n")
        archive.writestr("bionemo_ir/operator.py", "# unchanged\n")
    for family, binding_version in (("cu12", "12.9.4"), ("cu13", "13.4.4")):
        output = tmp_path/("bionemo_ir-0.2.1+opendde"+family+"-cp312-abi3-manylinux_2_34_x86_64.whl")
        repack(source, output, family)
        with zipfile.ZipFile(output) as archive:
            name, = [n for n in archive.namelist() if n.endswith("/METADATA")]
            metadata = archive.read(name).decode()
            assert "Requires-Dist: cuda-python=="+binding_version in metadata
            assert archive.read("bionemo_ir/operator.py") == b"# unchanged\n"
