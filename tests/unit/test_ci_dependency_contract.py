"""The CPU workflow must provision the dependencies used by its test suite."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def test_cpu_workflow_installs_declared_numpy_test_dependency():
    requirements = (ROOT / "requirements/test.txt").read_text().splitlines()
    assert any(line.startswith("numpy>=") for line in requirements)
    workflow = (ROOT / ".github/workflows/cpu.yml").read_text()
    assert "pip install -r requirements/test.txt" in workflow
    assert "https://download.pytorch.org/whl/cpu" in workflow
    assert "python -m pytest -q -p no:cacheprovider tests/unit" in workflow
    assert "continue-on-error" not in workflow
    assert any(line.startswith('triton>=') and 'linux' in line for line in requirements)


def test_cpu_workflow_builds_and_exercises_the_delivered_package():
    workflow = (ROOT / ".github/workflows/cpu.yml").read_text()
    assert "export_community_source.py" in workflow
    assert "python -m build --sdist" in workflow
    assert "python -m build --wheel" in workflow
    assert "python -m opendde_kernel.demo" in workflow
    assert "public-source/tests/unit" in workflow
