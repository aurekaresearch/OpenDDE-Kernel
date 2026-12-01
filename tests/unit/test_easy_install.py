"""The download bundle must be complete and install only into a private environment."""
import hashlib
import json
import runpy
import zipfile
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
SETUP = runpy.run_path(str(ROOT / "scripts/setup_inference.py"))


def test_citation_identifies_the_packaged_version():
    version = runpy.run_path(str(ROOT / "src/opendde_kernel/_version.py"))["__version__"]
    citation = (ROOT / "CITATION.cff").read_text().splitlines()
    assert [line for line in citation if line.startswith("version:")] == [f'version: "{version}"']
    manifest = json.loads((ROOT / "runtime/manifest.json").read_text())
    assert any(w["filename"].startswith(f"opendde_kernel-{version}-") for w in manifest["wheels"])


def test_bundled_wheels_match_the_manifest():
    manifest = json.loads((ROOT / "runtime/manifest.json").read_text())
    paths = SETUP["verify_wheels"](ROOT, manifest)
    assert len(paths) == 2
    assert any(p.name.startswith("opendde_kernel-") for p in paths)
    assert any(p.name.startswith("opendde-") for p in paths)
    allowed = json.loads((ROOT / "packaging/community-source-files.json").read_text())["files"]
    assert all(p.relative_to(ROOT).as_posix() in allowed for p in paths)


def test_bundle_python_matches_current_source_and_paired_consumer():
    manifest=json.loads((ROOT/'runtime/manifest.json').read_text())
    kernel=next(p for p in SETUP['verify_wheels'](ROOT,manifest) if p.name.startswith('opendde_kernel-'))
    with zipfile.ZipFile(kernel) as z:
        for module in ('opendde_kernel','lifernel'):
            for source in (ROOT/'src'/module).rglob('*.py'):
                assert z.read(source.relative_to(ROOT/'src').as_posix())==source.read_bytes()
        assert hashlib.sha256(z.read('opendde_kernel/lib/lifernel_cuda.so')).hexdigest()==manifest['native_core_sha256']
    assert manifest['consumer_source']=='65b0ac5dcf1e6725ce5ce52cff1b6390a7942937'


@pytest.mark.parametrize("filename", ["../unsafe.whl", "/unsafe.whl", "wrong.zip"])
def test_installer_rejects_unsafe_artifacts(tmp_path, filename):
    with pytest.raises(ValueError, match="filename"):
        SETUP["verify_wheels"](tmp_path, {"wheels": [{"filename": filename}]})


def test_corrupt_artifact_stops_before_environment_creation(tmp_path):
    (tmp_path / "runtime").mkdir()
    (tmp_path / "runtime/wrong.whl").write_bytes(b"damaged")
    with pytest.raises(ValueError, match="damaged"):
        SETUP["verify_wheels"](tmp_path, {"wheels": [{
            "filename": "wrong.whl", "sha256": hashlib.sha256(b"expected").hexdigest()}]})


def test_installation_uses_private_python_and_checks_dependencies(tmp_path):
    prefix = tmp_path / "private-env"
    commands = SETUP["installation_commands"](Path("uv"), prefix, [Path("one.whl"), Path("two.whl")])
    assert commands[0] == [Path("uv"), "venv", "--python", "3.14", "--seed", prefix]
    for command in commands[1:]:
        assert "--system" not in command and "--break-system-packages" not in command
        assert command[command.index("--python")+1] == prefix / "bin/python"
    assert commands[-1][1:3] == ["pip", "check"]
    assert "--no-deps" not in commands[2]


def test_non_linux_machine_is_rejected_before_download(monkeypatch):
    monkeypatch.setattr(SETUP["platform"], "system", lambda: "Darwin")
    with pytest.raises(SystemExit) as error:
        SETUP["main"]([])
    assert error.value.code == 2


def test_interrupted_environment_creation_can_resume(tmp_path,monkeypatch):
    create=SETUP['create_owned_environment'];calls=[]
    def interrupted(command):
        calls.append(command)
        (tmp_path/'env'/'partial').write_text('owned partial state')
        raise OSError('injected interruption')
    monkeypatch.setitem(create.__globals__,'run',interrupted)
    command=['uv','venv',tmp_path/'env']
    with pytest.raises(OSError):create(tmp_path/'env','profile',command)
    assert json.loads((tmp_path/'env/opendde-install.json').read_text())['state']=='creating'
    monkeypatch.setitem(create.__globals__,'run',lambda command:calls.append(command))
    create(tmp_path/'env','profile',command)
    assert '--allow-existing' in calls[-1]
    assert json.loads((tmp_path/'env/opendde-install.json').read_text())['state']=='installing'


def test_environment_creation_does_not_adopt_unowned_directory(tmp_path):
    with pytest.raises(ValueError,match='not installer-owned'):
        SETUP['create_owned_environment'](tmp_path,'profile',['uv','venv',tmp_path])


def test_common_asset_corruption_is_rejected_without_replacement(tmp_path):
    data=runpy.run_path(str(ROOT/'scripts/prepare_data.py'))
    asset=tmp_path/'asset';asset.write_bytes(b'original')
    data['verify_asset'](asset,hashlib.sha256(b'original').hexdigest())
    with pytest.raises(OSError,match='checksum mismatch'):
        data['verify_asset'](asset,hashlib.sha256(b'different').hexdigest())
    assert asset.read_bytes()==b'original'


def test_corrupt_existing_common_asset_stops_before_download(tmp_path,monkeypatch):
    data=runpy.run_path(str(ROOT/'scripts/prepare_data.py'))
    main=data['main'];globals_=main.__globals__
    monkeypatch.setitem(globals_,'FILES',('one.dat',))
    monkeypatch.setitem(globals_,'EXPECTED_SHA256',{'one.dat':hashlib.sha256(b'correct').hexdigest()})
    (tmp_path/'common').mkdir();asset=tmp_path/'common/one.dat';asset.write_bytes(b'wrong')
    monkeypatch.setattr(globals_['urllib'].request,'urlopen',lambda *a,**k:pytest.fail('must not replace existing data'))
    with pytest.raises(OSError,match='checksum mismatch'):main(['--root',str(tmp_path)])
    assert asset.read_bytes()==b'wrong'


def test_bioir_packaging_preserves_operators_licenses_and_binary_tag(tmp_path):
    package = runpy.run_path(str(ROOT / "scripts/package_bioir_operators.py"))
    source = tmp_path / "original.whl"
    prefix = "bionemo_ir-0.2.1.dist-info/"
    with zipfile.ZipFile(source, "w") as archive:
        archive.writestr(prefix + "METADATA", "Metadata-Version: 2.1\nName: bionemo-ir\nVersion: 0.2.1\nSummary: Original\nRequires-Dist: triton<3.9\n\nDescription")
        archive.writestr(prefix + "WHEEL", "Wheel-Version: 1.0\nRoot-Is-Purelib: false\nTag: cp312-abi3-manylinux_2_34_x86_64\n")
        archive.writestr(prefix + "entry_points.txt", "service = bionemo_ir.service:main")
        archive.writestr(prefix + "licenses/LICENSE", "upstream license text")
        archive.writestr("bionemo_ir/operator.py", "unchanged operator")
        archive.writestr("bionemo_ir/native.so", b"unchanged binary")
    output = tmp_path / "bionemo_ir-0.2.1+opendde1-cp312-abi3-manylinux_2_34_x86_64.whl"
    receipt = package["repack"](source, output)
    assert receipt["unchanged_payload_files"] == 2
    with zipfile.ZipFile(output) as archive:
        new = "bionemo_ir-0.2.1+opendde1.dist-info/"
        assert archive.read("bionemo_ir/operator.py") == b"unchanged operator"
        assert archive.read("bionemo_ir/native.so") == b"unchanged binary"
        assert archive.read(new + "licenses/LICENSE") == b"upstream license text"
        assert b"cp312-abi3-manylinux_2_34_x86_64" in archive.read(new + "WHEEL")
        assert b"Requires-Dist: triton==3.9.0" in archive.read(new + "METADATA")
        assert not any(n.endswith("entry_points.txt") for n in archive.namelist())
    with pytest.raises(ValueError, match="ABI tag"):
        package["repack"](source, tmp_path / "bionemo_ir-0.2.1+opendde1-py3-none-any.whl")
