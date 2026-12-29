"""Offline checks against the immutable worker inputs. No SDK or GPU required."""
import json
from pathlib import Path
import runpy

import pytest


ROOT = Path(__file__).resolve().parents[2]
REPO = ROOT.parents[1]
BUILDER = runpy.run_path(str(ROOT / "portable/native/materialize.py"))
PREDICT = "core/model/large-medium/prediction.inc"
HEADERS = {
    "core/operators/shared/plane_tiles.hpp": "e6ea61a14782f3521c2769384304b79435bbc2d046e0068e91ddcfdb65944c03",
    "core/model/large-medium/expanded_launch.hpp": "0439f648575fa01f28b4beb2dc71654b68cac387a8809a76c4e31732a73060e1",
    "core/model/large-medium/expanded_refine.hpp": "52292ecd87ecd42e63f643e01947d651b94bbdaf259ddd5e26b24780f82a3cff",
    "core/model/shared/b94_token.hpp": "71475fff90c18b62686c5769fccd8d2cc5056a3c0a0d9531ebf2acd8ef031d4a",
}


def test_capacity_transform():
    before = BUILDER["snapshot"](ROOT / "a800/native")
    after = dict(before)
    apply = BUILDER["capacity_code"]
    apply(after)
    assert before.keys() == after.keys()
    assert {k for k in after if after[k] != before[k]} == set(HEADERS) | {PREDICT}
    for name, digest in HEADERS.items():
        assert BUILDER["sha"](after[name]) == digest
    source = after[PREDICT]
    assert source.count(b"at::accelerator::emptyCache();") == before[PREDICT].count(
        b"at::accelerator::emptyCache();"
    ) + 1
    assert b'''clock304.mark("cleanup");
#ifdef ODE91_CUDA
        if(ordinal==0 && std::string_view(worker_family)=="large"){
            at::accelerator::emptyCache();''' in source
    with pytest.raises(ValueError, match="anchor"):
        apply(after)
    for invalid in (b"", before[PREDICT] * 2):
        with pytest.raises(ValueError, match="anchor"):
            apply({**before, PREDICT: invalid})


def test_unreviewed_inputs_rejected(tmp_path):
    (tmp_path / "modified").write_bytes(b"unknown")
    with pytest.raises(ValueError, match="not the reviewed native tree"):
        BUILDER["snapshot"](tmp_path)


@pytest.mark.parametrize("sm", [80, 90, 100, 120])
def test_dual_output_scope(sm, tmp_path):
    native = ROOT / "portable/native"
    tree = tmp_path/"worker"
    meta = BUILDER["materialize"](ROOT/"a800/native", native/"images", sm, tree)
    enabled = sm == 90
    assert meta["embedded"] == 17 + int(enabled) + 3 * int(sm == 80)
    for path in (tree/"build_runtime.py", tree/"runtime/cli.py", ROOT/"portable/ode_portable/native_dispatch.py"):
        assert meta["image_bank"] in path.read_text()
    for family in ("medium", "large"):
        cpp = (tree/f"core/operators/{family}/ta_driver.cpp").read_text()
        assert ("register23(245," in cpp) == enabled
        if enabled:
            assert '#ifndef COMPACT22\n        if((index==39 || index==52)' in cpp
            assert '#ifndef COMPACT22\n                if(op.index==39 || op.index==52)' in cpp
            if family == "large":
                assert cpp.index("tile_geometry::split_output(") < cpp.index("dual output ABI")
    h = tree/"core/operators/large-medium/range_images.inc"
    info = json.loads((tree/"kernels/attention/identity.json").read_bytes())
    assert ("hopper_output" in info["kernels"]) == enabled
    build = (tree / "build_runtime.py").read_text()
    assert ('if family=="medium":common+=["-DODE_HOPPER_LARGE"]' in build) == enabled
    if enabled:
        assert 'if family=="large":common+=["-DSTREAM_PAIR_BIAS","-DODE_HOPPER_LARGE"]' in build
        assert build.count("-DODE_HOPPER_LARGE") == 2
    assets = {"dual64": "dual64", "log_bias": "pack", "mixed": "mixed"}
    for name, stem in assets.items():
        assert (name in info["kernels"]) == (sm == 80)
        if sm == 80:
            decl = h.read_text().split(name+"_image[]={", 1)[1].split("};", 1)[0]
            code = bytes(int(x) for x in decl.strip().rstrip(",").split(","))
            assert code == (native/"ampere"/(stem+".cubin")).read_bytes()
            assert BUILDER["sha"](code) == info["kernels"][name]["cubin"]
    driver = (h.parent/"range_driver.inc").read_text()
    # Early stopping must not change the head layout or clear a suffix of
    # the output when the logical mask contains non-contiguous active slots.
    weights = (h.parent/"medium70.hpp").read_text()
    assert "recycle36::order(" not in weights
    assert "index_select(0,order)" not in weights and "index_select(1,order)" not in weights
    attention = (h.parent.parent/"parallel/attention.inc").read_text()
    assert "if(active375<16){" in attention
    assert "functions.at(247)" in attention and "&mask" in attention
    assert "part.count*4,active375/4,128" in attention
    assert "p.out+active375*64ull" not in driver
    assert ("configure_mixed(arm)" in driver) == (sm == 80)
    if sm == 80:
        assert driver.index("borrowed_input=a.ptr[0]") < driver.index('#include "projection.inc"')
        assert 'if(arm!="all5" || cp.active())return;' in driver
        for family in ("medium", "large"):
            init = (tree / f"core/operators/{family}/ta_driver.cpp").read_text()
            assert init.index("d.configure23(n);") < init.index("d.start117(n,destination);")
            assert init.index("d.start117(n,destination);") < init.index("d.program->localize(n,d.cp.size());")
        assert "void configure23(unsigned n) {\n        cp.open();" in driver
        assert 'recycle36::iteration(blocks23)>=base_passes' in driver
        verify = runpy.run_path(str(tree/"build_runtime.py"))["verify_attention"]
        verify(tree)
        (tree/"kernels/attention/mixed.cu").write_bytes(b"bad")
        with pytest.raises(ValueError, match="attention source changed"):
            verify(tree)
    if enabled:
        decl = h.read_text().split("dual_image[]={", 1)[1].split("};", 1)[0]
        image = bytes(int(x) for x in decl.strip().rstrip(",").split(","))
        assert image == (native/"hopper_output.cubin").read_bytes()
        assert BUILDER["sha"](image) == info["kernels"]["hopper_output"]["cubin"]
        verify = runpy.run_path(str(tree/"build_runtime.py"))["verify_attention"]
        verify(tree)
        (tree/"kernels/attention/hopper_output.cu").write_bytes(b"bad")
        with pytest.raises(ValueError):
            verify(tree)


@pytest.mark.parametrize("asset", ["hopper_output.cu", "hopper_output.cubin"])
def test_unreviewed_dual_asset(asset, monkeypatch):
    read = Path.read_bytes
    monkeypatch.setattr(Path, "read_bytes", lambda p: b"bad" if p.name==asset else read(p))
    with pytest.raises(ValueError, match="Hopper output source|img_dual"):
        BUILDER["hopper_output"]({}, {})


@pytest.mark.parametrize("entry", ["tm115", "mm115_512", "pt25"])
def test_projection_pipeline_matches_shipped_image(entry):
    native = ROOT / "portable/native"
    rebuild = runpy.run_path(str(native / "rebuild.py"))
    bank = native / "images"
    rows = json.loads((bank / "images.json").read_text())["rows"]
    original = (native / (entry + ".cu")).read_bytes()
    for sm in (90, 100, 120):
        row, = [r for r in rows if r["entry"] == entry and r["sm"] == sm]
        source = rebuild["cuda_source"](entry, sm)
        assert BUILDER["sha"](source) == row["source"]
        image = (bank / str(sm) / row["file"]).read_bytes()
        assert BUILDER["sha"](image) == row["sha256"]
        if sm == 90:
            assert source == f"#define BUILD_{entry}\n".encode() + (native / "sm90_int8.cu").read_bytes()
            assert b"wgmma.mma_async.sync.aligned.m64n128k32.s32.s8.s8" in source
            assert b"__CUDA_ARCH_FEAT_SM90_ALL" in source
            assert BUILDER["inspect_image"](image, row) <= 255
            continue
        if sm == 100:
            assert source == original
            continue
        assert b"(page%3)" in source and b"(st%3)" in source
        assert b"if(st<6)feed25(base,st+2" in source
        assert b"cp.async.wait_group 2;" not in source
        assert b"cp.async.wait_group 1;" in source
        assert b"cp.async.wait_group 0;" in source

@pytest.mark.parametrize("asset", ["dual64.cu", "mixed.cubin", "pack.cu"])
def test_reject_changed_ampere_asset(asset, monkeypatch):
    native = ROOT/"portable/native"
    mod = runpy.run_path(str(native/"ampere/ampere.py"))
    read = Path.read_bytes
    monkeypatch.setattr(Path, "read_bytes", lambda p: b"bad" if p == native/"ampere"/asset else read(p))
    header = b"parent"
    files = {
        "core/operators/large-medium/range_images.inc": header,
        "kernels/attention/identity.json": json.dumps({
            "header_sha256": mod["digest"](header), "kernels": {}
        }).encode(),
    }
    with pytest.raises(ValueError, match="unreviewed native"):
        mod["apply"](files, BUILDER["BANK"], BUILDER["dump"])


def test_ampere_schedule_report(tmp_path):
    """Exercise status parsing in the generated worker's own import namespace."""
    import subprocess
    import sys

    native = ROOT/"portable/native"
    tree = tmp_path/"worker"
    BUILDER["materialize"](ROOT/"a800/native", native/"images", 80, tree)
    script = r'''
import json
from pathlib import Path
from types import SimpleNamespace
from runtime.cli import native_report, schedule375

# The first seed reopens after cycle five and passes on cycle eight. The
# second seed stops on cycle five. Count the failed full-width pass as well.
def confirm(rejected=True):
    raw = {"OPTIONS375": [["3","8","5","17976","462","288"]],
           "STOPCHECK7": [["1","5","5","10",str(int(not rejected))],
                          ["1","8","8","8","1"], ["2","5","5","5","1"]],
           "JOINT117": [["off","128","624"]+["0"]*11],
           "FEED287": [["128","0","0"]], "DRIFT375": []}
    for seed, caps in [(1,[10,10,10,5,10,10,8,8]), (2,[10,10,10,5,5])]:
        for k, cap in enumerate(caps,1):
            pair = .021 if (seed,k)==(1,5) else .01
            raw["DRIFT375"].append([str(seed),str(k),"0" if k<3 else ".002",
                                   "0" if k<3 else str(pair),str(cap)])
    return schedule375(lambda key:raw.get(key,[]),128,3)
assert confirm()==[8,5]

# At constant MSA depth, three chains contribute three unordered interfaces.
# Recalculate decisions in the parser and reject a damaged native receipt.
for chains,protect in ((2,False),(3,True)):
    raw={"START":[[str(i),"128","1","1","6400"] for i in (101,102)],
         "OPTIONS375":[["1","10","10",*(["30720","0","192"] if protect else ["27400","770","192"])]],
         "DRIFT375":[[str(i),str(k),"0","0","10"]for i in (1,2)for k in range(1,11)],
         "PAIR_MOTION":[[str(i),str(k),"1280","6400",".4",str(int(protect))]
                        for i in (1,2)for k in range(2,7)],
         "JOINT117":[["off","128","960"]+["0"]*11], "FEED287":[["128","0","0"]]}
    def read():
        return schedule375(lambda key:raw.get(key,[]),128,1,chains)
    assert read()==[10,10]
    for field,wrong in [(0,"2"),(1,"3"),(2,"1"),(3,"6401"),(4,"nan"),(5,str(int(not protect)))]:
        row=raw["PAIR_MOTION"][0]
        old=row[field]
        row[field]=wrong
        try:
            read()
        except ValueError:
            pass
        else:
            raise AssertionError((field,wrong))
        row[field]=old
try:
    confirm(False)
except ValueError as e:
    assert "certificate" in str(e)
else:
    raise AssertionError("accepted an unstable terminal pass")

images = json.loads(Path("kernels/attention/identity.json").read_bytes())["kernels"]
pins = "MIXED_HASHES " + " ".join(images[n]["cubin"] for n in ("dual64", "log_bias", "mixed"))
hit = "MIXED_FULL 1536 1536 384"
disabled = "MIXED_FULL 0 0 1920"
for n, family in [(128, "small"), (129, "medium"), (2896, "large")]:
    req = SimpleNamespace(seeds=(101,102), seed_text="101,102", n=n)
    common = ["WEIGHTS 4483 93 342", "DEVICE 10 a b c 960",
              f"RANGE23 {n} 960 960 960 {'f'*64} {'0'*64}"]
    for i, seed in enumerate(req.seeds):
        common.extend([f"ROUTE {family} N={n} seeds=101,102", "GRAPH ok", "REFINER ok",
                       f"ORDER {seed} 10 0 1 2 3 4", "MSA 10", f"OUTPUT {seed} 5 5 5",
                       f"START {seed} {n} {str(i)*64}", f"END {seed} {str(i+2)*64}"])
    if family=="small":
        common.append("COMPACT22 960 858488832")
    def report(extra):
        return native_report("\n".join(common+extra+["CLOSED run"]), req)
    ok = [disabled] if family=="small" else [hit, pins]
    assert report(ok)["effective_cycles"] == [10,10]
    for wrong in [[], ok+ok, [hit], [hit, pins[:-1]], [disabled, pins],
                  [hit, pins] if family=="small" else [disabled]]:
        try:
            report(wrong)
        except ValueError as e:
            assert "mixed" in str(e)
        else:
            raise AssertionError(wrong)
    # Force ten passes for every option, without a chain-level probe.
    req.stock = {"sequences": [{"proteinChain": {"count": 1}}]}
    for choice in (1, 2, 3):
        opts = [f"OPTIONS375 {choice} 10 10 " + ("27400 770 192" if choice&1 else "0 0 0")]
        for seed in (1, 2):
            for k in range(1, 11):
                value = 0.1 if k >= 3 and choice&2 else 0
                opts.append(f"DRIFT375 {seed} {k} {value} {value} 10")
        if family == "small":
            opts.extend([f"JOINT117 off {n} 960" + " 0"*11, f"FEED287 {n} 0 0"])
        else:
            pages = (n*n + 524287)//524288
            cache = 256 + 48*516*14336
            opts.extend(["PRECISION207 5 10 0 0 0", f"FEED287 {n} 960 940",
                         f"JOINT117 five {n} 960 960 960 960 960 {960*pages} 240 "
                         f"{960*(2+3*pages)} {960*(4+pages)} {cache} {(516*n*n+255)//256*256} 2"])
        extra = [disabled] if family=="small" else [
            hit if choice==2 else "MIXED_FULL 1536 766 1154", pins]
        def check(rows):
            return native_report("\n".join(common+opts+rows+["CLOSED run"]), req, choice)
        assert check(extra)["effective_cycles"] == [10,10]
        try:
            check([hit,pins] if extra==[disabled] else [disabled])
        except ValueError as e:
            assert "mixed" in str(e)
        else:
            raise AssertionError((family, choice))
'''
    subprocess.run([sys.executable, "-B", "-c", script], cwd=tree, check=True)


def test_sm80_inputs_survive_community_export():
    files = set(json.loads((REPO / "packaging/community-source-files.json").read_bytes())["files"])
    directory = ROOT / "portable/native/ampere"
    module = directory / "ampere.py"
    required = {module, directory / "precision.inc"}
    for stem, _, _ in runpy.run_path(str(module))["IMAGES"].values():
        required.update(directory / (stem + suffix) for suffix in (".cu", ".cubin"))
    assert all(p.is_file() and p.relative_to(REPO).as_posix() in files for p in required)
