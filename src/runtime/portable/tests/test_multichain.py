"""Compile and exercise the CPU-only production entry, never a GPU worker."""
import json
import os
import runpy
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "a800/native"
BUILDER = runpy.run_path(str(ROOT / "portable/native/materialize.py"))
APPLY = runpy.run_path(str(ROOT / "portable/native/multichain.py"))["apply"]
Request = runpy.run_path(str(SRC / "runtime/request.py"))["Request"]


@pytest.fixture(scope="module")
def launcher(tmp_path_factory):
    out = tmp_path_factory.mktemp("entry")
    files = BUILDER["snapshot"](SRC)
    BUILDER["capacity_code"](files)
    BUILDER["row_projection_code"](files)
    BUILDER["configure_recycles"](files)
    APPLY(files)
    runpy.run_path(str(ROOT / "portable/native/atom_extent.py"))["apply"](files)
    runpy.run_path(str(ROOT / "portable/native/terminal_rows.py"))["apply"](files)
    runpy.run_path(str(ROOT / "portable/native/wide_rows.py"))["frontend"](files)
    with pytest.raises(ValueError):
        APPLY(dict(files))
    includes = set()
    for key, data in files.items():
        if key.startswith("core/") and ("/shared/" in key or key.endswith("/entry.cpp")):
            path = out / key
            includes.add(str(path.parent))
            path.parent.mkdir(exist_ok=True, parents=True)
            path.write_bytes(data)
    exe = out / "entry"
    cmd = ["c++", "-std=c++20", "-ffp-contract=off", *("-I"+i for i in sorted(includes)),
           str(out / "core/adapter/frontend/entry.cpp"), "-o", str(exe)]
    if sys.platform == "linux":
        cmd.extend(["-Werror=ignored-attributes", "-DODE72_CRYPTO3_ABI", "-lcrypto"])
    subprocess.run(cmd, check=True)
    return exe


def fixture(directory, counts, ids=None, *, identical=False, hits=False, ambiguous=False, size=18,
            alphabet="ACDEFGHIKLMNPQRSTVWY"):
    chains = []
    for i, copies in enumerate(counts):
        start = 0 if identical else i % len(alphabet)
        seq = (alphabet * (2 + size // len(alphabet)))[start:start+size]
        query = f">query\n{seq}\n"
        pair = query
        if hits:
            pair += f">sp|P12345|X_HUMAN\n-{seq[1:]}\n"
            if i < 2:
                tag = "HUMAN" if ambiguous else "MOUSE"
                pair += f">tr|Q12345|X_{tag}\n{seq[:-1]}-\n"
        p = directory / f"p{i}.a3m"
        u = directory / f"u{i}.a3m"
        p.write_text(pair)
        u.write_text(query + f">u\n--aa{seq[2:]}\n")
        chain = dict(count=copies, sequence=seq, pairedMsaPath=p.name, unpairedMsaPath=u.name)
        if ids and ids[i] is not None:
            chain["id"] = ids[i]
        chains.append({"proteinChain": chain})
    path = directory / "fixture.json"
    path.write_text(json.dumps([dict(name="controls", sequences=chains)]))
    return Request.read(path)


def invoke(exe, req, admit=False):
    args = req.command(SRC, "-", "CPU", "-", "run" if admit else "plan")[1:]
    return subprocess.run([exe, *(["--admit227"] if admit else []), *args],
                          env=dict(os.environ, ODE_RANK_PYTHON=sys.executable),
                          text=True, capture_output=True)


@pytest.mark.parametrize("counts,options", [
    ([1], {}), ([1, 1], dict(hits=True)), ([3], {}), ([1, 1, 1], dict(hits=True)),
    ([2, 1, 1], dict(ids=[["Z", "A2"], None, ["B"]], hits=True)),
    ([1, 1, 1, 1], dict(size=37)), ([1, 1, 1], dict(identical=True)),
    ([1]*11, {}), ([27], dict(size=7)),
])
def test_entry(launcher, tmp_path, counts, options):
    req = fixture(tmp_path, counts, **options)
    result = invoke(launcher, req)
    assert result.returncode == 0, result.stderr
    assert result.stdout.count("fields=118") == 2
    assert f" chains={sum(counts)} " in result.stdout
    assert f" N={req.n} " in result.stdout
    admitted = invoke(launcher, req, True)
    assert admitted.returncode == 0 and result.stdout.endswith(admitted.stdout)


@pytest.mark.parametrize("counts,size", [([1], 2033), ([3], 679), ([1], 2047), ([1], 2048), ([1], 2049)])
def test_padded_boundary_admission(launcher, tmp_path, counts, size):
    req = fixture(tmp_path, counts, size=size, alphabet="ACDEFGHIKLMNPQRSTV")
    result = invoke(launcher, req, True)
    assert result.returncode == 0, result.stderr
    assert f" N={req.n} " in result.stdout and f" chains={sum(counts)} " in result.stdout
    if req.n >= 2048:
        run = invoke(launcher, req)
        assert run.returncode == 0, run.stderr
        assert run.stdout.count("fields=118") == 2


def test_large_atom_plane(launcher, tmp_path):
    # 9 heavy atoms per residue plus terminal OXT. Retain both real MSA inputs.
    req = fixture(tmp_path, [1], size=1901, alphabet="K")
    result = invoke(launcher, req)
    assert result.returncode == 0, result.stderr
    assert result.stdout.count("fields=118") == 2
    assert "17110" in result.stdout


@pytest.mark.parametrize("n,m", [(2041,4081), (2047,4094), (2048,4096), (2049,4096), (2112,4096), (2624,4096), (2625,4095), (2849,4096), (2850,4096), (2881,4096), (2896,4096)])
def test_full_pitch_expansion(launcher, tmp_path, n, m):
    req = fixture(tmp_path, [1], size=n, alphabet="G"*(2*n-m)+"A"*(m-n))
    result = invoke(launcher, req, True)
    assert result.returncode == 0 and f" N={n} M={m} " in result.stdout, result.stderr
    if m == 4096:
        plan = invoke(launcher, req)
        assert plan.returncode == 0 and plan.stdout.count("fields=118") == 2, plan.stderr


def test_separate_capacity_guards(launcher, tmp_path):
    for n, alphabet in [(2049,"A"),(2897,"G")]:
        result = invoke(launcher, fixture(tmp_path, [1], size=n, alphabet=alphabet), True)
        assert result.returncode == 78 and not result.stdout
    req = fixture(tmp_path, [1], size=2047, alphabet="W")
    result = invoke(launcher, req, True)
    assert result.returncode == 78 and not result.stdout and "protein geometry" in result.stderr


@pytest.mark.parametrize("ids", [[["A"], ["A"], ["C"]], [["B"], [], ["C"]]])
def test_copy_identity(launcher, tmp_path, ids):
    result = invoke(launcher, fixture(tmp_path, [1]*3, ids), True)
    assert result.returncode == 1 and not result.stdout


def test_repeated_hits_still_check_every_digest(launcher, tmp_path):
    req = fixture(tmp_path, [1]*3, hits=True, ambiguous=True)
    result = invoke(launcher, req, True)
    assert result.returncode == 0
    # One hit from the third chain limits this species to one paired
    # row. The second hit on each other chain stays in the unpaired pool.
    assert invoke(launcher, req).stdout.count("depth=4 sampled=4 ") == 2
    with (tmp_path / "u2.a3m").open("a") as f:
        f.write("\n")
    result = invoke(launcher, req, True)
    assert result.returncode == 1 and not result.stdout


@pytest.mark.parametrize("counts", [[1, 1], [1, 2, 1], [2, 2], [1, 1, 1, 1]])
def test_repeated_species_depth(launcher, tmp_path, counts):
    req = fixture(tmp_path, counts, hits=True, ambiguous=True)
    result = invoke(launcher, req)
    assert result.returncode == 0, result.stderr
    assert result.stdout.count("depth=4 sampled=4 ") == 2


def test_species_cap_precedes_cleanup(launcher, tmp_path):
    req = fixture(tmp_path, [2, 1, 1])
    for i in range(3):
        with (tmp_path / f"p{i}.a3m").open("a") as f:
            f.write(">sp|P12345|X_BAC\n" + "A"*18 + "\n")
            f.write((">tr|Q12345|X_BAC\n" + "A"*18 + "\n") * 600)
    result = invoke(launcher, Request.read(req.job))
    assert result.returncode == 0, result.stderr
    # Paired: query + 600 raw (not deduplicated). Unpaired: one live.
    assert result.stdout.count("depth=602 sampled=602 ") == 2


def test_stock_species_permutation(launcher, tmp_path):
    # Equal keys have no stable-order contract. Test actual object sort,
    # including unrecognized headers, partition boundaries and long runs.
    np = pytest.importorskip("numpy")
    cpp = tmp_path / "order.cpp"
    cpp.write_text(r'''
#include "input.cpp"
int main(){
    size_t n;
    while(std::cin>>n){
        std::vector<size_t> ids(n);
        for(auto& label:ids)if(!(std::cin>>label))return 2;
        for(auto index:b59::species_permutation(ids))std::cout<<index<<' ';
        std::cout<<'\n';
    }
    return 0;
}
''')
    exe = tmp_path / "order"
    includes = sorted({p.parent for p in (launcher.parent / "core").rglob("*.hpp")})
    cmd = ["c++", "-std=c++20", *("-I"+str(i) for i in includes), str(cpp), "-o", str(exe)]
    if sys.platform == "linux":
        cmd.extend(["-DODE72_CRYPTO3_ABI", "-lcrypto"])
    subprocess.run(cmd, check=True)
    rng = np.random.default_rng(1729)
    labels = np.array(["", "B", "B0", "M", "X"], dtype=object)
    arrays = [rng.integers(0, keys, size=n)
              for n in [1, 15, 16, 17, 18, 31, 32, 33, 257, 601, 8193]
              for keys in [1, 2, len(labels)]]
    wire = "".join(f"{len(a)} " + " ".join(map(str, a)) + "\n" for a in arrays)
    rows = subprocess.check_output([exe], input=wire, text=True).splitlines()
    assert len(rows) == len(arrays)
    for ids, row in zip(arrays, rows):
        assert list(map(int, row.split())) == labels[ids].argsort().tolist()


@pytest.mark.parametrize("degree", [1, 2, 4, 8])
def test_python_plan_preserves_entity_pins_and_overrides(tmp_path, capsys, monkeypatch, degree):
    monkeypatch.syspath_prepend(str(ROOT))
    monkeypatch.syspath_prepend(str(ROOT / "portable"))
    from ode_portable.entry import main

    original = fixture(tmp_path, [2, 1, 1], hits=True)
    docs = json.loads(original.job.read_bytes())
    docs[0]["modelSeeds"] = [101, 102, 103, 104, 105]
    original.job.write_text(json.dumps(docs))
    req = Request.read(original.job, seeds="101,102")
    devices = ",".join(map(str, range(degree)))
    main(tmp_path, ["--devices", devices, "--cp", str(degree), "--target-sm", "80",
                    "--", "pred", "-i", str(req.job), "--seeds", "101,102", "--plan"])
    plan = json.loads(capsys.readouterr().out)
    assert plan["inputs"] == list(req.hashes)
    assert all(len(digests.split(":")) == 3 for digests in req.hashes[1:])
    assert plan["seeds"] == [101, 102] and plan["seed_parallel"] == 1
    assert plan["native_options_supported"] and plan["context_parallel"] == degree
    assert plan["n"] == 4 * 18 and not plan["gpu_executed"]


def test_actual_depth_not_padded_or_truncated_in_input(launcher, tmp_path):
    req = fixture(tmp_path, [1, 2, 1])
    for i, chain in enumerate(req.stock["sequences"]):
        p = chain["proteinChain"]
        q = (tmp_path / f"p{i}.a3m").read_text()
        (tmp_path / f"u{i}.a3m").write_text(q)
        assert q == ">query\n" + p["sequence"] + "\n"
    shallow = invoke(launcher, Request.read(req.job))
    assert shallow.returncode == 0 and shallow.stdout.count("depth=1 sampled=1 ") == 2
    # 1281 distinct, nongap aligned rows in the *second* (duplicated) entity.
    with (tmp_path / "u1.a3m").open("a") as f:
        for i in range(1281):
            row = "".join("AC"[(i >> j) & 1] for j in range(18))
            f.write(f">{i}\n{row}\n")
    deep = invoke(launcher, Request.read(req.job))
    assert deep.returncode == 0 and deep.stdout.count("depth=1282 sampled=1280 ") == 2


def test_tied_species_ranks_stay_native(launcher, tmp_path):
    req = fixture(tmp_path, [1, 1, 1])
    for i, tags in enumerate([("HUMAN", "MOUSE"), ("MOUSE", "HUMAN")]):
        with (tmp_path / f"p{i}.a3m").open("a") as f:
            for tag, aa in zip(tags, "AC"):
                f.write(f">sp|P12345|X_{tag}\n{aa * 18}\n")
    result = invoke(launcher, Request.read(req.job), True)
    assert result.returncode == 0, result.stderr
    plan = invoke(launcher, Request.read(req.job))
    assert plan.returncode == 0 and plan.stdout.endswith(result.stdout)


@pytest.fixture(scope="module")
def series_probe(launcher):
    # Compile the unchanged dispatch and real inspect/B63 calls; no model or CUDA.
    out = launcher.parent
    (out / "assets").symlink_to(SRC / "assets")

    def dispatch(path):
        raw = (SRC / "core/model" / path).read_text()
        return "namespace series20 {" + raw.split("namespace series20 {")[1].split("} // namespace series20")[0] + "}"

    code = dispatch("large-medium/prediction.inc")
    assert code == dispatch("small/prefix91.cpp")
    src = out / "probe.cpp"
    src.write_text('#include "input.cpp"\n#include <set>\n#include <sys/stat.h>\n' + code + r"""
int main(int argc, char** argv) {
    if (argc < 2 || std::string_view(argv[1]) != "--series-plan") return 2;
    auto family = std::filesystem::path(argv[0]).filename().string().substr(7);
    return series20::dispatch(argc, argv, true, family, [](unsigned,char**,bool){std::abort();});
}
""")
    includes = sorted({p.parent for p in (out / "core").rglob("*") if p.is_file()})
    cmd = ["c++", "-std=c++20", "-ffp-contract=off", *("-I"+str(i) for i in includes),
           str(src), "-o", str(out / "probe")]
    if sys.platform == "linux":
        cmd.extend(["-DODE72_CRYPTO3_ABI", "-lcrypto"])
    subprocess.run(cmd, check=True)
    for family in ("small", "medium", "large"):
        (out / ("worker-" + family)).symlink_to(out / "probe")
    return out


@pytest.mark.parametrize("sizes", [(85, 98), (214, 337, 414), (800, 806)])
def test_series_plan(series_probe, tmp_path, sizes, monkeypatch):
    from ode_portable import series
    from ode_portable.entry import main
    monkeypatch.setattr(series, "_installed", lambda *a: (None, series_probe, "probe", "CPU", None, {}))
    jobs = []
    for n in sizes:
        directory = tmp_path / str(n)
        directory.mkdir()
        jobs.append(str(fixture(directory, [1], size=n).job))
    jobs.append(jobs[0])
    out = tmp_path / "plan"
    main(tmp_path, ["--series", "--target-sm", "80", "--", "pred", "--plan", "-o", str(out),
                    *(s for path in jobs for s in ("-i", path))])
    state = json.loads((out / "series.json").read_text())
    assert state["validated"] and not state["gpu_executed"] and not state["completed"]
    assert [q["n"] for q in state["items"]] == [*sizes, sizes[0]]
    assert not list(out.glob("*/predictions"))


def test_stock_float_ranks_and_copy_order(launcher, tmp_path):
    """Non-adjacent ties, missing hits, copies and the 8192 crop boundary."""
    np = pytest.importorskip("numpy")
    cpp = tmp_path / "ranks.cpp"
    cpp.write_text(r'''
#include "input.cpp"
int main(){
    size_t n;
    while(std::cin>>n){
        std::vector<std::vector<size_t>> hits(n,std::vector<size_t>(3));
        for(auto& row:hits)for(auto& pos:row)if(!(std::cin>>pos))return 2;
        for(auto i:b59::reference_rank_order(hits,{1,2,1},4))std::cout<<i<<' ';
        std::cout<<'\n';
    }
}
''')
    exe = tmp_path / "ranks"
    includes = sorted({p.parent for p in (launcher.parent / "core").rglob("*.hpp")})
    cmd = ["c++", "-std=c++20", *("-I"+str(i) for i in includes), str(cpp), "-o", str(exe)]
    if sys.platform == "linux":
        cmd.extend(["-DODE72_CRYPTO3_ABI", "-lcrypto"])
    subprocess.run(cmd, check=True)
    rng = np.random.default_rng(211)
    cases = [np.array([[1, 8, 2], [2, 8, -1], [7, 2, 3], [9999, 2, 10001], [10000, 2, 10000]]),
             rng.integers(1, 12, (8193, 3))]
    wire = "".join(f"{len(a)} " + " ".join(map(str, a.flat)) + "\n" for a in cases)
    out = subprocess.check_output([exe], text=True, input=wire,
                                  env=dict(os.environ, ODE_RANK_PYTHON=sys.executable))
    for a, line in zip(cases, out.splitlines(), strict=True):
        rows = np.repeat(a, [1, 2, 1], axis=1)
        rank = np.sum(np.log(np.abs(rows.astype(np.float32)) + 1e-10), axis=1)
        assert list(map(int, line.split())) == np.argsort(rank).tolist()
