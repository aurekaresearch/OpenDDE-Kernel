"""Exercise the generated ATen monitor, including a minority-chain interface."""
from pathlib import Path
import runpy
import shutil
import subprocess
import sys

import pytest

ROOT = Path(__file__).resolve().parents[2]
NATIVE = ROOT / "portable/native"
BUILD = runpy.run_path(str(NATIVE / "materialize.py"))


def test_chain_drift_host(tmp_path, monkeypatch):
    torch = pytest.importorskip("torch")
    compiler = shutil.which("clang++") or shutil.which("g++")
    if not compiler or sys.platform not in ("darwin", "linux"):
        pytest.skip("requires C++20 and LibTorch")
    out = tmp_path / "worker"
    BUILD["materialize"](ROOT / "a800/native", NATIVE / "images", 80, out)
    root = Path(torch.__file__).resolve().parent
    code = tmp_path / "test.cpp"
    code.write_text(r"""
#include "recycle_monitor.hpp"
int main(){
    // 131 tokens, last five in a second chain. One directed off-diagonal
    // block changes. A global sample is deliberately insensitive to it.
    if(recycle36::options()==3){
        // Two stable observations do not certify the next full-width pass.
        // Retain both full-width attempts, then reset state for seed two.
        recycle36::Protocol trial;
        trial.begin();
        unsigned step=0;
        for(double v:{0.,0.,.015,.015,.021})
            trial.check(++step,.002,v,recycle36::Mode::adapt);
        if(trial.completed || trial.current()!=10 || trial.stable)return 9;
        for(double v:{.01,.01,.02})
            trial.check(++step,.002,v,recycle36::Mode::adapt);
        if(trial.completed!=1 || trial.current()!=8 ||
           trial.terminal_masks[0]!=((1u<<4)|(1u<<7)))return 10;
        trial.begin();
        if(trial.current()!=10 || trial.stable || trial.terminal_masks[1])return 11;
        recycle36::Protocol relaxed;
        relaxed.begin();
        unsigned j=0;
        for(double v:{0.,0.,.031,.028,.038})
            relaxed.check(++j,.0008,v,recycle36::Mode::adapt);
        if(relaxed.current()!=10 || relaxed.completed || relaxed.stable)return 12;
        for(double z:{0.04,0.040001}){
            recycle36::Protocol test;
            test.begin();
            unsigned k=0;
            for(double v:{0.,0.,.02,z,z})test.check(++k,.001,v,recycle36::Mode::adapt);
            if(test.current()!=(z>0.04?10u:5u) || test.completed!=(z<=0.04))return 8;
        }
    }
    auto opt=at::TensorOptions().dtype(at::kFloat);
    auto ids=at::zeros({131},opt.dtype(at::kLong));
    auto s=at::ones({131,8},opt);
    auto z=at::ones({131,131,8},opt);
    for(unsigned index=0;index<2;index++){
        if(index)ids.slice(0,126).fill_(9);
        recycle36::Monitor m(ids,1280,std::getenv("REDRAW_TEST")?1280:128000);
        if(std::getenv("REDRAW_TEST") && index==0 && m.assess)return 13;
        for(unsigned k=1;k<=recycle36::rounds();k++){
            if(k==2 && std::getenv("REDRAW_TEST"))z.select(2,1).fill_(3);
            if(k==3 && !std::getenv("REDRAW_TEST"))z.slice(0,126).slice(1,0,126).select(2,1).fill_(std::getenv("STRONG_TEST")?1.25:1.0012);
            m.observe(k,s,z);
            unsigned expect=(std::getenv("REDRAW_TEST") && index && k>=2)?4u:0u;
            if(recycle36::state.protect[index]!=expect)return 2;
        }
        z.fill_(1);
    }
}
""")
    exe = tmp_path / "monitor"
    lib = str(root / "lib")
    subprocess.run([compiler, "-std=c++20", "-I"+str(root/"include"),
                    "-I"+str(out/"core/operators/shared"), "-I"+str(out/"core/model/shared"),
                    "-D_GLIBCXX_USE_CXX11_ABI="+str(int(torch.compiled_with_cxx11_abi())),
                    str(code), "-L"+lib, "-Wl,-rpath,"+lib, "-ltorch_cpu", "-lc10",
                    "-o", str(exe)], check=True)
    monkeypatch.setenv("ODE_OPTIONS375", "2")
    monkeypatch.setenv("OMP_NUM_THREADS", "1")
    rows = [s.split() for s in subprocess.check_output([exe], text=True).splitlines()]
    drift = [r for r in rows if r[0] == "DRIFT375"]
    local = [r for r in rows if r[0] == "CHAIN_DRIFT"]
    assert [int(r[2]) for r in drift if r[1] == "1"] == list(range(1, 6))
    assert [int(r[2]) for r in drift if r[1] == "2"] == list(range(1, 7))
    assert [r[1:5] for r in local] == [["2", str(k), "2", "32"] for k in range(3, 7)]
    mean, worst = float(local[0][6]), float(local[0][8])
    assert mean < .02 < 1.5 * worst
    assert float(drift[7][4]) == 1.5 * worst
    monkeypatch.setenv("ODE_OPTIONS375", "3")
    for strong in ("", "1"):
        if strong:
            monkeypatch.setenv("STRONG_TEST",strong)
        both = [s.split() for s in subprocess.check_output([exe], text=True).splitlines()]
        assert not any(r[0] in {"ASSEMBLY_DRIFT", "CHAIN_DRIFT"} for r in both)
        cap = 6 if strong else 5
        for seed in ("1","2"):
            assert [int(r[2]) for r in both if r[:2]==["DRIFT375",seed]] == list(range(1,cap+1))
        assert [r[1:] for r in both if r[0]=="STOPCHECK7"] == [[j, *([str(cap)]*3), "1"] for j in ("1","2")]
    monkeypatch.setenv("REDRAW_TEST","1")
    for choice in ("1","3"):
        monkeypatch.setenv("ODE_OPTIONS375",choice)
        output = subprocess.check_output([exe],text=True).splitlines()
        motion = [r.split() for r in output if r.startswith("PAIR_MOTION ")]
        assert all(row[1]=="2" for row in motion)
        assert [row[-1] for row in motion] == ["1"] + ["0"]*(4 if choice=="1" else 3)
    monkeypatch.delenv("ODE_OPTIONS375")
    monkeypatch.delenv("REDRAW_TEST")
    assert not subprocess.check_output([exe])
