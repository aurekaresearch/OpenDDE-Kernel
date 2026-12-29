"""Pin the last-use boundary and the host-template contract in generated workers."""
from pathlib import Path
import runpy

import pytest

ROOT = Path(__file__).resolve().parents[2]
NATIVE = ROOT / "portable/native"
BUILD = runpy.run_path(str(NATIVE / "materialize.py"))
EDIT = runpy.run_path(str(NATIVE / "input_lifetime.py"))["apply"]
PRED = "core/model/large-medium/prediction.inc"
POST = "core/model/large/post92.inc"
PENDING = "core/model/large/b109_expand.hpp"
RETIRE = "core/engine/large/retire.hpp"


@pytest.mark.parametrize("sm", [80, 90, 100, 120])
def test_template_contract(sm, tmp_path):
    dst = tmp_path / "worker"
    meta = BUILD["materialize"](ROOT / "a800/native", NATIVE / "images", sm, dst)
    files = {key: (dst / key).read_bytes() for key in (PRED, POST, PENDING, RETIRE)}
    for name, data in files.items():
        assert BUILD["sha"](data) == meta["sources"][name]
    check_auxiliary_storage(dst, meta)
    code = files[PRED].decode()
    assert code.count("DIRECT_REL ") == 1
    assert code.index("auto relative=b77::relative(position);") < code.index('f.erase("relp")')
    assert "DIRECT_REL " not in (dst / "core/model/small/prefix91.cpp").read_text()
    assert code.index('f.erase("relp")') < code.index('auto r=owner->stack.run_template(ops,w,f,z);')
    assert code.index('auto r=owner->stack.run_template(ops,w,f,z);') < code.index('field=src;')
    assert 'if(first_template)' in code
    assert b'value_in_trunk.is_same(value)' in files[POST]
    pending = files[PENDING].decode()
    check = pending.split('const bool dist=kv.first==')[1].split('continue;')[0]
    for key in ("template_distogram", "template_unit_vector",
                "template_pseudo_beta_mask", "template_backbone_frame_mask"):
        assert key in check and key in code and key.encode() in files[RETIRE]
    for token in ("v.is_cpu()", "v.is_contiguous()", "v.scalar_type()==at::kFloat",
                  "v.sizes().equals(shape)", "shape{4,n,n}", "dist?39:3"):
        assert token in check
    assert 'v.device()==dev' in pending and 'B109 residue field' in pending
    assert b'auto rel=b77::relative(x)' in files[RETIRE]
    with pytest.raises(ValueError):
        EDIT(files)


def test_device_input_scope():
    prepare = runpy.run_path(str(NATIVE / "input_lifetime.py"))["prepare_inputs"]
    stock = BUILD["snapshot"](ROOT / "a800/native")
    host = b'''        f=upload(std::move(f),d);
        f.emplace("relp",host76::positions(job.fields).to(d));'''
    files = stock.copy()
    prepare(files)
    assert [k for k in files if files[k]!=stock[k]] == [PRED]
    prefix, suffix = stock[PRED].split(host)
    replacement = files[PRED][len(prefix):-len(suffix)]
    assert replacement.startswith(b"#ifdef ODE91_CUDA\n")
    assert replacement.endswith(b"#else\n"+host+b"\n#endif")
    assert b"count_nonzero(dist.view(at::kInt))" in replacement
    assert b"at::equal(relative.cpu(),host76::positions(job.fields))" in replacement
    for bad in (files[PRED],stock[PRED]*2,b""):
        with pytest.raises(ValueError):
            prepare({PRED:bad})


def test_recycle_uses_fresh_output_before_retiring_input(tmp_path):
    dst = tmp_path / "worker"
    BUILD["materialize"](ROOT / "a800/native", NATIVE / "images", 80, dst)
    normalizer = (dst / "core/model/large/a105_cycle.hpp").read_text()
    normalization = normalizer.split("T norm_z(", 1)[1].split("T templates(", 1)[0]
    assert "auto dst=at::empty_like(z);" in normalization
    assert normalization.index("ptr(dst)") < normalization.index("return dst;")
    cycle = (dst / "core/operators/large/a88_recycle.hpp").read_text()
    stages = (
        "auto normalized=normalize(z);",
        "z=T{};",
        'auto update=mm(normalized,"linear_no_bias_z_cycle");',
        "normalized=T{};",
        "z=zi+update;",
    )
    positions = [cycle.index(step) for step in stages]
    assert positions == sorted(positions)


def check_auxiliary_storage(dst, meta):
    """Check actual materialized sources, including the unleased CP1 fallback."""
    patch = runpy.run_path(str(NATIVE / "auxiliary_storage.py"))
    keys = ("ENGINE", "PRED", "CYCLE", "TEMPLATE", "OPM", "PAIR", "RECYCLE", "TM")
    files = {patch[k]: (dst / patch[k]).read_bytes() for k in keys}
    for name, data in files.items():
        assert BUILD["sha"](data) == meta["sources"][name]
    recycle = files[patch["RECYCLE"]].decode()
    steps = ("z=zi+update;", "auto temp=tm(z);", "visit(temp);",
             "if(medium && z.numel()>INT32_MAX)", "z.storage().unique()",
             "!z.is_alias_of(zi) && !z.is_alias_of(temp)", "at::add_out(z,z,temp);",
             "z._version()==before+1", "temp._version()==contribution",
             "T ids=pool.draw();", "mm(dense(f,ids),")
    offsets = [recycle.index(step) for step in steps]
    assert offsets == sorted(offsets)
    assert recycle.count("at::add_out(z,z,temp);") == 1
    engine = files[patch["ENGINE"]].decode()
    assert "driver.refiner_degree()==1 && scratch.defined()" in engine
    gate = ("(z.numel()>(1LL<<31) || (scratch.defined() && scratch.nbytes()"
            ">=2ULL*((z.size(0)+15)/16*16)*((z.size(0)+15)/16*16)*1024))")
    assert engine.count(gate) == 2
    assert f"if(driver.refiner_degree()>1 || {gate})" in engine
    assert f"if({gate} && driver.refiner_degree()==1 && scratch.defined())" in engine
    # Neither routine may borrow a live alias. Ordinary allocations remain
    # available when the arena cannot hold both planes.
    assert "template scratch not exclusive" in engine and "MSA loan leaked" in engine
    assert "if(bytes->numel()>=4*plane)" in files[patch["TM"]].decode()
    assert "return cycle.templates(weights,fields,z);" in engine
    template = files[patch["TEMPLATE"]].decode()
    assert "x.view(at::kInt).any().logical_not()" in template
    assert "zero(dist),zero(beta),zero(unit),zero(back)" in template
    assert "count_nonzero(" not in template
    assert template.index("norm.reset();") < template.index("stack(g,std::move(v),row)")
    assert "at::mm_out(dst,activation.view({n*n,64}),weight.t());" in template
    opm = files[patch["OPM"]].decode()
    assert "if(!consume)return out/denominator;" in opm
    assert opm.index("out.div_(denominator);") < opm.index("return {m,residual_opm(")
    pair = files[patch["PAIR"]].decode()
    assert pair.index("at::add_out(d,z,d);") < pair.index("z.copy_(d.transpose(0,1));")
    assert pair.index("at::add_out(z,z,d);") < pair.index("owner(3);")
    assert pair.index("if(loan.bank.defined())") < pair.index("z=(z+delta).transpose(0,1).contiguous();")
    with pytest.raises(ValueError):
        patch["apply"](files)
