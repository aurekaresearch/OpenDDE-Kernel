import json
import sys
import os
import time
from pathlib import Path
import pytest
from ode_portable import rows
from ode_portable.entry import parse, main


def test_cp_cpu_slice():
    from ode_portable.row_worker import cpu_slice
    for allowed in (range(32,64), range(5,37,2), range(7), range(2)):
        for size in (2,4):
            used=set()
            for rank in range(size):
                part=cpu_slice(allowed,rank,size)
                assert 1 <= len(part) <= 4 and part <= set(allowed)
                if len(allowed) >= size:
                    assert not used.intersection(part)
                used.update(part)
    with pytest.raises(ValueError):
        cpu_slice(range(8),4,4)


def test_cp_process_exhaustion(tmp_path):
    log=tmp_path/"rank0.log"
    log.write_text("BlockingIOError: [Errno 11] Resource temporarily unavailable\n")
    with pytest.raises(RuntimeError,match="resource exhaustion"):
        rows.RankErrors(tmp_path,1)()


def test_first_oom(tmp_path):
    a,b=[tmp_path/f"rank{i}.log" for i in range(2)]
    monitor=rows.RankErrors(tmp_path,2)
    a.write_text("a warning: CUDA out of memory.\n")
    b.write_text("torch.OutOfMemoryError: CUDA out of m")
    monitor()
    with b.open("a") as f:
        f.write("emory. Tried to allocate 8 GiB.\n")
    monitor.next_poll=0
    with pytest.raises(RuntimeError,match="rank 1 CUDA out of memory"):
        monitor()


@pytest.mark.skipif(os.name!="posix",reason="requires process groups")
def test_peer_cleanup(tmp_path):
    cmds=[([sys.executable,"-I","-B","-c",
            f"import os,time;print(os.getpid(),flush=True);print({msg!r},flush=True);time.sleep(15)"],
            dict(os.environ)) for msg in ("blocked","torch.OutOfMemoryError: CUDA out of memory. test")]
    start=time.monotonic()
    with pytest.raises(RuntimeError,match="rank 1 CUDA out of memory"):
        rows.parallel._launch(cmds,tmp_path,observe=rows.RankErrors(tmp_path,2))
    assert time.monotonic()-start<12
    for i in range(2):
        pid=int((tmp_path/f"rank{i}.log").read_text().splitlines()[0])
        with pytest.raises(ProcessLookupError):
            os.kill(pid,0)

def test_row_plan(tmp_path,capsys,monkeypatch):
    base=Path(__file__).resolve().parents[2]
    f=tmp_path/'job.json'
    f.write_text(json.dumps([dict(name="rows",sequences=[dict(proteinChain=dict(
        count=3,sequence="AA",pairedMsaPath="seq",unpairedMsaPath="seq"))])]))
    (tmp_path/"seq").write_text(">query\nAA\n")
    archive=tmp_path/"untrusted.whl"
    args=["--cp-low-memory",str(archive),"--devices","3,1","--","pred","-i",str(f),"--plan"]
    with pytest.raises(ValueError,match="original local"):main(base,args)
    archive.write_bytes(b"mock untrusted archive")
    with pytest.raises(ValueError,match="original local"):main(base,args)
    monkeypatch.setattr(rows.pinned,"WHEEL_SHA256",rows.sha(archive))
    main(base,args)
    result=json.loads(capsys.readouterr().out)
    assert result["context_parallel"]==2 and result["seed_parallel"]==1 and not result["gpu_executed"]
    assert result["selected"]=="source-rows-v1" and result["n"]==6
    link=tmp_path/"link"
    link.symlink_to(archive)
    with pytest.raises(ValueError,match="original local"):rows.plan(link,2)
    with pytest.raises(ValueError):main(base,["--cp","4",*args])
    for option in (["--portable"],["--attn-compression"],["--early-stop"],["--target-sm","90"]):
        with pytest.raises(SystemExit):parse(option+args)
    for devices in ("2","0,1,2,3,4,5,6,7"):
        with pytest.raises(SystemExit):parse([arg if arg!="3,1" else devices for arg in args])

@pytest.mark.parametrize("degree",[2,4])
def test_row_receipts(degree):
    for rank in range(degree):
        calls=dict(rank=rank,size=degree,local_samples=125,global_samples=125,query_sharded_calls=25,
                   calls=25,replica_input_broadcasts=50,replica_output_broadcasts=26,
                   query_attention_calls=1,query_output_gather_bytes=2)
        work=dict(msa=dict(row_owned_block_calls=40),transition=dict(
            scope="owned_valid_BF16_transition_original_LN_existing_single_card_member"))
        def msg(tag,row):return "OPENDDE_KERNEL_"+tag+"="+json.dumps(row)+"\n"
        log=msg("INTEGRATION",dict(status="selected",cp=degree,profile="source-rows-v1",backend="opendde_kernel"))
        log+=msg("CP_DIFFUSION_MEMBER",dict(status=dict(active="source-row-owned",fallbacks=0)))
        log+=2*(msg("CP_SAMPLE_SHARD",calls)+msg("CP_WORK_SHARING",work))
        assert rows.validate_rank(log,rank,degree)["rank"]==rank
        for needle in ("query_sharded_calls","local_samples","CP_WORK_SHARING","source-row-owned","source-rows-v1"):
            with pytest.raises((KeyError,ValueError)):
                rows.validate_rank(log.replace(needle,"broken",1),rank,degree)
