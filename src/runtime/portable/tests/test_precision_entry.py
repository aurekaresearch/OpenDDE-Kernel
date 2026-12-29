"""Check the installed single-job contract without a GPU or model import."""
import pytest

from ode_portable import entry


@pytest.mark.parametrize("flags", [
    [], ["--early-stop"], ["--attn-compression"], ["--attn-compression", "--early-stop"],
])
@pytest.mark.parametrize("option", ["--plan", "--checkpoint"])
@pytest.mark.parametrize("key,value", [
    ("ODE_JOINT117", "off"), ("ODE_JOINT117", "last5"), ("ODE_OPTIONS375", "3"),
])
def test_private_schedule_fails_before_io(tmp_path, monkeypatch, key, value, option, flags):
    monkeypatch.delenv("ODE_OPTIONS375", raising=False)
    monkeypatch.delenv("ODE_JOINT117", raising=False)
    monkeypatch.setenv(key, value)
    argv = [*flags, "--", "pred", "-i", "unread", "-o", "out", option]
    if option == "--checkpoint":
        argv.append("unread-weights")
    monkeypatch.setattr(entry.Request, "read", lambda *a: pytest.fail("opened input"))
    monkeypatch.setattr(entry.device, "query", lambda *a: pytest.fail("opened CUDA"))
    with pytest.raises(ValueError, match="unset " + key):
        entry.main(tmp_path, argv)


@pytest.mark.parametrize("flags,value", [([], None), ([], "all5"), (["--portable"], "off")])
def test_default_and_portable_routes_preserved(tmp_path, monkeypatch, flags, value):
    monkeypatch.delenv("ODE_OPTIONS375", raising=False)
    monkeypatch.delenv("ODE_JOINT117", raising=False)
    if value is not None:
        monkeypatch.setenv("ODE_JOINT117", value)

    def reached_inputs(*args):
        raise FileNotFoundError("ordinary input handling")

    monkeypatch.setattr(entry.Request, "read", reached_inputs)
    with pytest.raises(FileNotFoundError, match="ordinary input handling"):
        entry.main(tmp_path, [*flags, "--", "pred", "-i", "unread", "--plan"])


@pytest.mark.parametrize("depths,drift,expected", [
    ([10, 10], [], "Neither seed"),
    ([6, 10], ["DRIFT375 1 6 0.001 0.04 6"], ""),
    ([6, 10], ["DRIFT375 1 6 0.02 0.02 6"], ""),
    ([6, 10], ["DRIFT375 1 5 0.9 0.9 6", "DRIFT375 1 6 0.001 0.03 6"], ""),
    ([10, 6], ["DRIFT375 2 6 0.0011 0.03 6"], "exceeded"),
    ([6, 6], ["DRIFT375 1 6 0.001 0.041 6"], "exceeded"),
])
def test_notice_only_for_completed_combined_runs(depths, drift, expected):
    state = dict(completed=True, compression=True, early_stop=True, cycles=10,
                 effective_cycles=depths, worker_lines=drift)
    text = entry._combined_notice(state)
    assert (expected in text) if expected else (not text)
    for field in ("completed", "compression", "early_stop"):
        assert not entry._combined_notice({**state, field: False})


def test_unavailable_diagnostic_is_nonfatal(tmp_path, capsys):
    entry._notify_combined(tmp_path)
    (tmp_path / "run.json").write_text("{")
    entry._notify_combined(tmp_path)
    assert not capsys.readouterr().err


def test_combined_notice_counts_actual_heads():
    state = dict(completed=True, compression=True, early_stop=True, cycles=10,
                 effective_cycles=[10, 10], worker_lines=[])
    for heads, text in [(30720, "full attention"), (30056, "was compressed")]:
        assert text in entry._combined_notice(dict(state, attention_heads_executed=heads))
    assert "compressed" not in entry._combined_notice(state)
