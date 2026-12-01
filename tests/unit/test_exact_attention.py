import sys
from types import SimpleNamespace

import pytest

from opendde_kernel.ops import exact_attention
from opendde_kernel.ops.exact_attention import (
    _METADATA_SCHEDULE_CACHE,
    ExactAttentionSchedule,
    _metadata_cache_key,
    _schedule_from_metadata,
    cached_exact_attention_schedule,
    select_exact_attention_schedule_for_contiguous_geometry,
    exact_attention_available,
    exact_attention_library_paths,
)


def test_packaged_exact_paths_are_resolved_without_loading_cuda(monkeypatch, tmp_path):
    core = tmp_path / "core.so"
    metadata = tmp_path / "metadata.so"
    monkeypatch.setenv("LIFERNEL_EXACT_ENDING_LIBRARY", str(core))
    monkeypatch.setenv("LIFERNEL_EXACT_METADATA_LIBRARY", str(metadata))
    assert exact_attention_library_paths() == (core.resolve(), metadata.resolve())
    assert not exact_attention_available()
    core.touch()
    metadata.touch()
    assert exact_attention_available()


@pytest.mark.parametrize(
    ("metadata", "expected"),
    [
        ((24, 15, 1, 0, 0, 0), ExactAttentionSchedule(2, 32)),
        ((24, 17, 1, 0, 0, 0), ExactAttentionSchedule(2, 32)),
        ((21, 11, 1, 0, 0, 13), ExactAttentionSchedule(2, 128)),
        ((23, 11, 1, 0, 0, 19), ExactAttentionSchedule(2, 128)),
        ((31, 17, 1, 0, 0, 15), ExactAttentionSchedule(3, 32)),
        ((31, 15, 1, 0, 0, 17), ExactAttentionSchedule(3, 32)),
        ((24, 11, 8, 4, 260_608, 7), None),
    ],
)
def test_schedule_from_metadata(metadata, expected):
    assert _schedule_from_metadata(metadata) == expected


@pytest.mark.parametrize(
    "schedule", [ExactAttentionSchedule(2, 32), ExactAttentionSchedule(3, 32), None]
)
def test_cached_schedule_distinguishes_unprobed_from_fallback(tmp_path, schedule):
    arguments = {
        "metadata_library_path": tmp_path / "metadata.so",
        "device": "cuda:0",
        "dtype": "bf16",
        "batches": 64,
        "keys": 800,
        "queries": 800,
        "head_dim": 32,
    }
    key = _metadata_cache_key(**arguments)
    _METADATA_SCHEDULE_CACHE.pop(key, None)
    assert cached_exact_attention_schedule(**arguments) == (False, None)
    _METADATA_SCHEDULE_CACHE[key] = schedule
    assert cached_exact_attention_schedule(**arguments) == (True, schedule)
    _METADATA_SCHEDULE_CACHE.pop(key, None)


def test_shape_selector_queries_once_and_caches(monkeypatch, tmp_path):
    library = tmp_path / "metadata.so"
    calls = []

    def query_contiguous_spec(anchor, batches, keys, queries):
        calls.append((anchor, batches, keys, queries))
        return [24, 17, 1, 0, 0, 0]

    fake_torch = SimpleNamespace(
        ops=SimpleNamespace(
            lifernel_splitk_probe=SimpleNamespace(
                query_contiguous_spec=query_contiguous_spec
            )
        )
    )
    monkeypatch.setitem(sys.modules, "torch", fake_torch)
    monkeypatch.setattr(
        exact_attention,
        "_load_one_library",
        lambda path, _loaded, _description: path,
    )
    anchor = SimpleNamespace(device="cuda:0", dtype="bf16")
    arguments = {
        "anchor": anchor,
        "metadata_library_path": library,
        "batches": 6_012,
        "keys": 501,
        "queries": 167,
        "head_dim": 32,
    }
    key = _metadata_cache_key(
        metadata_library_path=library,
        device=anchor.device,
        dtype=anchor.dtype,
        batches=6_012,
        keys=501,
        queries=167,
        head_dim=32,
    )
    _METADATA_SCHEDULE_CACHE.pop(key, None)
    expected = ExactAttentionSchedule(2, 32)
    assert select_exact_attention_schedule_for_contiguous_geometry(**arguments) == expected
    assert select_exact_attention_schedule_for_contiguous_geometry(**arguments) == expected
    assert calls == [(anchor, 6_012, 501, 167)]
    _METADATA_SCHEDULE_CACHE.pop(key, None)


def test_shape_selector_rejects_non_d32_without_loading(monkeypatch, tmp_path):
    monkeypatch.setattr(
        exact_attention,
        "_load_one_library",
        lambda *_args, **_kwargs: pytest.fail("metadata library should not load"),
    )
    anchor = SimpleNamespace(device="cuda:0", dtype="bf16")
    assert (
        select_exact_attention_schedule_for_contiguous_geometry(
            anchor,
            metadata_library_path=tmp_path / "metadata.so",
            batches=1,
            keys=128,
            queries=64,
            head_dim=64,
        )
        is None
    )
