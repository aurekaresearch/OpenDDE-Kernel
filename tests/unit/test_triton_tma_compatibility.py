from types import SimpleNamespace

from opendde_kernel.runtime.triton_compatibility import hopper_tma_loader


def test_current_api_wins_over_callable_removed_stub():
    def removed(a, b, c, d):
        raise RuntimeError('removed')

    def current(a, b, c, d):
        return a

    assert hopper_tma_loader(SimpleNamespace(
        async_copy_global_to_shared=removed, async_load=current)) is current


def test_old_only_api_remains_supported():
    def old(a, b, c, d):
        return a

    assert hopper_tma_loader(SimpleNamespace(async_copy_global_to_shared=old)) is old
