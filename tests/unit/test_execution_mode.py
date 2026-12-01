from opendde_kernel.execution_mode import (
    explicit_inference_enabled,
    explicit_inference_mode,
)


def test_explicit_inference_mode_is_nested_and_task_local():
    assert not explicit_inference_enabled()
    with explicit_inference_mode():
        assert explicit_inference_enabled()
        with explicit_inference_mode():
            assert explicit_inference_enabled()
        assert explicit_inference_enabled()
    assert not explicit_inference_enabled()
