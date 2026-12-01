"""CPU-only global observer contract for both strict and source members."""
import pytest
import torch

from opendde_kernel.ops.template_trimul_strict import strict_decline_reason


@pytest.mark.parametrize("kind", ["forward", "forward_pre"])
def test_global_observer_declines_before_direct_or_fused_child_execution(kind):
    module = torch.nn.Identity().eval()
    value = torch.zeros(2, 2, 64, dtype=torch.bfloat16)
    register = getattr(torch.nn.modules.module, "register_module_" + kind + "_hook")
    handle = register(lambda *args: None)
    try:
        with torch.no_grad():
            assert strict_decline_reason(module, value, None) == "global_forward_hooks"
    finally:
        handle.remove()
    with torch.no_grad():
        assert strict_decline_reason(module, value, None) == "input_layout_dtype"
