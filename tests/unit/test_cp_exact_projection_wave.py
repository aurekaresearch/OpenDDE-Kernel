"""Pure CPU source-contract checks; GPU/E2E arithmetic is validated separately."""
import ast
import hashlib
from pathlib import Path

import pytest
from opendde_kernel.integrations._capacity import v040_trimul_gate_lifetime_candidate as gate


def original_source():
    path = Path(__file__).parents[2] / 'src/opendde_kernel/_vendor/opendde_foldcp/pairformer.py'
    text = path.read_text()
    tree = ast.parse(text)
    function = next(n for n in tree.body if isinstance(n, ast.FunctionDef)
                    and n.name == '_channel_sharded_triangle_forward')
    return ''.join(text.splitlines(keepends=True)[function.lineno-1:function.end_lineno])


def test_frozen_source_and_compilation():
    source = original_source()
    assert hashlib.sha256(source.encode()).hexdigest() == gate.EXPECTED_FUNCTION_SHA256
    changed = gate.rewrite(source)
    compile(changed, '<wave-test>', 'exec')
    assert 'else z_norm.dtype if fast_projection else torch.float32' in changed
    assert 'torch.get_autocast_dtype("cuda") if torch.is_autocast_enabled("cuda")' in changed
    assert 'not z_local.requires_grad and not verify_contraction' in changed
    assert changed.count('torch.matmul(a_wave, b_wave)') == 1
    assert gate.WAVE_OLD not in changed


def test_rewrite_is_not_silently_applied_twice():
    with pytest.raises(ValueError):
        gate.rewrite(gate.rewrite(original_source()))


def test_unknown_wave_body_is_rejected():
    with pytest.raises(ValueError, match='wave source'):
        gate.rewrite(original_source().replace(gate.WAVE_OLD, ''))


def test_dead_master_release_is_guarded_and_does_not_add_math():
    changed=gate.rewrite(original_source())
    assert 'not module.training and not torch.is_grad_enabled()' in changed
    assert 'not verify_contraction and torch.is_autocast_enabled("cuda")' in changed
    assert 'z_norm.dtype != gate_a_x.dtype' in changed
    assert 'gate_a_x is value_a_x is gate_b_x is value_b_x is output_gate_x' in changed
    assert changed.count('torch.matmul(a_wave, b_wave)')==1
    assert changed.count('_shared_autocast_linear_inputs(z_norm, 5)')==1
    assert changed.count('_v040_projection_cache_replaces_dead_master(z_norm, gate_a_x)')==1


def test_host_product_staging_is_opt_in_and_after_projection_release():
    changed=gate.rewrite(original_source())
    assert 'LIFERNEL_CP_CONTRACTION_PRODUCT_HOST_STAGING' in changed
    assert changed.index('del gate_a_x, value_a_x, gate_b_x, value_b_x, output_gate_x, z_norm') < changed.index('local_product.to(device=local_product_device)')
    assert changed.count('torch.matmul(a_wave, b_wave)') == 1


def test_local_normalized_gather_requires_matching_inference_amp_contract():
    changed = gate.rewrite(original_source())
    assert 'LIFERNEL_CP_LOCAL_NORMALIZED_GATHER' in changed
    assert 'and not z_local.requires_grad and torch.is_autocast_enabled("cuda")' in changed
    assert 'FOLDCP_REUSE_AUTOCAST_LINEAR_INPUT' in changed
    assert 'FOLDCP_VERIFY_CHANNEL_SHARDED_TRI_MUL' in changed
    assert 'z_norm = full_input if local_normalized_gather else' in changed
    assert changed.count('_v040_gather_local_normalized(module, z_local, spec, group)') == 1


def test_streamed_projection_keeps_residual_and_complete_contraction():
    changed = gate.rewrite(original_source())
    assert 'reuse_input=not verify_contraction and not streamed_projection_mode' in changed
    assert 'full_input = z_local' in changed
    assert 'streamed_projection_mode or full_channel_major_bytes > owned_projection_threshold' in changed
    assert changed.count('torch.matmul(a_wave, b_wave)') == 1
    assert '(output_gate_x if streamed_projection_mode else _local_pair_rows' in changed
