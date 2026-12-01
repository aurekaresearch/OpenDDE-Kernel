import importlib
import sys


def test_owned_confidence_installs_fp32_rows_without_a_size_cliff():
    """Check the actual install-call selector; GPU tests qualify arithmetic."""
    import ast
    import inspect
    import textwrap
    from types import SimpleNamespace

    from opendde_kernel.integrations.opendde_capacity import capacity_context

    tree = ast.parse(textwrap.dedent(inspect.getsource(capacity_context)))
    calls = [node for node in ast.walk(tree) if isinstance(node, ast.Call)
             and isinstance(node.func, ast.Attribute) and node.func.attr == 'install'
             and isinstance(node.func.value, ast.Name) and node.func.value.id == 'attention']
    assert len(calls) == 1
    selector = next(x.value for x in calls[0].keywords if x.arg == 'threshold_bytes')
    expression = compile(ast.Expression(selector), '<production-attention-threshold>', 'eval')
    for owned, expected in ((True, 0), (False, 8 * 1024**3)):
        assert eval(expression, {'confidence_rows': SimpleNamespace(selected=lambda: owned)}) == expected


def test_import_does_not_load_model_or_activate_patches():
    before = set(sys.modules)
    importlib.import_module('opendde_kernel.integrations.opendde_capacity')
    assert 'opendde.model.opendde' not in set(sys.modules) - before


def test_explicit_controls_and_p1_are_untouched():
    from opendde_kernel.integrations.opendde_capacity import enabled
    for provider in ('torch', 'cueq', 'bioir', ''):
        assert not enabled(dict(LIFERNEL_INFERENCE_BACKEND=provider, LIFERNEL_CP_SIZE='4'))
    assert not enabled(dict(LIFERNEL_INFERENCE_BACKEND='opendde_kernel', LIFERNEL_CP_SIZE='1'))
    for p in ('2', '4'):
        assert enabled(dict(LIFERNEL_INFERENCE_BACKEND='opendde_kernel', LIFERNEL_CP_SIZE=p))


def test_disabled_context_has_no_model_dependency(monkeypatch):
    monkeypatch.setenv('LIFERNEL_INFERENCE_BACKEND', 'torch')
    from opendde_kernel.integrations.opendde_capacity import capacity_context
    with capacity_context():
        pass
