"""Source contracts must distinguish indentation that changes control flow."""
from unittest.mock import patch

import pytest

from opendde_kernel.fingerprint import (
    SemanticContractError, callable_semantic_fingerprint, require_semantic_fingerprint,
)

V2 = 'python-structured-token-sha256-v2'


def fingerprint(source, **kwargs):
    with patch('opendde_kernel.fingerprint.inspect.getsource', return_value=source):
        return callable_semantic_fingerprint(lambda: None, **kwargs)


def test_legacy_public_digest_remains_available_but_is_not_a_control_flow_guard():
    a = 'def f(x):\n    if x:\n        y = 1\n        return y\n'
    b = 'def f(x):\n    if x:\n        y = 1\n    return y\n'
    assert fingerprint(a) == fingerprint(b)
    assert fingerprint(a, algorithm=V2).digest != fingerprint(b, algorithm=V2).digest
    assert fingerprint(a).algorithm == 'python-token-sha256-v1'


def test_statement_boundaries_are_not_ignored():
    a = 'def f():\n    return\n    x()\n'
    b = 'def f():\n    return x()\n'
    assert fingerprint(a) == fingerprint(b)
    assert fingerprint(a, algorithm=V2).digest != fingerprint(b, algorithm=V2).digest


def test_comments_indent_width_and_line_wrapping_do_not_pin_a_consumer_version():
    a = 'def f(x):\n    if x:\n        return (x + 1)\n    return 0\n'
    b = '    def f(x):\n      # Changed formatting, same block structure.\n      if x:\n        return (\n          x + 1\n        )\n      return 0\n'
    assert fingerprint(a, algorithm=V2) == fingerprint(b, algorithm=V2)


def test_method_extraction_does_not_modify_multiline_literal_contents():
    method = '    def f(x):\n        """Header\n        significant literal indentation\n        """\n        return x\n'
    extracted = method[4:]
    assert fingerprint(method, algorithm=V2) == fingerprint(extracted, algorithm=V2)
    changed = method.replace('        significant', '    significant')
    assert fingerprint(method, algorithm=V2).digest != fingerprint(changed, algorithm=V2).digest


def test_guard_rejects_a_control_flow_change_before_calling_the_consumer():
    a = 'def f(x):\n    if x:\n        y = 1\n        return y\n'
    b = 'def f(x):\n    if x:\n        y = 1\n    return y\n'
    expected = fingerprint(a, algorithm=V2).digest
    with patch('opendde_kernel.fingerprint.inspect.getsource', return_value=b):
        with pytest.raises(SemanticContractError, match='did not replace'):
            require_semantic_fingerprint(lambda: None, expected_digest=expected,
                label='reviewed consumer', algorithm=V2)


def test_unknown_algorithm_and_unavailable_source_fail_closed():
    with pytest.raises(ValueError, match='unknown source fingerprint'):
        fingerprint('pass', algorithm='unknown')
    with patch('opendde_kernel.fingerprint.inspect.getsource', side_effect=OSError('no source')):
        with pytest.raises(SemanticContractError, match='cannot inspect'):
            callable_semantic_fingerprint(lambda: None, algorithm=V2)
