"""NoCP whole-stack admission must use a control-flow-aware contract."""
from unittest.mock import patch

import pytest

from opendde_kernel.fingerprint import SemanticContractError, callable_semantic_fingerprint
from opendde_kernel.integrations.opendde_stage2_pairformer import _require_supported_fingerprint


def test_reindented_consumer_is_rejected_before_a_stack_replacement():
    original = 'def f(x):\n    if x:\n        y = 1\n        return y\n'
    changed = 'def f(x):\n    if x:\n        y = 1\n    return y\n'
    with patch('opendde_kernel.fingerprint.inspect.getsource', return_value=original):
        expected = callable_semantic_fingerprint(lambda: None,
            algorithm='python-structured-token-sha256-v2').digest
        _require_supported_fingerprint(lambda: None, expected_digest=expected, label='consumer block')
    with patch('opendde_kernel.fingerprint.inspect.getsource', return_value=changed):
        with pytest.raises(SemanticContractError, match='did not replace'):
            _require_supported_fingerprint(lambda: None, expected_digest=expected, label='consumer block')


def test_format_only_change_keeps_the_same_reviewed_schedule():
    original = 'def f(x):\n    if x:\n        return x + 1\n'
    formatted = '    def f(x):\n      if x:  # benign refactor\n        return x + 1\n'
    with patch('opendde_kernel.fingerprint.inspect.getsource', return_value=original):
        expected = callable_semantic_fingerprint(lambda: None,
            algorithm='python-structured-token-sha256-v2').digest
    with patch('opendde_kernel.fingerprint.inspect.getsource', return_value=formatted):
        _require_supported_fingerprint(lambda: None, expected_digest=expected, label='consumer block')
