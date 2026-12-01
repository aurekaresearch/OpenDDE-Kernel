"""Ownership guard tests; transport has a separate native test."""
import importlib.util
import os
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import patch

path=Path(__file__).parents[2]/'src/opendde_kernel/integrations/_capacity/v040_stack_output_reuse.py'
spec=importlib.util.spec_from_file_location('stack_output_reuse_guard',path)
candidate=importlib.util.module_from_spec(spec);spec.loader.exec_module(candidate)

class OwnershipTests(unittest.TestCase):
    def test_scope_is_exact_nested_and_restored_on_error(self):
        outer,inner=object(),object()
        self.assertFalse(candidate.in_consumed_refiner_call(outer))
        def fail():
            self.assertTrue(candidate.in_consumed_refiner_call(inner))
            self.assertFalse(candidate.in_consumed_refiner_call(outer))
            raise RuntimeError('test fault')
        def run():
            self.assertTrue(candidate.in_consumed_refiner_call(outer))
            with self.assertRaisesRegex(RuntimeError,'test fault'):
                candidate.scoped_refiner_call(fail,inner)()
            self.assertTrue(candidate.in_consumed_refiner_call(outer))
        candidate.scoped_refiner_call(run,outer)()
        self.assertFalse(candidate.in_consumed_refiner_call(outer))
        self.assertFalse(candidate.in_consumed_refiner_call(inner))
    def test_default_disabled(self):
        stack=object();model=SimpleNamespace(structural_token_refiner=stack)
        with patch.dict(os.environ,{},clear=True):
            self.assertFalse(candidate.consumer_owns_refiner_input(model,stack))
    def test_unknown_caller_rejected(self):
        stack=object();model=SimpleNamespace(structural_token_refiner=stack)
        with patch.dict(os.environ,{'LIFERNEL_CP_REUSE_REFINER_STACK_INPUT':'1'}):
            self.assertFalse(candidate.consumer_owns_refiner_input(model,stack))
            self.assertFalse(candidate.consumer_owns_refiner_input(model,object()))
    def test_requires_both_frozen_methods(self):
        def different(): return 0
        stack=object();model=SimpleNamespace(structural_token_refiner=stack,
            run_structural_token_refiner=different,expand_to_structural_tokens=different)
        with patch.dict(os.environ,{'LIFERNEL_CP_REUSE_REFINER_STACK_INPUT':'1'}):
            self.assertFalse(candidate.consumer_owns_refiner_input(model,stack))

if __name__=='__main__':unittest.main()
