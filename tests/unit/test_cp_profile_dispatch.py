import os
import sys
import unittest
from types import SimpleNamespace
from unittest.mock import patch
from opendde_kernel.integrations import opendde_runner as runner


class CPProfileDispatchTests(unittest.TestCase):
    def test_single_delegates_once_without_recursive_loop(self):
        env = dict(LIFERNEL_CP_INFERENCE_PROFILE="portable-v1",
                   LIFERNEL_INFERENCE_BACKEND="opendde_kernel", LIFERNEL_CP_SIZE="1")
        calls = []
        plan = [None]
        def single():
            calls.append("single")
            plan[0] = object()
            runner.run()
        module = SimpleNamespace(current_plan=lambda: plan[0], run=single)
        with patch.dict(os.environ, env, clear=True):
            with patch.dict(sys.modules, {"opendde_kernel.integrations.converged_runner": module}):
                with patch.object(runner, "_run_impl", side_effect=lambda: calls.append("impl")):
                    runner.run()
        self.assertEqual(calls, ["single", "impl"])

    def test_cp_installs_recipe_for_original_runner_and_restores(self):
        env = dict(LIFERNEL_CP_INFERENCE_PROFILE="portable-v1",
                   LIFERNEL_INFERENCE_BACKEND="opendde_kernel", LIFERNEL_CP_SIZE="3")
        calls = []
        def original():
            calls.append(os.environ["LIFERNEL_CP_SAMPLE_SHARD"])
        with patch.dict(os.environ, env, clear=True):
            with patch.object(runner, "_run_impl", side_effect=original):
                runner.run()
            self.assertNotIn("LIFERNEL_CP_SAMPLE_SHARD", os.environ)
        self.assertEqual(calls, ["1"])

    def test_baseline_keeps_existing_entry(self):
        with patch.dict(os.environ, {}, clear=True):
            with patch.object(runner, "_run_impl") as original:
                runner.run()
                original.assert_called_once_with()
