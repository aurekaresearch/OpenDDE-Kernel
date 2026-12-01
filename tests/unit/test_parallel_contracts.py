"""CPU-only API and resource-planning tests."""

from __future__ import annotations

import os
import unittest
from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import patch

from opendde_kernel import (
    API_VERSION,
    Backend,
    BatchShardSpec,
    ExecutionContext,
    ExecutionPolicy,
    InferenceResult,
    InferenceWorkItem,
    NumericalMode,
    OperatorParallelMode,
    PairShardSpec,
    ParallelConfig,
    ParallelMode,
    TriangleMultiplicationWeights,
    execute_rank_inference_work,
    ordered_result_ids,
    partition_inference_work,
    plan_resources,
    prepare,
    prepared_state,
    read_external_launch,
    triangle_attention_update_capability,
    triangle_multiplicative_update_capability,
    unprepare,
)
from opendde_kernel.integrations import AdapterMetadata, AdapterRegistry


class ResourcePlanningTests(unittest.TestCase):
    def test_auto_is_single_for_one_worker_and_dp_for_multiple(self):
        single = plan_resources(ParallelConfig(), worker_count=1)
        self.assertEqual((single.mode, single.dp_size, single.cp_size),
                         (ParallelMode.SINGLE, 1, 1))
        dp = plan_resources(ParallelConfig(devices=(2, 4, 7)), worker_count=3)
        self.assertEqual((dp.mode, dp.dp_size, dp.cp_size),
                         (ParallelMode.DP, 3, 1))

    def test_cp_supports_pure_and_mixed_dp_by_cp(self):
        plan = plan_resources(
            ParallelConfig(mode="cp", cp_size=5, devices=(0, 1, 2, 3, 4)),
            worker_count=5,
        )
        self.assertEqual((plan.mode, plan.dp_size, plan.cp_size),
                         (ParallelMode.CP, 1, 5))
        self.assertEqual(plan.operator_mode, OperatorParallelMode.RING)
        auto = plan_resources(ParallelConfig(mode="auto", cp_size=4), 8)
        self.assertEqual((auto.mode, auto.dp_size, auto.cp_size),
                         (ParallelMode.CP, 2, 4))
        mixed = plan_resources(
            ParallelConfig(mode="cp", cp_size=4, dp_size=2), 8
        )
        self.assertEqual((mixed.mode, mixed.dp_size, mixed.cp_size),
                         (ParallelMode.CP, 2, 4))
        self.assertEqual(mixed.coordinates(6), (1, 2))
        self.assertEqual(mixed.cp_group_ranks(1), (4, 5, 6, 7))
        self.assertEqual(mixed.dp_group_ranks(2), (2, 6))

    def test_unsupported_or_ambiguous_topologies_fail_loudly(self):
        with self.assertRaisesRegex(ValueError, "must equal worker_count"):
            plan_resources(ParallelConfig(mode="cp", cp_size=2, dp_size=2), 2)
        with self.assertRaisesRegex(NotImplementedError, "tp_size"):
            plan_resources(ParallelConfig(tp_size=2), 2)
        with self.assertRaisesRegex(ValueError, "exactly one"):
            plan_resources(ParallelConfig(mode="single"), 2)
        with self.assertRaisesRegex(ValueError, "selected devices"):
            plan_resources(ParallelConfig(devices=(0, 1)), 3)

    def test_cp_size_one_normalizes_only_a_single_worker(self):
        plan = plan_resources(ParallelConfig(mode="cp", cp_size=1), 1)
        self.assertEqual(plan.mode, ParallelMode.SINGLE)
        with self.assertRaisesRegex(ValueError, "normalizes only one worker"):
            plan_resources(ParallelConfig(mode="cp", cp_size=1), 2)

    def test_auto_can_infer_either_parallel_dimension(self):
        by_cp = plan_resources(ParallelConfig(cp_size=8), 16)
        by_dp = plan_resources(ParallelConfig(dp_size=2), 16)
        self.assertEqual((by_cp.dp_size, by_cp.cp_size), (2, 8))
        self.assertEqual((by_dp.dp_size, by_dp.cp_size), (2, 8))
        with self.assertRaisesRegex(ValueError, "divisible by cp_size"):
            plan_resources(ParallelConfig(cp_size=3), 8)


class ShardingTests(unittest.TestCase):
    def test_arbitrary_n_and_p_cover_each_index_once(self):
        for n in (0, 1, 2, 7, 65, 1025):
            for p in (1, 2, 3, 4, 5, 8):
                shards = [PairShardSpec.for_rank(n, rank, p) for rank in range(p)]
                owned = [index for shard in shards for index in range(shard.start, shard.stop)]
                self.assertEqual(owned, list(range(n)))
                self.assertEqual(len({shard.padded_size for shard in shards}), 1)
                self.assertTrue(all(shard.padded_size % p == 0 for shard in shards))
                self.assertLessEqual(
                    max((shard.local_size for shard in shards), default=0)
                    - min((shard.local_size for shard in shards), default=0),
                    1,
                )

    def test_padded_shards_match_equal_width_training_contract(self):
        shards = [PairShardSpec.padded_for_rank(10, rank, 3) for rank in range(3)]
        self.assertEqual(
            [(item.start, item.stop, item.local_size) for item in shards],
            [(0, 4, 4), (4, 8, 4), (8, 10, 2)],
        )
        self.assertTrue(all(item.padded_local_size == 4 for item in shards))
        self.assertEqual(shards[1].for_peer(2), shards[2])

    def test_context_does_not_guess_or_create_a_group(self):
        ExecutionContext()
        with self.assertRaisesRegex(ValueError, "cannot carry"):
            ExecutionContext(process_group=object())
        shard = PairShardSpec.for_rank(17, 1, 3)
        context = ExecutionContext("ring", process_group=object(), shard_spec=shard)
        self.assertEqual(context.parallel_mode, OperatorParallelMode.RING)


class PolicyAndAdapterTests(unittest.TestCase):
    def test_unified_adapter_keeps_checkpoint_replay_instance_local(self):
        from opendde_kernel.integrations.opendde_v1_1_1 import OpenDDEUnifiedAdapter

        TriangleAttention = type("TriangleAttention", (), {})
        TriangleAttention.__module__ = "opendde.model.triangular.triangular"

        class PairformerBlock:
            def __init__(self):
                self.tri_att_end = TriangleAttention()

            def forward_foldcp_local(self, value):
                return value

        class Model:
            def __init__(self):
                self.block = PairformerBlock()
                self.structural_token_refiner = SimpleNamespace(
                    blocks=[self.block]
                )

            def modules(self):
                return (self, self.block)

            def forward(self, value):
                return self.block.forward_foldcp_local(value)

            def _maybe_get_pairformer_output_foldcp_local(self, value):
                return value

        model = Model()
        adapter = OpenDDEUnifiedAdapter(
            ExecutionPolicy(backend="bioir", numerical_mode="fast")
        )
        plan = plan_resources(
            ParallelConfig(mode="cp", cp_size=2),
            worker_count=2,
        )
        pairformer_module = SimpleNamespace(PairformerBlock=PairformerBlock)
        with patch(
            "opendde_kernel.integrations.opendde_v1_1_1.import_module",
            return_value=pairformer_module,
        ):
            os.environ.pop("FOLDCP_SHARD_PARAMETER_GRADS", None)
            owner_ring_keys = (
                "FOLDCP_EXACT_OWNER_RING_TRAINING",
                "FOLDCP_RING_OWNER_WGRAD",
                "FOLDCP_RING_PRELAUNCH_ACTIVATIONS",
            )
            for key in owner_ring_keys:
                os.environ.pop(key, None)
            adapter.prepare(model, plan)
        self.assertEqual(os.environ["FOLDCP_SHARD_PARAMETER_GRADS"], "0")
        self.assertTrue(all(os.environ[key] == "1" for key in owner_ring_keys))
        self.assertNotIn("forward", model.__dict__)
        self.assertIn("forward_foldcp_local", model.block.__dict__)
        self.assertIn(
            "_maybe_get_pairformer_output_foldcp_local",
            model.__dict__,
        )
        observed = {}

        def capture_scope(_policy, **kwargs):
            observed.update(kwargs)
            return nullcontext()

        with patch(
            "opendde_kernel.integrations.opendde_bioir_pairformer."
            "opendde_bioir_training_pairformer_scope",
            side_effect=capture_scope,
        ):
            self.assertEqual(model.block.forward_foldcp_local(7), 7)
        self.assertIn(
            id(model.block.tri_att_end),
            observed["sharded_ending_module_ids"],
        )
        adapter.restore()
        self.assertNotIn("FOLDCP_SHARD_PARAMETER_GRADS", os.environ)
        self.assertTrue(all(key not in os.environ for key in owner_ring_keys))
        self.assertNotIn("forward", model.__dict__)
        self.assertNotIn("forward_foldcp_local", model.block.__dict__)
        self.assertNotIn(
            "_maybe_get_pairformer_output_foldcp_local",
            model.__dict__,
        )

    def test_policy_coerces_strings_and_validates_workspace(self):
        policy = ExecutionPolicy(backend="torch", numerical_mode="compatibility")
        self.assertEqual(policy.numerical_mode, NumericalMode.COMPATIBILITY)
        with self.assertRaisesRegex(ValueError, "non-negative"):
            ExecutionPolicy(workspace_limit_bytes=-1)

    def test_operator_capability_is_explicit_about_unimplemented_paths(self):
        self.assertEqual(API_VERSION, 1)
        local = triangle_multiplicative_update_capability()
        self.assertTrue(local.supported)
        self.assertEqual(local.backend, "torch")
        cuda = triangle_multiplicative_update_capability(
            policy=ExecutionPolicy(backend="cuda")
        )
        self.assertTrue(cuda.supported)
        self.assertEqual(cuda.backend, "cuda")
        self.assertIn("experimental", cuda.reason)
        self.assertIn("Torch", cuda.reason)
        shard = PairShardSpec.for_rank(8, 0, 2)
        ring = triangle_multiplicative_update_capability(
            execution=ExecutionContext.ring(object(), shard)
        )
        self.assertFalse(ring.supported)
        self.assertIn("Ring", ring.reason)
        weights = TriangleMultiplicationWeights(*(object() for _ in range(10)))
        self.assertIsNotNone(weights.p_a_weight)

    def test_bioir_is_optional_and_only_advertised_for_attention(self):
        policy = ExecutionPolicy(backend="bioir", numerical_mode="fast")
        self.assertIs(policy.backend, Backend.BIOIR)
        with patch("opendde_kernel.api.find_spec", return_value=None):
            attention = triangle_attention_update_capability(policy=policy)
        self.assertFalse(attention.supported)
        self.assertEqual(attention.backend, "bioir")
        self.assertIn("not installed", attention.reason)

        # BioIR is not a Triangle Multiplication implementation.  An explicit
        # BioIR policy therefore retains the public Torch reference there.
        multiplication = triangle_multiplicative_update_capability(policy=policy)
        self.assertTrue(multiplication.supported)
        self.assertEqual(multiplication.backend, "torch")

    def test_bioir_ring_claim_is_narrow_and_dependency_gated(self):
        shard = PairShardSpec.for_rank(17, 0, 3)
        execution = ExecutionContext.ring(object(), shard)
        with patch("opendde_kernel.api.find_spec", return_value=object()):
            capability = triangle_attention_update_capability(
                policy=ExecutionPolicy(backend="bioir", numerical_mode="fast"),
                execution=execution,
            )
            self.assertTrue(capability.supported)
            self.assertEqual(capability.backend, "bioir-ring")
            compatibility = triangle_attention_update_capability(
                policy=ExecutionPolicy(
                    backend="bioir", numerical_mode="compatibility"
                ),
                execution=execution,
            )
            self.assertFalse(compatibility.supported)
        with patch("opendde_kernel.api.find_spec", return_value=None):
            missing = triangle_attention_update_capability(
                policy=ExecutionPolicy(backend="bioir", numerical_mode="fast"),
                execution=execution,
            )
            self.assertFalse(missing.supported)
            self.assertIn("not installed", missing.reason)

    def test_self_hosted_attention_capability_does_not_probe_bioir(self):
        policy = ExecutionPolicy(backend="bioir", numerical_mode="fast")
        shard = PairShardSpec.for_rank(17, 0, 3)
        ring = ExecutionContext.ring(object(), shard)
        with patch.dict(
            os.environ,
            {"LIFERNEL_TRAINING_FORWARD_ENGINE": "two-pass"},
            clear=False,
        ), patch(
            "opendde_kernel.api.find_spec",
            side_effect=AssertionError("self-hosted path probed BioIR"),
        ):
            local_capability = triangle_attention_update_capability(policy=policy)
            ring_capability = triangle_attention_update_capability(
                policy=policy,
                execution=ring,
            )

        self.assertTrue(local_capability.supported)
        self.assertEqual(local_capability.backend, "opendde_kernel-two-pass")
        self.assertTrue(ring_capability.supported)
        self.assertEqual(ring_capability.backend, "opendde_kernel-two-pass-ring")

    def test_adapter_registry_is_explicit_and_instance_owned(self):
        class DummyAdapter:
            metadata = AdapterMetadata("dummy", model_family="test")

            def can_handle(self, model):
                return isinstance(model, dict)

            def prepare(self, model, plan):
                return model

        first = AdapterRegistry()
        second = AdapterRegistry()
        first.register(DummyAdapter())
        self.assertEqual(first.adapter_ids, ("dummy",))
        self.assertEqual(second.adapter_ids, ())
        self.assertEqual(first.select({}).metadata.adapter_id, "dummy")
        with self.assertRaisesRegex(TypeError, "cannot handle"):
            first.select([], "dummy")
        with self.assertRaisesRegex(ValueError, "already registered"):
            first.register(DummyAdapter())

    def test_model_preparation_is_explicit_reversible_and_instance_local(self):
        class Model:
            pass

        class DummyAdapter:
            metadata = AdapterMetadata("prepare-dummy", model_family="test")

            def __init__(self):
                self.prepared = 0
                self.restored = 0

            def can_handle(self, model):
                return isinstance(model, Model)

            def prepare(self, model, plan):
                self.prepared += 1
                self.plan = plan
                return model

            def restore(self):
                self.restored += 1

        model = Model()
        adapter = DummyAdapter()
        returned = prepare(
            model,
            adapter=adapter,
            parallel=ParallelConfig(mode="single"),
            environment={},
        )
        self.assertIs(returned, model)
        self.assertEqual(adapter.prepared, 1)
        self.assertEqual(prepared_state(model).adapter_id, "prepare-dummy")
        with self.assertRaisesRegex(RuntimeError, "already prepared"):
            prepare(model, adapter=adapter, environment={})
        self.assertIs(unprepare(model), model)
        self.assertEqual(adapter.restored, 1)
        self.assertIsNone(prepared_state(model))


class RuntimeProtocolTests(unittest.TestCase):
    def test_external_launcher_is_complete_or_rejected(self):
        self.assertIsNone(read_external_launch({}))
        launch = read_external_launch(
            {"RANK": "3", "LOCAL_RANK": "1", "WORLD_SIZE": "8"}
        )
        self.assertEqual((launch.rank, launch.local_rank, launch.world_size), (3, 1, 8))
        with self.assertRaisesRegex(ValueError, "missing"):
            read_external_launch({"RANK": "0", "WORLD_SIZE": "2"})

    def test_dp_schedule_has_unique_ownership_and_stable_output_order(self):
        items = tuple(
            InferenceWorkItem.from_bytes(i, f"task-{i}", f"input-{i}".encode(), 100 + i)
            for i in range(11)
        )
        assignments = [partition_inference_work(items, rank, 4) for rank in range(4)]
        claimed = [item for assignment in assignments for item in assignment]
        self.assertEqual({item.task_id for item in claimed}, {item.task_id for item in items})
        self.assertEqual(len(claimed), len(items))
        rank_results = [
            [(item.ordinal, item.task_id) for item in assignment]
            for assignment in assignments
        ]
        self.assertEqual(ordered_result_ids(rank_results), tuple(item.task_id for item in items))

    def test_dp_schedule_rejects_duplicate_identity(self):
        item = InferenceWorkItem.from_bytes(0, "same", b"input", 1)
        with self.assertRaisesRegex(ValueError, "ordinals"):
            partition_inference_work((item, item), 0, 1)

    def test_dp_executor_runs_only_owned_items_and_checks_identity(self):
        items = tuple(
            InferenceWorkItem.from_bytes(i, f"task-{i}", f"input-{i}".encode(), i)
            for i in range(7)
        )

        def execute(item):
            return InferenceResult(
                item.ordinal,
                item.task_id,
                item.input_sha256,
                "0" * 64,
                f"result-{item.ordinal}.bin",
            )

        results = execute_rank_inference_work(
            items,
            dp_rank=1,
            dp_size=3,
            execute=execute,
        )
        self.assertEqual(tuple(result.ordinal for result in results), (1, 4))

        def corrupt(item):
            return InferenceResult(
                item.ordinal,
                "wrong-task",
                item.input_sha256,
                "0" * 64,
                "result.bin",
            )

        with self.assertRaisesRegex(ValueError, "changed"):
            execute_rank_inference_work(
                items,
                dp_rank=0,
                dp_size=3,
                execute=corrupt,
            )

    def test_result_merge_rejects_missing_slots(self):
        with self.assertRaisesRegex(ValueError, "every slot"):
            ordered_result_ids((((0, "a"), (2, "c")),))

    def test_uneven_dp_batch_scales_back_to_the_global_mean(self):
        samples = (1.0, 3.0, 4.0, 8.0, 9.0)
        shards = [BatchShardSpec.for_rank(len(samples), rank, 3) for rank in range(3)]
        reduced = sum(
            (sum(samples[spec.start:spec.stop]) / spec.local_batch_size)
            * spec.ddp_mean_loss_scale
            for spec in shards
        ) / len(shards)
        self.assertAlmostEqual(reduced, sum(samples) / len(samples))
        with self.assertRaisesRegex(ValueError, "at least one"):
            BatchShardSpec.for_rank(global_batch_size=2, dp_rank=0, dp_size=4)


if __name__ == "__main__":
    unittest.main()
