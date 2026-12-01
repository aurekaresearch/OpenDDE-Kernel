"""Dependency-free scoped migration contracts; not numerical acceptance."""
import ast
import importlib.util
from pathlib import Path
import unittest
from types import SimpleNamespace

ROOT = Path(__file__).parents[2]
PATH = ROOT / "src/opendde_kernel/integrations/legacy_pairformer.py"
spec = importlib.util.spec_from_file_location("legacy_pairformer_contract", PATH)
compat = importlib.util.module_from_spec(spec)
spec.loader.exec_module(compat)


class LegacyPairformerContract(unittest.TestCase):
    def test_default_and_explicit_profiles(self):
        self.assertEqual(compat.requested_profile({}, task=None), "current")
        env = {compat.ENVIRONMENT_KEY: "6f6a2ca"}
        before = env.copy()
        self.assertEqual(compat.requested_profile(env, task="inference"), "6f6a2ca")
        self.assertEqual(env, before)
        for task in (None, "training"):
            with self.assertRaises(ValueError):
                compat.requested_profile(env, task=task)
        with self.assertRaises(ValueError):
            compat.requested_profile({compat.ENVIRONMENT_KEY: "unknown"}, task="inference")

    def test_conflicts_fail_before_any_preparation(self):
        conflicts = {
            "LIFERNEL_SOURCE_NORM": "1", "LIFERNEL_WELFORD512": "1",
            "LIFERNEL_SOURCE_ATTENTION": "1", "LIFERNEL_SOURCE_TEMPLATE_ATTENTION": "1",
            "LIFERNEL_SOURCE_WARP_SOFTMAX": "1", "LIFERNEL_FP8": "pair_transition",
            "LIFERNEL_RESEARCH_SOURCE_ATTENTION_SCOPE": "msa",
            "LIFERNEL_TRIMUL_MEMBER": "fpf-source-bf16-unpadded",
            "LIFERNEL_FAST_LAYERNORM": "0",
            "OPEN_DDE_KERNEL_TEMPLATE_TRIMUL_MEMBER": "source_bf16",
        }
        for key, value in conflicts.items():
            with self.subTest(key=key), self.assertRaises(ValueError):
                compat.requested_profile({compat.ENVIRONMENT_KEY: "6f6a2ca", key: value}, task="inference")

    def test_scope_is_module_local_and_restored_on_exception(self):
        names = ("pairformer_stack.blocks.0.tri_mul_out.layer_norm_in",
                 "msa_module.blocks.0.msa_stack.transition_m.layer_norm",
                 "template_embedder.layernorm_z", "layernorm_z_cycle", "layernorm_s")
        for name in names:
            self.assertFalse(compat.legacy_pairformer_norm(name))
        with self.assertRaisesRegex(RuntimeError, "sentinel"):
            with compat.preparation_scope("6f6a2ca"):
                for name in names:
                    self.assertTrue(compat.legacy_pairformer_norm(name))
                for name in ("input_embedder.norm", "diffusion_module.norm", "confidence_head.norm",
                             "pairformer_stack_other.norm", ""):
                    self.assertFalse(compat.legacy_pairformer_norm(name))
                with compat.preparation_scope("current"):
                    self.assertFalse(compat.legacy_pairformer_norm(names[0]))
                self.assertTrue(compat.legacy_pairformer_norm(names[0]))
                raise RuntimeError("sentinel")
        self.assertFalse(compat.legacy_pairformer_norm(names[0]))

    def test_template_only_profile_excludes_msa_and_main_pairformer(self):
        env = {compat.ENVIRONMENT_KEY: "template-6f6a2ca"}
        before = env.copy()
        self.assertEqual(compat.requested_profile(env, task="inference"), compat.TEMPLATE_PROFILE)
        self.assertEqual(env, before)
        for task in (None, "training"):
            with self.assertRaises(ValueError):
                compat.requested_profile(env, task=task)
        with compat.preparation_scope(compat.TEMPLATE_PROFILE):
            for name in ("template_embedder", "template_embedder.layernorm_z", "template_embedder.blocks.0.norm"):
                self.assertTrue(compat.legacy_pairformer_norm(name))
            for name in ("template_embedder_other.norm", "msa_module.blocks.0.norm", "pairformer_stack.blocks.0.norm",
                         "layernorm_z_cycle", "layernorm_s", "diffusion_module.norm", ""):
                self.assertFalse(compat.legacy_pairformer_norm(name))
            with compat.preparation_scope(compat.LEGACY_PROFILE):
                self.assertTrue(compat.legacy_pairformer_norm("msa_module.norm"))
            self.assertFalse(compat.legacy_pairformer_norm("msa_module.norm"))
        self.assertFalse(compat.legacy_pairformer_norm("template_embedder.norm"))

    def test_template_profile_retains_conflict_and_binding_guards(self):
        model = SimpleNamespace()
        compat.validate_runtime_profile(compat.TEMPLATE_PROFILE, {}, model)
        for env in ({"LIFERNEL_FP8": "1"}, {"LIFERNEL_WELFORD512": "1"}):
            with self.assertRaises(ValueError):
                compat.validate_runtime_profile(compat.TEMPLATE_PROFILE, env, model)
        binding = object()
        model._opendde_template_trimul_affine_v1 = binding
        with self.assertRaises(ValueError):
            compat.validate_runtime_profile(compat.TEMPLATE_PROFILE, {}, model)
        self.assertIs(model._opendde_template_trimul_affine_v1, binding)

    def test_live_runtime_conflicts_rejected_without_mutation(self):
        model = SimpleNamespace()
        actual = {"LIFERNEL_SOURCE_NORM": "1"}
        before = actual.copy()
        with self.assertRaises(ValueError):
            compat.validate_runtime_profile("6f6a2ca", actual, model)
        self.assertEqual(actual, before)
        compat.validate_runtime_profile("current", actual, model)
        compat.validate_runtime_profile("6f6a2ca", {"LIFERNEL_SOURCE_NORM": "off"}, model)

    def test_caller_template_binding_rejected_and_preserved(self):
        binding = object()
        model = SimpleNamespace(_opendde_template_trimul_affine_v1=binding)
        with self.assertRaises(ValueError):
            compat.validate_runtime_profile("6f6a2ca", {}, model)
        self.assertIs(model._opendde_template_trimul_affine_v1, binding)
        compat.validate_runtime_profile("current", {}, model)

    def test_default_affine_rounding_remains_but_legacy_scope_opts_out(self):
        tree = ast.parse((ROOT / "src/opendde_kernel/ops/row_layer_norm.py").read_text())
        install = next(node for node in tree.body if isinstance(node, ast.FunctionDef)
                       and node.name == "install_row_layer_norms")
        assignment = next(node for node in ast.walk(install) if isinstance(node, ast.Assign)
                          and any(isinstance(target, ast.Name) and target.id == "round_affine"
                                  for target in node.targets))
        condition = ast.unparse(assignment.value)
        self.assertIn("OpenFoldLayerNorm", condition)
        self.assertIn("not legacy_pairformer_norm(name)", condition)
        self.assertNotIn("os.environ", condition)

    def test_facade_disables_only_new_template_binding_and_keeps_rollback(self):
        tree = ast.parse((ROOT / "src/opendde_kernel/model_api.py").read_text())
        functions = {node.name: node for node in tree.body if isinstance(node, ast.FunctionDef)}
        request = ast.unparse(functions["_template_trimul_precision_request"])
        self.assertIn("LIFERNEL_PAIRFORMER_COMPAT", request)
        self.assertIn("template-6f6a2ca", request)
        prepare = ast.unparse(functions["prepare"])
        self.assertIn("with preparation_scope(pairformer_profile)", prepare)
        self.assertIn("except BaseException as preparation_error", prepare)
        self.assertIn("restore()", prepare)
        self.assertIn("ParallelMode.CP", prepare)


if __name__ == "__main__":
    unittest.main()
