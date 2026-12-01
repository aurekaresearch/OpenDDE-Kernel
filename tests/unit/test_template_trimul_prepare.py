"""Dependency-free OWN-role preparation/lifetime contracts, not tensor math."""
import os
from contextlib import ExitStack
from types import ModuleType, SimpleNamespace
import unittest
from unittest.mock import patch

from opendde_kernel import model_api
from opendde_kernel.integrations import AdapterMetadata

OWN = {"LIFERNEL_INFERENCE_BACKEND": "opendde_kernel", "LIFERNEL_COMPONENT_PROFILE": "pairformer",
       "LIFERNEL_MODE": "fast", "LIFERNEL_NUMERICAL_MODE": "fast"}
STATE = "_opendde_template_trimul_affine_v1"


class Adapter:
    metadata = AdapterMetadata("prepare-contract")

    def __init__(self, **kwargs):
        self.prepared = self.restored = 0

    def can_handle(self, model):
        return True

    def prepare(self, model, plan):
        self.prepared += 1
        return model

    def restore(self):
        self.restored += 1


class PreparationContract(unittest.TestCase):
    def setUp(self):
        self.model = SimpleNamespace(template_embedder=SimpleNamespace())
        self.adapter = Adapter()
        self.calls = []
        self.members = []
        self.allow_uninstall = True
        helper = ModuleType("opendde_kernel.ops.template_trimul_precision")

        def install(model, *, member="affine"):
            self.calls.append("install")
            self.members.append(member)
            status = SimpleNamespace(installed=2, calls=0)
            status.report = lambda: {"installed": status.installed, "calls": status.calls, "fallbacks": {}}
            setattr(model, STATE, status)
            return status

        def uninstall(model):
            self.calls.append("uninstall")
            if not self.allow_uninstall:
                return False
            delattr(model, STATE)
            return True

        helper.install_template_trimul_affine_compat = install
        helper.uninstall_template_trimul_affine_compat = uninstall
        self.helper_patch = patch.dict("sys.modules", {helper.__name__: helper})
        self.helper_patch.start()
        self.addCleanup(self.helper_patch.stop)

    def prepare(self, *, task="inference", env=None):
        return model_api.prepare(self.model, adapter=self.adapter, task=task,
                                 environment=dict(OWN) if env is None else env)

    def test_explicit_own_fast_and_optimal_install_once_and_report_live_calls(self):
        for mode in ("fast", "optimal"):
            with self.subTest(mode=mode):
                self.prepare(env=dict(OWN, LIFERNEL_MODE=mode))
                binding = model_api.prepared_state(self.model).template_trimul_precision
                binding.status.calls += 3
                self.assertEqual(binding.report()["calls"], 3)
                self.assertTrue(binding.owned)
                with self.assertRaisesRegex(RuntimeError, "already prepared"):
                    self.prepare()
                model_api.unprepare(self.model)
                self.assertFalse(hasattr(self.model, STATE))
        self.assertEqual(self.calls, ["install", "uninstall"] * 2)

    def test_template_only_profile_records_scope_without_new_affine_binding(self):
        import importlib
        # Other fixture tests temporarily replace sys.modules; resolve the
        # same canonical module as prepare, not a stale package attribute.
        compat = importlib.import_module("opendde_kernel.integrations.legacy_pairformer")

        seen = []
        original = self.adapter.prepare
        def prepare(model, plan):
            seen.append((compat.legacy_pairformer_norm("template_embedder.layernorm_z"),
                         compat.legacy_pairformer_norm("msa_module.norm"),
                         compat.legacy_pairformer_norm("pairformer_stack.norm")))
            return original(model, plan)
        self.adapter.prepare = prepare
        before = dict(os.environ)
        env = dict(OWN, LIFERNEL_PAIRFORMER_COMPAT="template-6f6a2ca")
        self.prepare(env=env)
        state = model_api.prepared_state(self.model)
        self.assertEqual(state.pairformer_math_profile, "template-6f6a2ca")
        self.assertIsNone(state.template_trimul_precision)
        self.assertEqual(seen, [(True, False, False)])
        self.assertEqual(self.calls, [])
        self.assertEqual(dict(os.environ), before)
        self.assertFalse(compat.legacy_pairformer_norm("template_embedder.layernorm_z"))
        model_api.unprepare(self.model)

    def test_configured_own_without_raw_mode_or_with_auto_installs(self):
        from opendde_kernel.integrations.opendde_config import configure_opendde_environment

        for mode in (None, "auto"):
            with self.subTest(mode=mode):
                env = dict(OWN, LIFERNEL_BACKEND="bioir", LIFERNEL_ENABLE="1",
                           LIFERNEL_INFERENCE_FORWARD_ENGINE="two-pass")
                env.pop("LIFERNEL_MODE")
                if mode is not None:
                    env["LIFERNEL_MODE"] = mode
                configure_opendde_environment("inference", env)
                self.assertEqual(env["LIFERNEL_COMPUTE_ENGINE"], "opendde_kernel-two-pass")
                self.prepare(env=env)
                self.assertTrue(model_api.prepared_state(self.model).template_trimul_precision.owned)
                model_api.unprepare(self.model)
        self.assertEqual(self.calls, ["install", "uninstall"] * 2)

    def test_auto_unresolved_and_explicit_exact_off_never_use_stale_fast(self):
        settings = [dict(OWN, LIFERNEL_MODE="auto")]
        settings += [dict(OWN, LIFERNEL_BACKEND="bioir", LIFERNEL_MODE=mode)
                     for mode in ("exact", "off", "unknown")]
        env = dict(OWN)
        env.pop("LIFERNEL_MODE")
        settings.append(env)
        settings.append(dict(OWN, LIFERNEL_MODE="auto", LIFERNEL_BACKEND="torch"))
        for env in settings:
            with self.subTest(env=env):
                self.prepare(env=env)
                self.assertIsNone(model_api.prepared_state(self.model).template_trimul_precision)
                model_api.unprepare(self.model)
        self.assertEqual(self.calls, [])

    def test_controls_legacy_training_exact_and_off_do_not_install(self):
        settings = [(None, dict(OWN)), ("training", dict(OWN))]
        settings += [("inference", dict(OWN, LIFERNEL_INFERENCE_BACKEND=role))
                     for role in ("bioir", "torch", "cueq")]
        settings += [("inference", dict(OWN, LIFERNEL_MODE=mode)) for mode in ("auto", "exact")]
        settings += [("inference", dict(OWN, LIFERNEL_NUMERICAL_MODE="compatibility")),
                     ("inference", dict(OWN, LIFERNEL_COMPONENT_PROFILE="")),
                     ("inference", dict(OWN, OPEN_DDE_KERNEL_TEMPLATE_TRIMUL_AFFINE="off"))]
        for task, env in settings:
            with self.subTest(task=task, env=env):
                self.prepare(task=task, env=env)
                self.assertIsNone(model_api.prepared_state(self.model).template_trimul_precision)
                model_api.unprepare(self.model)
        self.assertEqual(self.calls, [])

    def test_invalid_own_option_refused_before_adapter_changes(self):
        for option in ("on", "force", "garbage"):
            with self.subTest(option=option):
                with self.assertRaisesRegex(ValueError, "auto or off"):
                    self.prepare(env=dict(OWN, OPEN_DDE_KERNEL_TEMPLATE_TRIMUL_AFFINE=option))
        self.assertEqual(self.adapter.prepared, 0)
        self.assertEqual(self.calls, [])

    def test_explicit_strict_member_uses_snapshot_and_default_stays_affine(self):
        with patch.dict(os.environ, {"OPEN_DDE_KERNEL_TEMPLATE_TRIMUL_MEMBER": "strict_bf16"}):
            self.prepare(env=dict(OWN))
            model_api.unprepare(self.model)
        self.prepare(env=dict(OWN, OPEN_DDE_KERNEL_TEMPLATE_TRIMUL_MEMBER="strict_bf16"))
        model_api.unprepare(self.model)
        self.assertEqual(self.members, ["affine", "strict_bf16"])

    def test_explicit_source_member_is_forwarded_without_changing_default(self):
        self.prepare(env=dict(OWN, OPEN_DDE_KERNEL_TEMPLATE_TRIMUL_MEMBER="source_bf16"))
        model_api.unprepare(self.model)
        self.prepare(env=dict(OWN))
        model_api.unprepare(self.model)
        self.assertEqual(self.members, ["source_bf16", "affine"])

    def test_invalid_member_is_rejected_before_adapter_but_ignored_by_reference(self):
        invalid = dict(OWN, OPEN_DDE_KERNEL_TEMPLATE_TRIMUL_MEMBER="unknown")
        with self.assertRaisesRegex(ValueError, "affine, strict_bf16 or source_bf16"):
            self.prepare(env=invalid)
        self.assertEqual(self.adapter.prepared, 0)
        self.assertEqual(self.members, [])
        self.prepare(env=dict(invalid, LIFERNEL_INFERENCE_BACKEND="torch"))
        model_api.unprepare(self.model)
        self.assertEqual(self.members, [])

    def test_legacy_none_does_not_parse_candidate_only_option(self):
        self.prepare(task=None, env=dict(OWN, OPEN_DDE_KERNEL_TEMPLATE_TRIMUL_AFFINE="unknown"))
        model_api.unprepare(self.model)
        self.assertEqual(self.calls, [])

    def test_preexisting_explicit_binding_remains_external(self):
        status = SimpleNamespace(installed=2, report=lambda: {"installed": 2, "calls": 4, "fallbacks": {}})
        setattr(self.model, STATE, status)
        self.prepare()
        binding = model_api.prepared_state(self.model).template_trimul_precision
        self.assertFalse(binding.owned)
        self.assertEqual(binding.report()["reason"], "external_binding")
        model_api.unprepare(self.model)
        self.assertIs(getattr(self.model, STATE), status)
        self.assertEqual(self.calls, [])

    def test_template_whole_delegate_is_reported_without_install_claim(self):
        status = SimpleNamespace(installed=2, report=lambda: {"installed": 2, "calls": 4, "fallbacks": {}})
        setattr(self.model, STATE, status)
        self.model.template_embedder._lifernel_bioir_template_delegate_v1 = object()
        self.prepare()
        report = model_api.prepared_state(self.model).template_trimul_precision.report()
        self.assertEqual(report["reason"], "template_delegate_bypasses_source")
        self.assertEqual((report["installed"], report["calls"]), (0, 0))
        model_api.unprepare(self.model)
        self.assertIs(getattr(self.model, STATE), status)
        self.assertEqual(self.calls, [])

    def test_no_template_remains_lazy(self):
        del self.model.template_embedder
        self.prepare()
        self.assertEqual(model_api.prepared_state(self.model).template_trimul_precision.reason, "no_template")
        model_api.unprepare(self.model)
        self.assertEqual(self.calls, [])

    def test_ownership_conflict_precedes_any_adapter_restore(self):
        self.prepare()
        state = model_api.prepared_state(self.model)
        self.allow_uninstall = False
        with self.assertRaisesRegex(RuntimeError, "ownership changed"):
            model_api.unprepare(self.model)
        self.assertIs(model_api.prepared_state(self.model), state)
        self.assertEqual(self.adapter.restored, 0)
        self.allow_uninstall = True
        model_api.unprepare(self.model)
        self.assertEqual(self.adapter.restored, 1)

    def test_reprepare_after_restoration_uses_a_fresh_owned_status(self):
        self.prepare()
        old = model_api.prepared_state(self.model).template_trimul_precision.status
        model_api.unprepare(self.model)
        self.prepare()
        new = model_api.prepared_state(self.model).template_trimul_precision.status
        self.assertIsNot(old, new)
        model_api.unprepare(self.model)

    def test_failed_precision_install_restores_adapter(self):
        with patch.object(model_api, "_prepare_template_trimul_precision", side_effect=RuntimeError("consumer mismatch")):
            with self.assertRaisesRegex(RuntimeError, "consumer mismatch"):
                self.prepare()
        self.assertEqual((self.adapter.prepared, self.adapter.restored), (1, 1))
        self.assertIsNone(model_api.prepared_state(self.model))

    def test_actual_runner_boundary_uses_selected_role_and_reports_live_status(self):
        from opendde_kernel import arch
        from opendde_kernel.integrations import opendde_runner as runner_api
        from opendde_kernel.integrations import opendde_v1_1_1
        from opendde_kernel.integrations import consumer_contract
        from opendde_kernel.ops import flashpairformer_attention

        for selected, raw_mode in (("opendde_kernel", "fast"), ("opendde_kernel", None),
                                   ("bioir", None), (None, None)):
            with self.subTest(selected=selected, raw_mode=raw_mode), ExitStack() as scope:
                callbacks, messages = [], []
                self.model = SimpleNamespace(template_embedder=SimpleNamespace())
                runner = SimpleNamespace(model=self.model, configs=SimpleNamespace(dtype="bf16"), print=messages.append)
                # Stale OWN ambient settings must not contaminate an explicit
                # BioIR reference or legacy task-wide preparation.
                env = dict(OWN, LIFERNEL_BACKEND="bioir", LIFERNEL_INFERENCE_FORWARD_ENGINE="two-pass",
                           LIFERNEL_COMPUTE_ENGINE="opendde_kernel-two-pass", LIFERNEL_DIFFUSION_PAIR_BIAS_FUSION="0")
                if raw_mode is None:
                    env.pop("LIFERNEL_MODE")
                scope.enter_context(patch.dict(os.environ, env, clear=True))
                scope.enter_context(patch.object(opendde_v1_1_1, "OpenDDEV111Adapter", lambda **kw: self.adapter))
                scope.enter_context(patch.object(consumer_contract, "create_compatible_opendde_adapter",
                                                 lambda **kw: self.adapter))
                for name in ("configure_lifernel_inference_topology", "freeze_inference_model",
                             "register_bioir_exit_report", "_install_inference_time_report"):
                    scope.enter_context(patch.object(runner_api, name, lambda *a, **kw: None))
                scope.enter_context(patch.object(runner_api, "_uses_nocp_opendde", lambda: False))
                scope.enter_context(patch.object(runner_api, "resolve_backend", lambda **kw: "bioir"))
                scope.enter_context(patch.object(flashpairformer_attention, "flashpairformer_member_name", lambda: None))
                scope.enter_context(patch.object(flashpairformer_attention, "flashpairformer_requested", lambda: False))
                arch_report = scope.enter_context(patch.object(arch, "report_lines", return_value=[]))
                scope.enter_context(patch.object(runner_api.atexit, "register", callbacks.append))
                runner_api._prepare_constructed_inference_runner(
                    runner, selected_backend=selected, component_fallback="cueq", kernel="cuequivariance")
                arch_report.assert_called_once_with()
                binding = model_api.prepared_state(self.model).template_trimul_precision
                if selected == "opendde_kernel":
                    self.assertIsNotNone(binding)
                    binding.status.calls = 7
                    self.assertEqual(len(callbacks), 1)
                    callbacks[0]()
                    self.assertTrue(any('"calls": 7' in line and "precision status" in line for line in messages))
                else:
                    self.assertIsNone(binding)
                    self.assertFalse(any("template TriMul precision" in line for line in messages))
                self.assertEqual(os.environ["LIFERNEL_INFERENCE_BACKEND"], "opendde_kernel")
                model_api.unprepare(self.model)


if __name__ == "__main__":
    unittest.main()
