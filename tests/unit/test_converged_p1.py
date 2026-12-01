"""CPU-only contracts for the shared P1 candidate; no hardware inferred."""
from hashlib import sha256
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from types import ModuleType, SimpleNamespace
import unittest
from unittest.mock import patch

from opendde_kernel.integrations import converged_runner
from opendde_kernel.integrations.converged_policy import H20_MEDIUM_SHA, PRO_LONG_SHA, choose_plan
from opendde_kernel.integrations.converged_runner import _argument, _restore_attributes, resolve
from opendde_kernel.ops.converged_ordered_mean import RequestPlan


def selected(**values):
    args = dict(backend="opendde_kernel", cc=(8, 0), devices=1, world_size=1, cp_size=1,
                dtype="bf16", samples=1, seed=101, fixture_sha=None, enable_startup_threads=True,
                fp8=False)
    args.update(values)
    return choose_plan(**args)


class ConvergedPlanTests(unittest.TestCase):
    def test_all_cards_have_one_selector(self):
        self.assertEqual(selected().route, "sm80-startup")
        self.assertEqual(selected(enable_startup_threads=False).route, "sm80")
        self.assertEqual(selected(cc=(9, 0)).route, "sm90")
        self.assertEqual(selected(cc=(12, 0)).route, "sm120")
        self.assertEqual(selected(cc=(9, 0), fixture_sha=H20_MEDIUM_SHA).route, "sm90")
        self.assertEqual(selected(cc=(12, 0), fixture_sha=PRO_LONG_SHA).route, "sm120")
        self.assertEqual(selected(cc=(9, 0), fixture_sha=H20_MEDIUM_SHA,
                                  experimental_fixture_profiles=True).route, "sm90-medium")
        self.assertEqual(selected(cc=(12, 0), fixture_sha=PRO_LONG_SHA,
                                  experimental_fixture_profiles=True).route, "sm120-long")
        self.assertEqual(selected(cc=(12, 0), fixture_sha=PRO_LONG_SHA, seed=2).route, "sm120")
        self.assertEqual(selected(cc=(7, 5)).backend, "torch")

    def test_special_members_do_not_leak_to_controls_or_training_protocols(self):
        for backend in ("bioir", "torch", "cueq"):
            self.assertEqual(selected(backend=backend, cc=(9, 0), fixture_sha=H20_MEDIUM_SHA).route,
                             "explicit-control")
        self.assertEqual(selected(cp_size=2).route, "original-topology")
        self.assertEqual(selected(dtype="fp32").route, "original-protocol")
        self.assertEqual(selected(samples=5).route, "sm80-startup")
        self.assertEqual(selected(fp8=True).route, "original-protocol")

    def test_five_sample_startup_does_not_enable_single_sample_special_routes(self):
        self.assertEqual(selected(samples=5, enable_startup_threads=False).route, "sm80")
        for cc, fixture, route in (((9, 0), H20_MEDIUM_SHA, "sm90"),
                                   ((12, 0), PRO_LONG_SHA, "sm120")):
            # Both actual ordinals and the multi-seed CLI's None selector must
            # avoid the single-batch fixture-specific repair profile.
            for seed in (101, 102, None):
                with self.subTest(cc=cc, seed=seed):
                    self.assertEqual(selected(cc=cc, fixture_sha=fixture, samples=5,
                                              seed=seed).route, route)
        for cc in ((8, 0), (9, 0), (12, 0)):
            for samples in (None, 0, 2, 4, 6):
                self.assertEqual(selected(cc=cc, samples=samples).route, "original-protocol")
        unknown = selected(cc=(7, 5), samples=5)
        self.assertEqual((unknown.route, unknown.backend), ("torch-unsupported-device", "torch"))
        for change in ({"backend": "bioir"}, {"backend": "torch"}, {"backend": "cueq"}):
            self.assertEqual(selected(samples=5, **change).route, "explicit-control")
        for change in ({"devices": 2}, {"world_size": 2}, {"cp_size": 2}):
            self.assertEqual(selected(samples=5, **change).route, "original-topology")
        self.assertEqual(selected(samples=5, dtype="fp32").route, "original-protocol")
        self.assertEqual(selected(samples=5, fp8=True).route, "original-protocol")

    def test_five_sample_generic_routes_keep_all_protocol_and_control_guards(self):
        for cc, fixture in (((9, 0), H20_MEDIUM_SHA), ((12, 0), PRO_LONG_SHA)):
            for backend in ("bioir", "torch", "cueq"):
                plan = selected(cc=cc, fixture_sha=fixture, samples=5, backend=backend)
                self.assertEqual((plan.route, plan.backend), ("explicit-control", backend))
            for change in ({"devices": 2}, {"world_size": 2}, {"cp_size": 2}):
                self.assertEqual(selected(cc=cc, samples=5, **change).route, "original-topology")
            self.assertEqual(selected(cc=cc, samples=5, dtype="fp32").route, "original-protocol")
            self.assertEqual(selected(cc=cc, samples=5, fp8=True).route, "original-protocol")

    def test_route_label_does_not_disable_ordinary_own_defaults_or_pollute_controls(self):
        # This runs the real runner environment setup with a stub consumer. In
        # particular original-protocol was never a blanket own-acceleration OFF.
        plans = [selected(cc=(9, 0), samples=5), selected(cc=(12, 0), samples=5),
                 selected(samples=2), selected(cc=(7, 5), samples=5)]
        plans += [selected(backend=backend, samples=5) for backend in ("bioir", "torch", "cueq")]
        for plan in plans:
            with self.subTest(route=plan.route, backend=plan.backend), TemporaryDirectory() as temporary:
                inference = ModuleType("runner.inference")
                inference.__file__ = str(Path(temporary) / "runner/inference.py")
                inference.InferenceRunner = type("InferenceRunner", (), {})
                runner = ModuleType("runner")
                runner.inference = inference
                entry = ModuleType("opendde_kernel.integrations.opendde_runner")
                observed = {}
                entry.run = lambda: observed.update(os.environ)
                entry.uninstall_runner_hook = lambda: None
                from opendde_kernel import integrations

                with patch.dict("sys.modules", {"torch": ModuleType("torch"), "runner": runner,
                                                "runner.inference": inference, entry.__name__: entry}), \
                        patch.object(integrations, "opendde_runner", entry, create=True), \
                        patch.object(converged_runner, "resolve", return_value=(plan, None)), \
                        patch.dict(os.environ, {}, clear=True):
                    converged_runner.run()
                    self.assertEqual(dict(os.environ), {})
                self.assertEqual(observed["LIFERNEL_INFERENCE_BACKEND"], plan.backend)
                if plan.backend == "opendde_kernel":
                    self.assertEqual(observed["LIFERNEL_FLASHPAIRFORMER"], "1")
                    self.assertEqual(observed["LIFERNEL_DIFFUSION_PAIR_BIAS_FUSION"], "1")
                    self.assertEqual(observed["LIFERNEL_FP8"], "0")
                else:
                    self.assertNotIn("LIFERNEL_FLASHPAIRFORMER", observed)
                    self.assertNotIn("LIFERNEL_COMPONENT_PROFILE", observed)
                    if plan.backend in ("bioir", "torch"):
                        self.assertEqual(observed["LIFERNEL_DIFFUSION_PAIR_BIAS_FUSION"], "0")

    def test_cli_rejects_multi_gpu_and_preserves_unknown_fixture(self):
        self.assertEqual(_argument(["--dtype=bf16"], "--dtype"), "bf16")
        self.assertIsNone(_argument(["--dtype=bf16", "--dtype", "fp32"], "--dtype"))
        with TemporaryDirectory() as temporary:
            fixture = Path(temporary) / "fixture.json"
            fixture.write_text("[]")
            argv = ["pred", "-i", str(fixture), "--dtype", "bf16", "--sample", "1", "--seeds", "101"]
            fake = SimpleNamespace(cuda=SimpleNamespace(device_count=lambda: 1,
                                                       get_device_capability=lambda _: (9, 0)))
            plan, seed = resolve(argv, {}, fake, fixture.parent)
            self.assertEqual((plan.route, seed), ("sm90", 101))
            with self.assertRaisesRegex(ValueError, "exactly one"):
                resolve(argv, {"WORLD_SIZE": "2"}, fake, fixture.parent)

    def test_default_never_selects_fixture_specific_route(self):
        for cc in ((9, 0), (12, 0)):
            for fixture in (None, H20_MEDIUM_SHA, PRO_LONG_SHA, "unknown"):
                for seed in (None, 101, 102):
                    for samples in (1, 5):
                        plan = selected(cc=cc, fixture_sha=fixture, seed=seed, samples=samples)
                        self.assertEqual(plan.route, "sm90" if cc == (9, 0) else "sm120")
                        self.assertFalse(plan.experimental_fixture_profiles)

    def test_invalid_experimental_switch_is_rejected(self):
        fake = SimpleNamespace(cuda=SimpleNamespace(device_count=lambda: 1,
                                                    get_device_capability=lambda _: (9, 0)))
        with self.assertRaisesRegex(ValueError, "EXPERIMENTAL_FIXTURE_PROFILES"):
            resolve(["pred"], {"LIFERNEL_EXPERIMENTAL_FIXTURE_PROFILES": "yes"}, fake, Path("."))

    def test_arbitrary_seed_counts_and_sample_counts_are_not_rejected_or_rewritten(self):
        fake = SimpleNamespace(cuda=SimpleNamespace(device_count=lambda: 1,
                                                    get_device_capability=lambda _: (12, 0)))
        for count in (1, 2, 3, 8):
            for samples in (1, 3, 5, 8):
                argv = ["pred", "--seeds", ",".join(str(201 + i) for i in range(count)),
                        "--sample", str(samples), "--dtype", "bf16"]
                before = list(argv)
                plan, _ = resolve(argv, {}, fake, Path("."))
                self.assertEqual(argv, before)
                self.assertEqual(plan.backend, "opendde_kernel")
                self.assertNotIn(plan.route, ("sm90-medium", "sm120-long"))

    def test_fixture_conformer_control_requires_explicit_opt_in(self):
        for opt_in in (False, True):
            for seed in (101, 102):
                with self.subTest(opt_in=opt_in, seed=seed), TemporaryDirectory() as temporary:
                    inference = ModuleType("runner.inference")
                    inference.__file__ = str(Path(temporary) / "runner/inference.py")
                    inference.InferenceRunner = type("InferenceRunner", (), {})
                    runner = ModuleType("runner")
                    runner.inference = inference
                    entry = ModuleType("opendde_kernel.integrations.opendde_runner")
                    entry.run = lambda: None
                    entry.uninstall_runner_hook = lambda: None
                    from opendde_kernel import integrations
                    # Five-sample route stays generic even under the experiment;
                    # the historical preprocessing control is a separate opt-in.
                    plan = selected(cc=(12, 0), fixture_sha=PRO_LONG_SHA, seed=seed,
                                    samples=5, experimental_fixture_profiles=opt_in)
                    with patch.dict("sys.modules", {"torch": ModuleType("torch"), "runner": runner,
                                                    "runner.inference": inference, entry.__name__: entry}), \
                            patch.object(integrations, "opendde_runner", entry, create=True), \
                            patch.object(converged_runner, "resolve", return_value=(plan, seed)), \
                            patch.object(converged_runner, "_install_conformer") as install, \
                            patch.dict(os.environ, {}, clear=True):
                        converged_runner.run()
                    self.assertEqual(install.call_count, int(opt_in and seed == 101))

    def test_runner_cleanup_on_exception(self):
        owner = SimpleNamespace(original=1)
        with self.assertRaisesRegex(RuntimeError, "sentinel"):
            with _restore_attributes(owner, ("original", "added")):
                owner.original, owner.added = 2, True
                raise RuntimeError("sentinel")
        self.assertEqual(vars(owner), {"original": 1})

    def test_native_consumer_startup_requires_all_reviewed_files(self):
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            expected = {}
            for name in converged_runner._NATIVE_STARTUP_SOURCES:
                path = root / name
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text(name)
                expected[name] = sha256(path.read_bytes()).hexdigest()
            with patch.object(converged_runner, '_NATIVE_STARTUP_SOURCES', expected):
                self.assertTrue(converged_runner._has_native_startup(root))
                for name in expected:
                    path = root / name
                    original = path.read_bytes()
                    path.write_bytes(original + b'changed')
                    self.assertFalse(converged_runner._has_native_startup(root))
                    path.write_bytes(original)
                (root / 'runner/inference.py').unlink()
                self.assertFalse(converged_runner._has_native_startup(root))

    def test_native_startup_does_not_install_legacy_initializer(self):
        with TemporaryDirectory() as temporary:
            inference = ModuleType('runner.inference')
            inference.__file__ = str(Path(temporary) / 'runner/inference.py')
            runner = ModuleType('runner')
            runner.inference = inference
            inference.InferenceRunner = type('InferenceRunner', (), {})
            original_init = inference.InferenceRunner.__init__
            entry = ModuleType('opendde_kernel.integrations.opendde_runner')
            entry.run = lambda: self.assertEqual(
                converged_runner.current_plan().route, 'sm80-native-startup')
            entry.uninstall_runner_hook = lambda: None
            from opendde_kernel import integrations

            with patch.dict('sys.modules', {'torch': ModuleType('torch'),
                                           'runner': runner, 'runner.inference': inference,
                                           entry.__name__: entry}), \
                    patch.object(integrations, 'opendde_runner', entry, create=True), \
                    patch.object(converged_runner, 'resolve', return_value=(selected(), 101)), \
                    patch.object(converged_runner, '_has_native_startup', return_value=True), \
                    patch.object(converged_runner, '_install_startup') as install:
                converged_runner.run()
            install.assert_not_called()
            self.assertIs(inference.InferenceRunner.__init__, original_init)
            self.assertFalse(hasattr(inference.InferenceRunner, '_opendde_strict_init_installed'))


class RequestPlanTests(unittest.TestCase):
    def test_reuse_only_versioned_same_index_and_token_count(self):
        calls = []

        def build(index, n):
            calls.append((index, n))
            return object()

        one = SimpleNamespace(_version=0, ndim=1)
        other = SimpleNamespace(_version=0, ndim=1)
        cache = RequestPlan(build)
        original = cache.lookup(one, 3)
        self.assertIs(cache.lookup(one, 3), original)
        one._version += 1
        changed = cache.lookup(one, 3)
        self.assertIsNot(changed, original)
        self.assertIsNot(cache.lookup(one, 4), changed)
        self.assertIsNot(cache.lookup(other, 4), changed)
        self.assertEqual((cache.builds, cache.hits, len(calls)), (4, 1, 4))

    def test_unversioned_index_revalidates(self):
        class Index:
            ndim = 1

            @property
            def _version(self):
                raise RuntimeError("Inference tensors do not track version counter.")

        index = Index()
        cache = RequestPlan(lambda *_: object())
        self.assertIsNot(cache.lookup(index, 3), cache.lookup(index, 3))
        self.assertEqual((cache.builds, cache.hits), (2, 0))

    def test_request_finalization_detects_unsafe_changes(self):
        idx = SimpleNamespace(_version=0, ndim=1, entries=[0, 1])
        cache = RequestPlan(lambda index, _: SimpleNamespace(index_snapshot=index.entries.copy()))
        cache.lookup(idx, 2)
        cache.lookup(idx, 2)
        cache.verify(lambda index, snapshot: index.entries == snapshot)
        idx.entries[1] = 0
        with self.assertRaisesRegex(RuntimeError, "atom map changed"):
            cache.verify(lambda index, snapshot: index.entries == snapshot)


if __name__ == "__main__":
    unittest.main()
