"""Single-card model integration with general device routes by default.

Usage is the same as the normal OpenDDE runner:
    python -m opendde_kernel.integrations.converged_runner pred ...

Fixture-specific historical benchmark profiles and conformer controls require
LIFERNEL_EXPERIMENTAL_FIXTURE_PROFILES=1. They are never a general default.
"""
from __future__ import annotations

from contextlib import ExitStack, contextmanager
from contextvars import ContextVar
from dataclasses import asdict, replace
from functools import wraps
from hashlib import sha256
from importlib import metadata
import json
import os
from pathlib import Path
import sys
from threading import Lock
from types import FunctionType

from opendde_kernel.integrations.converged_policy import PRO_LONG_SHA, choose_plan

_PLAN = ContextVar("lifernel_converged_p1_plan", default=None)
_RUN_LOCK = Lock()
_CONFORMER_LOCK = Lock()
_A800_SOURCES = {
    "opendde/model/triangular/layers.py": "b9e307d700b72f657f48f33000ad22e676b23d85f43d89c9f7173a9fbb4e908a",
    "opendde/model/modules/primitives.py": "fc59550ca9954dd926b21e28544d8f1f45b5f6bf724da93a59e82ece7d219f16",
}
# trainer-split-h200 already skips temporary initialisation before its strict
# checkpoint load. Do not layer the old consumer's RNG-consuming shortcut on
# top, or present its uninstalled thread policy as active on this consumer.
_NATIVE_STARTUP_SOURCES = {
    "runner/inference.py": "bf2085ad2082e12b9a852fadf12c8b537611e8b911e9695b28a1dce60983c15a",
    "opendde/model/triangular/layers.py": "d3afa8895267deac2cb47f4fedd4b2823578d18cbe0ae07bb998d86af98a3e05",
    "opendde/model/modules/primitives.py": "fc59550ca9954dd926b21e28544d8f1f45b5f6bf724da93a59e82ece7d219f16",
}
_PARSER_SHA = "8e51d63a9d84a5408490a5344a0da693ca0f302df2e580e9459a79b43b187319"
_CONFORMER_FIXTURES = {
    ((12, 0), PRO_LONG_SHA): "2025.09.6",
    ((9, 0), "454e7653876ee235e85b3565ce58c8e97834b333da7949bcd49d1f45a92137cd"): "2025.09.6",
}
_STARTUP_ATTRS = ("__init__", "_opendde_strict_init_installed", "_opendde_strict_init_policy",
                  "_opendde_strict_init_wrapper")
_MISSING = object()


def current_plan():
    return _PLAN.get()


def _sha(path):
    return sha256(Path(path).read_bytes()).hexdigest()


def _argument(argv, *names):
    hits = []
    for i, argument in enumerate(argv):
        name, sep, value = argument.partition("=")
        if name not in names:
            continue
        if sep:
            hits.append(value)
        elif i + 1 < len(argv) and not argv[i + 1].startswith("-"):
            hits.append(argv[i + 1])
        else:
            return None
    return hits[0] if len(hits) == 1 else None


def _number(value):
    return int(value) if value is not None and value.isdecimal() else None


def _switch(environ, name, default):
    value = environ.get(name, default)
    if value not in ("0", "1"):
        raise ValueError(name + " must be 0 or 1")
    return value == "1"


def resolve(argv, environ, torch, consumer):
    backend = environ.get("LIFERNEL_INFERENCE_BACKEND", "opendde_kernel").strip().lower()
    if not argv or argv[0] != "pred":
        raise ValueError("converged_runner only supports the explicit pred command")
    if backend not in {"opendde_kernel", "bioir", "torch", "cueq"}:
        raise ValueError("converged_runner requires an explicit supported inference backend")
    devices = torch.cuda.device_count()
    if devices != 1 or environ.get("WORLD_SIZE", "1") != "1" or environ.get("LIFERNEL_CP_SIZE", "1") != "1":
        raise ValueError("converged_runner requires exactly one visible GPU; use the normal runner for multi-GPU")
    cc = tuple(torch.cuda.get_device_capability(0))
    fixture = _argument(argv, "-i", "--input_json_path")
    fixture_sha = _sha(fixture) if fixture and Path(fixture).is_file() else None
    dtype = _argument(argv, "--dtype")
    seed = _number(_argument(argv, "--seeds"))
    samples = _number(_argument(argv, "--sample", "--sample_diffusion.N_sample"))
    plan = choose_plan(
        backend=backend, cc=cc, devices=devices, world_size=1, cp_size=1,
        dtype=dtype, samples=samples, seed=seed, fixture_sha=fixture_sha,
        enable_startup_threads=_switch(environ, "LIFERNEL_CONVERGED_A800_THREADS", "1"),
        fp8=environ.get("LIFERNEL_FP8", "0").strip().lower() not in ("0", "", "off", "false"),
        experimental_fixture_profiles=_switch(environ, "LIFERNEL_EXPERIMENTAL_FIXTURE_PROFILES", "0"),
    )
    if plan.route in ("sm90-medium", "sm120-long"):
        full = (_number(_argument(argv, "--step", "--sample_diffusion.N_step")) == 200
                and _number(_argument(argv, "--cycle", "--model.N_cycle")) == 10)
        if not full:
            plan = replace(plan, route="sm90" if plan.route == "sm90-medium" else "sm120")
    if plan.route == "sm90-medium":
        from opendde_kernel.integrations.converged_sm90 import verify_consumer

        try:
            valid = metadata.version("bionemo-ir") == "0.2.1" and verify_consumer(consumer)
        except metadata.PackageNotFoundError:
            valid = False
        if not valid:
            plan = replace(plan, route="torch-h20-consumer-mismatch", backend="torch")
    return plan, seed


@contextmanager
def _environment(values):
    original = {key: os.environ.get(key) for key in values}
    os.environ.update(values)
    try:
        yield
    finally:
        for key, previous in original.items():
            if previous is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = previous


@contextmanager
def _restore_attributes(owner, names):
    prior = {name: vars(owner).get(name, _MISSING) for name in names}
    try:
        yield
    finally:
        for name, previous in prior.items():
            if previous is _MISSING:
                if name in vars(owner):
                    delattr(owner, name)
            else:
                setattr(owner, name, previous)


def _install_startup(runner_class, consumer):
    from opendde_kernel.integrations.checkpoint_initialization import (
        StartupThreadPolicyError, install_strict_checkpoint_runner,
    )

    try:
        if any(_sha(consumer / name) != expected for name, expected in _A800_SOURCES.items()):
            return False
    except OSError:
        return False
    if hasattr(runner_class, "init_model") or getattr(runner_class, "_opendde_strict_init_installed", False):
        return False
    try:
        install_strict_checkpoint_runner(runner_class, startup_num_threads=1, exclusive_startup=True)
    except StartupThreadPolicyError:
        # Installation is preflight-only; never retry a started constructor.
        return False
    return True


def _has_native_startup(consumer):
    """Recognize the reviewed consumer; leave its init/load behaviour intact."""
    try:
        return all(_sha(consumer / name) == expected
                   for name, expected in _NATIVE_STARTUP_SOURCES.items())
    except OSError:
        return False


def _install_sm90_predict(runner_class):
    from opendde_kernel.integrations.converged_sm90 import H20Medium

    original = runner_class.predict
    msa_experiment = _switch(os.environ, "LIFERNEL_CONVERGED_H20_MSA_EXPERIMENT", "0")

    @wraps(original)
    def predict(self, data, *args, **kwargs):
        session = getattr(self, "_lifernel_converged_h20_session", None)
        if session is None:
            session = H20Medium(self.model, msa_experiment=msa_experiment)
            self._lifernel_converged_h20_session = session
        if session.model is not self.model:
            raise RuntimeError("H20 runner model ownership changed")
        return session.call(lambda: original(self, data, *args, **kwargs), data)

    runner_class.predict = predict


def _install_sm120_predict(runner_class):
    from opendde_kernel.ops import pair_transition

    original = runner_class.predict

    @wraps(original)
    def predict(self, data, *args, **kwargs):
        if (tuple(data[k] for k in ("N_token", "N_atom", "N_msa")) != (1211, 9339, 16384)
                or int(data["input_feature_dict"]["inference_seed"]) != 101
                or self.model.training):
            raise RuntimeError("SM120 long fast route did not receive the qualified fixture")
        stack = self.model.pairformer_stack
        if len(stack.blocks) != 48 or stack.training:
            raise RuntimeError("SM120 long Pairformer contract changed")
        forward = stack.forward
        previous = vars(stack).get("forward", _MISSING)
        hits = {}

        @wraps(forward)
        def profiled(*a, **kw):
            with pair_transition.converged_projection_scope(hits):
                return forward(*a, **kw)

        stack.forward = profiled
        try:
            out = original(self, data, *args, **kwargs)
        finally:
            if previous is _MISSING:
                del stack.forward
            else:
                stack.forward = previous
        if hits != {524288: 960, 417945: 480}:
            raise RuntimeError(f"SM120 long projection coverage changed: {hits}")
        print("CONVERGED_SM120=" + json.dumps(dict(calls=hits, scope="main Pairformer only")), flush=True)
        return out

    runner_class.predict = predict


def _install_conformer(runner_class, requested_seed, rdkit_version):
    """Share the exact fixture-level conformer policy across all three arms."""
    from opendde.data.inference import json_parser
    from rdkit import rdBase

    if rdBase.rdkitVersion != rdkit_version or _sha(json_parser.__file__) != _PARSER_SHA:
        raise RuntimeError("7ait conformer control requires the reviewed RDKit and consumer")
    original_parse = json_parser.smiles_to_atom_info
    original_job = runner_class.predict_job
    if original_parse.__closure__ is not None or "AllChem" not in original_parse.__code__.co_names:
        raise RuntimeError("7ait conformer callsite changed")
    allchem = json_parser.AllChem

    @wraps(original_job)
    def job(self, task, seed):
        if int(seed) != requested_seed or json_parser.smiles_to_atom_info is not original_parse:
            raise RuntimeError("unexpected 7ait conformer seed or parser ownership")
        if not _CONFORMER_LOCK.acquire(blocking=False):
            raise RuntimeError("conformer control requires a single owned prediction")
        coordinates = []

        class ScopedAllChem:
            def __getattr__(self, name):
                return getattr(allchem, name)

            def EmbedMolecule(self, molecule, *args, **kwargs):
                if args or "randomSeed" in kwargs:
                    raise RuntimeError("unexpected 7ait conformer arguments")
                code = allchem.EmbedMolecule(molecule, randomSeed=int(seed), **kwargs)
                if code == 0:
                    coordinates.append(sha256(molecule.GetConformer().GetPositions().tobytes()).hexdigest())
                return code

        try:
            parser = FunctionType(original_parse.__code__, dict(original_parse.__globals__, AllChem=ScopedAllChem()),
                                  original_parse.__name__, original_parse.__defaults__)
            parser.__kwdefaults__ = original_parse.__kwdefaults__
            json_parser.smiles_to_atom_info = parser
            try:
                out = original_job(self, task, seed)
            finally:
                if json_parser.smiles_to_atom_info is parser:
                    json_parser.smiles_to_atom_info = original_parse
                else:
                    raise RuntimeError("7ait parser ownership changed during prediction")
            if len(coordinates) != 1:
                raise RuntimeError("expected one successful 7ait conformer")
            print("CONVERGED_CONFORMER=" + json.dumps(dict(
                seed=int(seed), coordinates_sha256=coordinates[0])), flush=True)
            return out
        finally:
            _CONFORMER_LOCK.release()

    runner_class.predict_job = job


def run():
    import torch
    from runner import inference
    from opendde_kernel.integrations import opendde_runner

    if not _RUN_LOCK.acquire(blocking=False):
        raise RuntimeError("converged_runner is a single owned CLI process")
    try:
        runner_class = inference.InferenceRunner
        if any(hasattr(runner_class, key) for key in ("_lifernel_original_init_model", "_lifernel_original_init")):
            raise RuntimeError("converged_runner must run before other OpenDDE-Kernel hooks")
        consumer = Path(inference.__file__).resolve().parent.parent
        plan, seed = resolve(sys.argv[1:], os.environ, torch, consumer)
        with ExitStack() as scope:
            scope.enter_context(_restore_attributes(runner_class, (*_STARTUP_ATTRS, "predict", "predict_job")))
            if plan.route == "sm80-startup":
                if _has_native_startup(consumer):
                    plan = replace(plan, route="sm80-native-startup")
                elif not _install_startup(runner_class, consumer):
                    plan = replace(plan, route="sm80-startup-declined")
            if plan.route == "sm90-medium":
                _install_sm90_predict(runner_class)
            if plan.route == "sm120-long":
                _install_sm120_predict(runner_class)
            rdkit_version = _CONFORMER_FIXTURES.get((plan.cc, plan.fixture_sha))
            if plan.experimental_fixture_profiles and rdkit_version and seed == 101:
                _install_conformer(runner_class, seed, rdkit_version)
            values = {"LIFERNEL_INFERENCE_BACKEND": plan.backend}
            if plan.backend == "opendde_kernel":
                defaults = dict(LIFERNEL_COMPONENT_PROFILE="pairformer", LIFERNEL_FALLBACK_BACKEND="cueq",
                                LIFERNEL_FLASHPAIRFORMER="1", LIFERNEL_DIFFUSION_PAIR_BIAS_FUSION="1",
                                LIFERNEL_TUNE="cache", LIFERNEL_FP8="0")
                values.update({key: os.environ.get(key, val) for key, val in defaults.items()})
            if plan.route in ("sm90-medium", "sm120-long"):
                required = {"LIFERNEL_COMPONENT_PROFILE": "pairformer", "LIFERNEL_FALLBACK_BACKEND": "cueq",
                            "LIFERNEL_FP8": "0", "LIFERNEL_DIFFUSION_PAIR_BIAS_FUSION": "1"}
                if plan.route == "sm90-medium":
                    required.update(LIFERNEL_TRIMUL_MEMBER="fpf-exact", LIFERNEL_DIFFUSION_CUDA_GRAPH="1")
                for key, expected in required.items():
                    if os.environ.get(key, expected) != expected:
                        raise ValueError(f"{plan.route} requires {key}={expected}")
                values.update(required)
            if plan.backend in {"bioir", "torch"}:
                # Controls may not inherit candidate-only component settings.
                values["LIFERNEL_DIFFUSION_PAIR_BIAS_FUSION"] = "0"
            scope.enter_context(_environment(values))
            token = _PLAN.set(plan)
            scope.callback(_PLAN.reset, token)
            scope.callback(opendde_runner.uninstall_runner_hook)
            print("CONVERGED_PLAN=" + json.dumps(asdict(plan), sort_keys=True), flush=True)
            opendde_runner.run()
    finally:
        _RUN_LOCK.release()


if __name__ == "__main__":
    # runpy's __main__ is a separate module; use the canonical context owner.
    from opendde_kernel.integrations.converged_runner import run as canonical_run

    canonical_run()
