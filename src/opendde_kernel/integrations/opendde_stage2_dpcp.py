"""OpenDDE-Kernel-owned DP x CP runtime for no-FoldCP OpenDDE trainers.

The upstream model remains an ordinary single-card ``torch.nn.Module``.  This
adapter changes only process topology and the Pairformer execution selected by
OpenDDE-Kernel: contiguous ranks collaborate on one sample (CP), equal CP
coordinates form DDP groups, and the data sampler exposes only the inferred DP
dimension.  OpenDDE source files are never modified.
"""

from __future__ import annotations

import hashlib
import os
from dataclasses import dataclass
from importlib import import_module
from typing import Any

from opendde_kernel.integrations.opendde_dpcp import _requested_topology

_PATCHED = False
_ORIGINALS: dict[str, Any] = {}


@dataclass(frozen=True)
class Stage2DPCPTopology:
    dp_size: int
    cp_size: int
    dp_rank: int
    cp_rank: int
    group_dp: Any
    group_cp: Any
    dp_global_ranks: tuple[int, ...]
    cp_global_ranks: tuple[int, ...]
    all_groups: tuple[Any, ...]


class _AttributeProxy:
    def __init__(self, target: Any, **overrides: Any) -> None:
        self._target = target
        self._overrides = overrides

    def __getattr__(self, name: str) -> Any:
        if name in self._overrides:
            return self._overrides[name]
        return getattr(self._target, name)


def _create_topology(dp_size: int, cp_size: int) -> Stage2DPCPTopology:
    import torch.distributed as dist

    if dp_size == 1 and cp_size == 1:
        # OpenDDE deliberately skips init_process_group for a one-process
        # launch.  P1 still needs a topology object so the same trainer hook
        # can publish its execution plan, but it must not manufacture a
        # process group or call distributed APIs that require one.
        world_group = dist.group.WORLD if dist.is_initialized() else None
        return Stage2DPCPTopology(
            dp_size=1,
            cp_size=1,
            dp_rank=0,
            cp_rank=0,
            group_dp=world_group,
            group_cp=world_group,
            dp_global_ranks=(0,),
            cp_global_ranks=(0,),
            all_groups=(),
        )
    rank = dist.get_rank()
    dp_rank, cp_rank = divmod(rank, cp_size)
    group_cp = group_dp = None
    cp_global_ranks: tuple[int, ...] = ()
    dp_global_ranks: tuple[int, ...] = ()
    groups: list[Any] = []
    # Every global rank must create groups in the same order.
    for candidate_dp in range(dp_size):
        ranks = tuple(candidate_dp * cp_size + i for i in range(cp_size))
        group = dist.new_group(list(ranks))
        groups.append(group)
        if candidate_dp == dp_rank:
            group_cp, cp_global_ranks = group, ranks
    for candidate_cp in range(cp_size):
        ranks = tuple(i * cp_size + candidate_cp for i in range(dp_size))
        group = dist.new_group(list(ranks))
        groups.append(group)
        if candidate_cp == cp_rank:
            group_dp, dp_global_ranks = group, ranks
    assert group_cp is not None and group_dp is not None
    return Stage2DPCPTopology(
        dp_size=dp_size,
        cp_size=cp_size,
        dp_rank=dp_rank,
        cp_rank=cp_rank,
        group_dp=group_dp,
        group_cp=group_cp,
        dp_global_ranks=dp_global_ranks,
        cp_global_ranks=cp_global_ranks,
        all_groups=tuple(groups),
    )


def create_opendde_nocp_topology() -> Stage2DPCPTopology:
    """Create the requested no-FoldCP topology after distributed init.

    Both training and inference use this one constructor, so contiguous CP
    groups and strided DP groups cannot silently disagree between tasks.
    ``LIFERNEL_CP_SIZE`` is required for a distributed launch: OpenDDE-Kernel never
    guesses that multiple workers should stop being ordinary data parallelism.
    P1 defaults to its only possible topology so the public one-switch API does
    not require a redundant ``cp_size=1`` argument.
    """

    import torch.distributed as dist

    world_size = (
        dist.get_world_size()
        if dist.is_available() and dist.is_initialized()
        else int(os.environ.get("WORLD_SIZE", "1"))
    )
    requested = _requested_topology(world_size)
    if requested is None:
        raise RuntimeError(
            "LIFERNEL_CP_SIZE is required for the no-FoldCP topology"
        )
    return _create_topology(*requested)


def opendde_nocp_data_parallel_coordinates() -> tuple[int, int]:
    """Return sampler coordinates for a DP x CP no-FoldCP launch."""

    import torch.distributed as dist

    world_size = (
        dist.get_world_size()
        if dist.is_available() and dist.is_initialized()
        else int(os.environ.get("WORLD_SIZE", "1"))
    )
    requested = _requested_topology(world_size)
    if requested is None:
        raise RuntimeError(
            "LIFERNEL_CP_SIZE is required for no-FoldCP sampler coordinates"
        )
    dp_size, cp_size = requested
    rank = (
        dist.get_rank()
        if dist.is_available() and dist.is_initialized()
        else int(os.environ.get("RANK", "0"))
    )
    return dp_size, rank // cp_size


def _enforce_cp_safe_dataloader_timeout(configs: Any, cp_size: int) -> bool:
    """Prevent rank-local timeout retries from desynchronizing a CP group.

    OpenDDE synchronizes the final batch status only after each rank finishes
    its local retry loop.  With more than one retry, a timed-out CP rank can
    advance its sampler independently and later report ``OK`` for the next
    sample while its peers report ``OK`` for the original sample.  Limiting a
    CP launch to one timeout makes the first timeout report ``SKIP`` at the
    existing global status collective; fast peers wait there and every rank
    advances exactly one sampler position before continuing.

    P1 and ordinary DP launches retain the user's retry policy.
    """

    if cp_size <= 1:
        return False
    data = configs.data
    timeout_seconds = float(data.get("train_dataloader_timeout_seconds", 0))
    max_retries = int(data.get("train_dataloader_timeout_max_retries", 0))
    if timeout_seconds <= 0 or max_retries == 1:
        return False
    data.train_dataloader_timeout_max_retries = 1
    return True


def _batch_token_count(batch: Any) -> int | None:
    """Return OpenDDE's real (pre-padding) token count when available."""

    try:
        value = batch["basic"]["N_token"]
    except (KeyError, TypeError):
        return None
    if hasattr(value, "numel"):
        if int(value.numel()) != 1:
            return None
        value = value.detach().item()
    return int(value)


def _cp_sample_has_empty_rank(n_token: int, cp_size: int) -> bool:
    if cp_size <= 1:
        return False
    width = (int(n_token) + int(cp_size) - 1) // int(cp_size)
    return (int(cp_size) - 1) * width >= int(n_token)


def _synchronize_cp_gradients(trainer: Any, topology: Stage2DPCPTopology) -> None:
    import torch
    import torch.distributed as dist

    limit = int(os.environ.get("LIFERNEL_CP_GRAD_BUCKET_BYTES", str(32 << 20)))
    buckets: dict[
        tuple[torch.device, torch.dtype],
        list[tuple[torch.nn.Parameter, torch.Tensor]],
    ] = {}
    sizes: dict[tuple[torch.device, torch.dtype], int] = {}

    def flush(bucket: list[tuple[torch.nn.Parameter, torch.Tensor]]) -> None:
        if not bucket:
            return
        gradients = [gradient for _parameter, gradient in bucket]
        flat = torch._utils._flatten_dense_tensors(gradients)
        # The Stage2 compatibility path executes one complete model/loss on
        # every CP rank.  Its Ring derivative already reconstructs complete
        # parameter gradients, so summing/averaging them is both unnecessary
        # and numerically different from the frozen Torch rank-0 semantics.
        # Make CP rank 0 authoritative and copy its exact bytes instead.
        dist.broadcast(
            flat,
            src=topology.cp_global_ranks[0],
            group=topology.group_cp,
        )
        for gradient, synchronized in zip(
            gradients,
            torch._utils._unflatten_dense_tensors(flat, gradients),
            strict=True,
        ):
            gradient.copy_(synchronized)
        for parameter, gradient in bucket:
            if parameter.grad is None:
                parameter.grad = gradient
        bucket.clear()

    parameters = [
        parameter
        for parameter in trainer.raw_model.parameters()
        if parameter.requires_grad
    ]
    if not parameters:
        return
    # All Stage2 replicas must traverse the same graph.  Refuse to construct
    # mismatched flat buffers rather than silently mixing unrelated tensors.
    present = torch.tensor(
        [parameter.grad is not None for parameter in parameters],
        device=parameters[0].device,
        dtype=torch.int32,
    )
    dist.all_reduce(present, op=dist.ReduceOp.SUM, group=topology.group_cp)
    invalid = (present != 0) & (present != topology.cp_size)
    if bool(invalid.any()):
        raise RuntimeError("Stage2 CP ranks produced different parameter-gradient sets")
    for index, parameter in enumerate(parameters):
        if int(present[index]) == 0:
            continue
        gradient = parameter.grad
        assert gradient is not None
        if gradient.is_sparse:
            raise RuntimeError("OpenDDE-Kernel CP requires dense parameter gradients")
        key = (gradient.device, gradient.dtype)
        bucket = buckets.setdefault(key, [])
        size = gradient.numel() * gradient.element_size()
        if bucket and sizes.get(key, 0) + size > limit:
            flush(bucket)
            sizes[key] = 0
        bucket.append((parameter, gradient))
        sizes[key] = sizes.get(key, 0) + size
        if size >= limit:
            flush(bucket)
            sizes[key] = 0
    for bucket in buckets.values():
        flush(bucket)


def install_opendde_stage2_dpcp(trainer_type: type[Any]) -> bool:
    """Install reversible Stage2 hooks when ``LIFERNEL_CP_SIZE`` is set."""

    global _PATCHED
    if _PATCHED:
        return True
    if os.environ.get("LIFERNEL_CP_SIZE") in {None, ""}:
        return False

    # A native Fold-CP release owns its own model topology and is handled by
    # ``opendde_dpcp``.  This module is exclusively for the DDP-only trainer.
    try:
        import_module("opendde.distributed.foldcp.config")
    except ModuleNotFoundError as error:
        if (
            error.name
            and not "opendde.distributed.foldcp.config".startswith(f"{error.name}.")
            and error.name != "opendde.distributed.foldcp.config"
        ):
            raise
    else:
        return False

    # Some inference-only releases (and lightweight embedding applications)
    # expose ``runner.train.AF3Trainer`` only as a compatibility stub.  They
    # are valid OpenDDE-Kernel consumers, but do not provide the Stage2 lifecycle
    # that this adapter wraps.  Treat that shape as unsupported instead of
    # failing ``opendde_kernel.enable()`` while merely publishing a CP plan.
    required_lifecycle = ("init_env", "init_model", "init_data", "update")
    if any(not hasattr(trainer_type, name) for name in required_lifecycle):
        return False

    train_module = import_module(trainer_type.__module__)
    loader_module = import_module("opendde.data.pipeline.dataloader")
    original_init_env = trainer_type.init_env
    original_init_model = trainer_type.init_model
    original_init_data = trainer_type.init_data
    original_train_step = trainer_type.train_step
    original_update = trainer_type.update

    def init_env(self: Any, *args: Any, **kwargs: Any):
        world_size = int(os.environ.get("WORLD_SIZE", "1"))
        topology_request = _requested_topology(world_size)
        if topology_request is None:
            return original_init_env(self, *args, **kwargs)
        dp_size, cp_size = topology_request
        global_rank = int(os.environ.get("RANK", "0"))
        dp_rank = global_rank // cp_size
        original_seed = train_module.seed_everything

        def seed_for_dp(*, seed: int, deterministic: bool):
            if not self.configs.deterministic_seed:
                text = f"({self.configs.seed},{dp_rank},init_seed)"
                seed = int(hashlib.sha256(text.encode("utf8")).hexdigest(), 16)
                seed %= 2**32
            return original_seed(seed=seed, deterministic=deterministic)

        train_module.seed_everything = seed_for_dp
        try:
            result = original_init_env(self, *args, **kwargs)
        finally:
            train_module.seed_everything = original_seed
        topology = _create_topology(dp_size, cp_size)
        self._lifernel_nocp_topology = topology
        self._lifernel_stage2_topology = topology  # Compatibility with v0.3.
        self.data_parallel_size = dp_size
        self.data_parallel_rank = topology.dp_rank
        return result

    def init_model(self: Any, *args: Any, **kwargs: Any):
        topology = getattr(self, "_lifernel_stage2_topology", None)
        if topology is None:
            return original_init_model(self, *args, **kwargs)
        original_ddp = train_module.DDP

        def dpcp_ddp(module: Any, *ddp_args: Any, **ddp_kwargs: Any):
            ddp_kwargs.setdefault("process_group", topology.group_dp)
            return original_ddp(module, *ddp_args, **ddp_kwargs)

        train_module.DDP = dpcp_ddp
        try:
            result = original_init_model(self, *args, **kwargs)
        finally:
            train_module.DDP = original_ddp
        self.raw_model._lifernel_nocp_topology = topology
        self.raw_model._lifernel_stage2_topology = topology
        return result

    def init_data(self: Any, *args: Any, **kwargs: Any):
        topology = getattr(self, "_lifernel_stage2_topology", None)
        if topology is None:
            return original_init_data(self, *args, **kwargs)
        timeout_policy_changed = _enforce_cp_safe_dataloader_timeout(
            self.configs, topology.cp_size
        )
        if timeout_policy_changed and topology.cp_rank == 0:
            self.print(
                "OpenDDE-Kernel CP safety: set "
                "data.train_dataloader_timeout_max_retries=1 so a timeout "
                "is skipped collectively before CP ranks enter different "
                "samples."
            )
        original_wrapper = train_module.DIST_WRAPPER
        original_loader_dist = loader_module.dist
        train_module.DIST_WRAPPER = _AttributeProxy(
            original_wrapper,
            world_size=topology.dp_size,
            rank=topology.dp_rank,
        )
        loader_module.dist = _AttributeProxy(
            original_loader_dist,
            get_rank=lambda *args, **kwargs: topology.dp_rank,
        )
        try:
            return original_init_data(self, *args, **kwargs)
        finally:
            train_module.DIST_WRAPPER = original_wrapper
            loader_module.dist = original_loader_dist

    def update(self: Any, *args: Any, **kwargs: Any):
        topology = getattr(self, "_lifernel_stage2_topology", None)
        if topology is not None and topology.cp_size > 1:
            # AF3Trainer calls update after backward and GradScaler.unscale_.
            _synchronize_cp_gradients(self, topology)
        return original_update(self, *args, **kwargs)

    def train_step(self: Any, batch: Any, is_update_step: bool):
        topology = getattr(self, "_lifernel_stage2_topology", None)
        n_token = _batch_token_count(batch)
        if (
            topology is not None
            and n_token is not None
            and _cp_sample_has_empty_rank(n_token, topology.cp_size)
        ):
            # A rank with no real token owns no differentiable loss and exits
            # backward while its peers enter CP collectives.  Skip this rare,
            # structurally invalid CP geometry on every rank before forward;
            # the sampler remains aligned and the next batch proceeds safely.
            if topology.cp_rank == 0:
                self.print(
                    "OpenDDE-Kernel CP safety: skipped training sample with "
                    f"N_token={n_token}, CP={topology.cp_size} because equal "
                    "row sharding would leave a rank without a loss graph."
                )
            return train_module.TrainStepResult(
                timings={
                    "forward": 0.0,
                    "loss": 0.0,
                    "backward": 0.0,
                    "nan_check": 0.0,
                    "nan_skipped": 0.0,
                    "optimizer_step": 0.0,
                    "compute_total": 0.0,
                    "short_cp_skipped": 1.0,
                },
                optimizer_updated=False,
            )
        return original_train_step(self, batch, is_update_step=is_update_step)

    _ORIGINALS.update(
        trainer_type=trainer_type,
        init_env=original_init_env,
        init_model=original_init_model,
        init_data=original_init_data,
        train_step=original_train_step,
        update=original_update,
    )
    trainer_type.init_env = init_env
    trainer_type.init_model = init_model
    trainer_type.init_data = init_data
    trainer_type.train_step = train_step
    trainer_type.update = update
    _PATCHED = True
    return True


def uninstall_opendde_stage2_dpcp() -> None:
    global _PATCHED
    if not _PATCHED:
        return
    trainer_type = _ORIGINALS["trainer_type"]
    trainer_type.init_env = _ORIGINALS["init_env"]
    trainer_type.init_model = _ORIGINALS["init_model"]
    trainer_type.init_data = _ORIGINALS["init_data"]
    trainer_type.train_step = _ORIGINALS["train_step"]
    trainer_type.update = _ORIGINALS["update"]
    _ORIGINALS.clear()
    _PATCHED = False


# Generic product names for Stage3-noCP and future no-FoldCP releases.  The
# old names remain import-compatible for already published internal wheels.
OpenDDENoCPTopology = Stage2DPCPTopology
install_opendde_nocp_dpcp = install_opendde_stage2_dpcp
uninstall_opendde_nocp_dpcp = uninstall_opendde_stage2_dpcp
