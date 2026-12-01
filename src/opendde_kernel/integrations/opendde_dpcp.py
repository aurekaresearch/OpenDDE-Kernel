"""Runtime-only DP-by-CP compatibility for OpenDDE Fold-CP training.

OpenDDE remains unmodified.  When ``LIFERNEL_CP_SIZE`` is present, this
module derives DP from the external launch, constructs contiguous CP groups
and strided DP groups, and makes OpenDDE's existing DDP wrapper synchronize
parameters only across equal CP coordinates.
"""

from __future__ import annotations

import hashlib
import os
from importlib import import_module
from typing import Any

_PATCHED = False
_ORIGINALS: dict[str, Any] = {}


def _requested_topology(world_size: int) -> tuple[int, int] | None:
    raw_cp = os.environ.get("LIFERNEL_CP_SIZE")
    if raw_cp in {None, ""}:
        # A one-process launch has exactly one valid topology.  Requiring a
        # redundant cp_size=1 breaks the public one-switch API
        # (``opendde_kernel.enable(mode="optimal")``) without protecting against an
        # ambiguous distributed launch.  Multi-process launches continue to
        # fail closed unless the caller selects CP explicitly.
        if world_size == 1:
            return 1, 1
        return None
    cp_size = int(raw_cp)
    if cp_size < 1 or world_size % cp_size:
        raise ValueError(
            f"WORLD_SIZE={world_size} must be divisible by cp_size={cp_size}"
        )
    inferred_dp = world_size // cp_size
    raw_dp = os.environ.get("LIFERNEL_DP_SIZE")
    if raw_dp not in {None, ""} and int(raw_dp) != inferred_dp:
        raise ValueError(
            "dp_size * cp_size must equal WORLD_SIZE; "
            f"got {raw_dp} * {cp_size} vs {world_size}"
        )
    return inferred_dp, cp_size


def _apply_config(configs: Any, world_size: int) -> tuple[int, int] | None:
    topology = _requested_topology(world_size)
    if topology is None:
        return None
    dp_size, cp_size = topology
    configs.foldcp_mode = "distributed" if cp_size > 1 else "single"
    configs.foldcp_size_dp = dp_size
    configs.foldcp_size_cp = cp_size
    os.environ["OPENDDE_FOLDCP_MODE"] = configs.foldcp_mode
    os.environ["OPENDDE_FOLDCP_SIZE_DP"] = str(dp_size)
    os.environ["OPENDDE_FOLDCP_SIZE_CP"] = str(cp_size)
    return topology


def install_opendde_dpcp_compatibility(trainer_type: type[Any]) -> bool:
    """Install reversible stage3 compatibility hooks on imported classes."""

    global _PATCHED
    if _PATCHED:
        return True

    try:
        config_module = import_module("opendde.distributed.foldcp.config")
        mesh_module = import_module("opendde.distributed.foldcp.mesh")
        train_module = import_module(trainer_type.__module__)
    except ModuleNotFoundError as error:
        if error.name in {
            "opendde",
            "opendde.distributed",
            "opendde.distributed.foldcp",
            "opendde.distributed.foldcp.config",
            "opendde.distributed.foldcp.mesh",
        }:
            return False
        raise

    FoldCPConfig = config_module.FoldCPConfig
    FoldCPProcessMesh = mesh_module.FoldCPProcessMesh
    original_validate = FoldCPConfig.validate
    original_create_descriptor = FoldCPProcessMesh.__dict__["create"]
    original_init_env = trainer_type.init_env
    original_init_model = trainer_type.init_model

    def validate(self: Any):
        if os.environ.get("LIFERNEL_CP_SIZE") in {None, ""}:
            return original_validate(self)
        if self.mode not in {"single", "distributed"}:
            raise ValueError("foldcp_mode must be 'single' or 'distributed'.")
        if int(self.size_dp) < 1 or int(self.size_cp) < 1:
            raise ValueError("foldcp_size_dp and foldcp_size_cp must be >= 1.")
        if self.mode == "single" and int(self.size_cp) != 1:
            raise ValueError("single Fold-CP mode requires cp_size=1")
        if self.mode == "distributed" and int(self.size_cp) <= 1:
            raise ValueError("distributed Fold-CP requires cp_size > 1")
        return self

    @classmethod
    def create(cls: type[Any], config: Any):
        import torch.distributed as dist

        if os.environ.get("LIFERNEL_CP_SIZE") in {None, ""}:
            return original_create_descriptor.__get__(None, cls)(config)
        config = config.validate()
        if not config.enabled:
            raise ValueError("FoldCPProcessMesh.create requires distributed mode")
        if not dist.is_available() or not dist.is_initialized():
            raise RuntimeError("torch.distributed must be initialized first")
        world_size = dist.get_world_size()
        topology = _requested_topology(world_size)
        assert topology is not None
        dp_size, cp_size = topology
        if (int(config.size_dp), int(config.size_cp)) != topology:
            raise ValueError("OpenDDE Fold-CP config conflicts with OpenDDE-Kernel topology")

        local_topology = {"size_dp": dp_size, "size_cp": cp_size}
        gathered_topologies: list[dict[str, int] | None] = [None] * world_size
        control_group = mesh_module.get_foldcp_cpu_control_group()
        dist.all_gather_object(
            gathered_topologies,
            local_topology,
            group=control_group,
        )
        if any(item != local_topology for item in gathered_topologies):
            raise RuntimeError(
                "distributed ranks requested different OpenDDE-Kernel DPxCP "
                f"topologies: {gathered_topologies}"
            )

        world_identity = id(dist.group.WORLD)
        cache_key = (world_identity, dp_size, cp_size)
        cached = mesh_module._PROCESS_MESH_CACHE.get(cache_key)
        if cached is not None:
            return cached
        established = mesh_module._PROCESS_MESH_TOPOLOGY.get(world_identity)
        if established is not None and established != topology:
            raise RuntimeError(
                f"Fold-CP topology is immutable: {established} vs {topology}"
            )

        rank = dist.get_rank()
        dp_rank, cp_rank = divmod(rank, cp_size)
        selected_cp_group = None
        selected_dp_group = None
        cp_ranks: tuple[int, ...] = ()
        dp_ranks: tuple[int, ...] = ()
        all_groups: list[Any] = []
        # All ranks execute new_group in the same order.
        for candidate_dp in range(dp_size):
            ranks = tuple(candidate_dp * cp_size + i for i in range(cp_size))
            group = dist.new_group(ranks=list(ranks))
            all_groups.append(group)
            if candidate_dp == dp_rank:
                selected_cp_group, cp_ranks = group, ranks
        for candidate_cp in range(cp_size):
            ranks = tuple(i * cp_size + candidate_cp for i in range(dp_size))
            group = dist.new_group(ranks=list(ranks))
            all_groups.append(group)
            if candidate_cp == cp_rank:
                selected_dp_group, dp_ranks = group, ranks
        assert selected_cp_group is not None and selected_dp_group is not None

        layout = mesh_module.FoldCP2DLayout((1, cp_size))
        mesh = cls(
            config=config,
            layout=layout,
            group_2d=selected_cp_group,
            group_row=selected_cp_group,
            cp_global_ranks=cp_ranks,
            cp_rank=cp_rank,
            coord=layout.to_coord(cp_rank),
        )
        # Keep the public OpenDDE dataclass unchanged; OpenDDE-Kernel-owned metadata
        # is attached dynamically for DDP and diagnostics.
        object.__setattr__(mesh, "group_dp", selected_dp_group)
        object.__setattr__(mesh, "dp_global_ranks", dp_ranks)
        object.__setattr__(mesh, "dp_rank", dp_rank)
        object.__setattr__(mesh, "_lifernel_groups", tuple(all_groups))
        mesh_module._PROCESS_MESH_CACHE[cache_key] = mesh
        mesh_module._PROCESS_MESH_TOPOLOGY[world_identity] = topology
        return mesh

    def init_env(self: Any, *args: Any, **kwargs: Any):
        world_size = int(os.environ.get("WORLD_SIZE", "1"))
        topology = _apply_config(self.configs, world_size)
        if topology is None:
            return original_init_env(self, *args, **kwargs)
        dp_size, cp_size = topology
        original_seed = train_module.seed_everything

        def seed_for_dp(*, seed: int, deterministic: bool):
            import torch.distributed as dist

            global_rank = dist.get_rank() if dist.is_initialized() else 0
            self.data_parallel_size = dp_size
            self.data_parallel_rank = global_rank // cp_size
            if not self.configs.deterministic_seed:
                text = f"({self.configs.seed},{self.data_parallel_rank},init_seed)"
                seed = int(hashlib.sha256(text.encode("utf8")).hexdigest(), 16)
                seed %= 2**32
            return original_seed(seed=seed, deterministic=deterministic)

        train_module.seed_everything = seed_for_dp
        try:
            result = original_init_env(self, *args, **kwargs)
        finally:
            train_module.seed_everything = original_seed
        self.data_parallel_size = dp_size
        self.data_parallel_rank = int(getattr(self.foldcp_mesh, "dp_rank"))
        return result

    def init_model(self: Any, *args: Any, **kwargs: Any):
        topology = _requested_topology(int(os.environ.get("WORLD_SIZE", "1")))
        if topology is None or topology[0] == 1 or topology[1] == 1:
            return original_init_model(self, *args, **kwargs)
        original_ddp = train_module.DDP

        def dpcp_ddp(module: Any, *ddp_args: Any, **ddp_kwargs: Any):
            ddp_kwargs.setdefault("process_group", self.foldcp_mesh.group_dp)
            return original_ddp(module, *ddp_args, **ddp_kwargs)

        train_module.DDP = dpcp_ddp
        try:
            return original_init_model(self, *args, **kwargs)
        finally:
            train_module.DDP = original_ddp

    _ORIGINALS.update(
        config_type=FoldCPConfig,
        validate=original_validate,
        mesh_type=FoldCPProcessMesh,
        create=original_create_descriptor,
        trainer_type=trainer_type,
        init_env=original_init_env,
        init_model=original_init_model,
    )
    FoldCPConfig.validate = validate
    FoldCPProcessMesh.create = create
    trainer_type.init_env = init_env
    trainer_type.init_model = init_model
    _PATCHED = True
    return True


def uninstall_opendde_dpcp_compatibility() -> None:
    global _PATCHED
    if not _PATCHED:
        return
    _ORIGINALS["config_type"].validate = _ORIGINALS["validate"]
    _ORIGINALS["mesh_type"].create = _ORIGINALS["create"]
    _ORIGINALS["trainer_type"].init_env = _ORIGINALS["init_env"]
    _ORIGINALS["trainer_type"].init_model = _ORIGINALS["init_model"]
    _ORIGINALS.clear()
    _PATCHED = False
