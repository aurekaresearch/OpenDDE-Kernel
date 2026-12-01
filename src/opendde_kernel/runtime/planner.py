"""Pure resource planning; this module never initializes worker processes."""

from __future__ import annotations

from opendde_kernel.parallel import ParallelConfig, ParallelMode, ResourcePlan


def plan_resources(config: ParallelConfig, worker_count: int) -> ResourcePlan:
    """Resolve and validate a single, DP, CP, or DP-by-CP request.

    With no dimensions, ``auto`` remains throughput-oriented pure DP.  If one
    of ``dp_size``/``cp_size`` is given, the other dimension is inferred from
    the launched worker count.  This makes an eight-worker launch with
    ``cp_size=4`` unambiguously resolve to DP2 x CP4.
    """

    if not isinstance(worker_count, int) or worker_count < 1:
        raise ValueError("worker_count must be a positive integer")
    if config.devices is not None and len(config.devices) != worker_count:
        raise ValueError("worker_count must match the explicitly selected devices")
    for name in ("tp_size", "sp_size", "pp_size"):
        value = getattr(config, name)
        if value not in (None, 1):
            raise NotImplementedError(f"{name} is reserved but not supported in v0.1")

    mode = config.mode
    if mode is ParallelMode.AUTO:
        if config.cp_size is None and config.dp_size is None:
            cp_size, dp_size = 1, worker_count
        elif config.cp_size is None:
            dp_size = int(config.dp_size)
            if worker_count % dp_size:
                raise ValueError("worker_count must be divisible by dp_size")
            cp_size = worker_count // dp_size
        elif config.dp_size is None:
            cp_size = int(config.cp_size)
            if worker_count % cp_size:
                raise ValueError("worker_count must be divisible by cp_size")
            dp_size = worker_count // cp_size
        else:
            cp_size, dp_size = int(config.cp_size), int(config.dp_size)
        if dp_size * cp_size != worker_count:
            raise ValueError("dp_size * cp_size must equal worker_count")
        mode = (
            ParallelMode.SINGLE
            if worker_count == 1
            else ParallelMode.CP
            if cp_size > 1
            else ParallelMode.DP
        )
        return ResourcePlan(
            mode,
            worker_count,
            config.devices,
            dp_size=dp_size,
            cp_size=cp_size,
        )

    if mode is ParallelMode.SINGLE:
        if worker_count != 1:
            raise ValueError("single mode requires exactly one worker")
        if config.cp_size not in (None, 1) or config.dp_size not in (None, 1):
            raise ValueError("single mode requires cp_size=dp_size=1")
        return ResourcePlan(mode, worker_count, config.devices, dp_size=1, cp_size=1)

    if mode is ParallelMode.DP:
        if config.cp_size not in (None, 1):
            raise ValueError("mode='dp' requires cp_size=1; use mode='cp' for DPxCP")
        dp_size = worker_count if config.dp_size is None else config.dp_size
        if dp_size != worker_count:
            raise ValueError("pure DP requires dp_size to equal worker_count")
        return ResourcePlan(mode, worker_count, config.devices, dp_size=dp_size, cp_size=1)

    if mode is ParallelMode.CP:
        cp_size = config.cp_size
        if cp_size is None:
            raise ValueError("CP mode requires an explicit cp_size")
        if cp_size == 1:
            if config.dp_size not in (None, 1) or worker_count != 1:
                raise ValueError("cp_size=1 in CP mode normalizes only one worker")
            return ResourcePlan(
                ParallelMode.SINGLE,
                worker_count,
                config.devices,
                dp_size=1,
                cp_size=1,
            )
        if worker_count % cp_size:
            raise ValueError("worker_count must be divisible by cp_size")
        inferred_dp = worker_count // cp_size
        dp_size = inferred_dp if config.dp_size is None else config.dp_size
        if dp_size != inferred_dp:
            raise ValueError("dp_size * cp_size must equal worker_count")
        return ResourcePlan(
            mode,
            worker_count,
            config.devices,
            dp_size=dp_size,
            cp_size=cp_size,
        )

    raise AssertionError(f"unhandled parallel mode: {mode}")
