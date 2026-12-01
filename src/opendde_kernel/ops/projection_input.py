"""Reuse activation conversion storage with independent backward edges."""

import torch
import torch.nn.functional as F

from opendde_kernel.ops.cuda_library import load_cuda_library


def shared_projection_linear(source, cached=None):
    """Return a per-forward projection closure for a non-leaf FP32 activation.

    Each invocation retains its own cast-back edge; only forward storage is
    shared. An internal caller can provide a matching detached conversion (or
    its matching chunk view). No cache spans weights/steps/seeds.
    """
    # Autocast caches eligible leaf tensors. Replacing that shared cast edge
    # changes the dtype/order of gradient accumulation. Frozen activations are
    # also leaves: retain their native behavior rather than rejecting them.
    if (
        source.is_leaf
        or source.dtype != torch.float32
        or not torch.is_autocast_enabled("cuda")
        or torch.get_autocast_dtype("cuda") != torch.bfloat16
    ):
        return lambda weight: F.linear(source, weight)
    if cached is None:
        cached = source.detach().to(dtype=torch.bfloat16)
    load_cuda_library()
    edge = torch.ops.lifernel.projection_cast_edge

    def project(weight):
        return F.linear(edge(source, cached), weight)

    return project
