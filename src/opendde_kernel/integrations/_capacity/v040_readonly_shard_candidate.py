"""Inference-only row view when the caller already retains the full input."""
import hashlib
import inspect

EXPECTED='1569dd5519d1e58a8d8c8314d0aaa8ee362a38756873b2ae13ab11e28b3e5fae'


def row_view(tensor,spec,row_dim):
    if not tensor.is_contiguous() or spec.valid_rows!=spec.local_size:
        return None
    return tensor.narrow(row_dim,spec.row_start,spec.local_size)


def install(sharding,torch,event,threshold_bytes=4*1024**3):
    original=sharding.shard_pair_rows
    if hashlib.sha256(inspect.getsource(original).encode()).hexdigest()!=EXPECTED:
        raise ValueError('Not the frozen row-shard function')

    used=False
    def shard(tensor,*,row_dim,group=None,pad_value=0.0):
        nonlocal used
        dim=row_dim if row_dim>=0 else tensor.ndim+row_dim
        if (not used and not torch.is_grad_enabled() and not tensor.requires_grad and tensor.is_cuda
                and tensor.ndim>=3 and dim==tensor.ndim-3
                and all(size==1 for size in tensor.shape[:dim]) and pad_value==0):
            spec=sharding.make_pair_row_shard_spec(tensor.shape[dim],group=group)
            local_bytes=tensor.numel()//tensor.shape[dim]*spec.local_size*tensor.element_size()
            if local_bytes>=threshold_bytes and spec.local_size<tensor.shape[dim]:
                view=row_view(tensor,spec,dim)
                if view is not None:
                    used=True
                    event(tensor,view)
                    return view,spec
        return original(tensor,row_dim=row_dim,group=group,pad_value=pad_value)

    sharding.shard_pair_rows=shard
    def restore():
        assert sharding.shard_pair_rows is shard
        sharding.shard_pair_rows=original
    def reset():
        nonlocal used
        used=False
    restore.reset=reset
    return restore
