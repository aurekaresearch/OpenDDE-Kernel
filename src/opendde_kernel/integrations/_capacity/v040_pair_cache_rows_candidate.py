"""Explicit inference diagnostic: row-local FP32 cache, no full input cast."""
import hashlib
import inspect
import textwrap
import os
from contextlib import contextmanager
from contextvars import ContextVar

_CONSUMED_PAIR = ContextVar('lifernel_consumed_structural_pair', default=None)
STATS = dict(reused_calls=0, reused_bytes=0, allocating_calls=0)


def reuse_enabled():
    value = os.environ.get('LIFERNEL_CP_CONSUME_STRUCTURAL_PAIR_CACHE', '0')
    if value not in ('0', '1'):
        raise ValueError('structural pair cache reuse must be 0 or 1')
    return value == '1'


@contextmanager
def consume_structural_pair(model, mode, z, public_pair, torch):
    """Permit a pinned inference caller to consume only its dead private pair.

    The residue pair used by confidence/distogram must remain independent.
    This permission exists only around prepare_diffusion_cache, never around
    an arbitrary call to the conditioning module or a whole prediction.
    """
    enabled = (reuse_enabled() and mode == 'inference' and not model.training
               and not torch.is_grad_enabled()
               and model.enable_structural_token_expansion
               and model.pair_output_space == 'residue'
               and z is not None and public_pair is not None
               and z.is_cuda and not z.requires_grad
               and not torch._C._overlaps(z, public_pair))
    token = _CONSUMED_PAIR.set((model, z) if enabled else None)
    try:
        yield
    finally:
        _CONSUMED_PAIR.reset(token)


def reuse_storage(z, relp, value, torch, *, allow_compaction=False, allow_padding=False):
    """Consume private rows only after reading them; optionally compact output.

    Smaller output row strides cannot overwrite any future input row. The
    relaxed geometry is admitted only by the explicit private-pair owner.
    """
    shape = (z.shape[0], *value.shape[1:])
    output_bytes = z.shape[0] * value.numel() // value.shape[0] * value.element_size()
    if (z.ndim != 3 or value.ndim != 3 or not z.is_contiguous()
            or z.storage_offset() != 0 or z.requires_grad or value.requires_grad
            or z.device != value.device or not z.is_cuda
            or value.dtype not in ((torch.float32, torch.bfloat16)
                                   if allow_compaction else (torch.float32,))
            or z.dtype not in (torch.bfloat16, torch.float32)
            or (output_bytes > z.numel() * z.element_size() if allow_compaction
                else output_bytes != z.numel() * z.element_size())
            or (z.untyped_storage().nbytes() < z.numel() * z.element_size()
                if allow_compaction or allow_padding else z.untyped_storage().nbytes() != output_bytes)
            or torch._C._overlaps(z, relp) or torch._C._overlaps(z, value)):
        return None
    # view(dtype) reinterprets storage, not arithmetic. Each input stripe has
    # already been completely consumed before the corresponding output write.
    return z.view(value.dtype).reshape(-1)[:output_bytes // value.element_size()].view(shape)

EXPECTED_MODEL = 'e4bd97acc75721ae40688baefe4d41cdf3ec0082cb2091b8db6ac4c9dc623d0e'
EXPECTED_CACHE = '01d4fe14365b8bcd5bcfdd8471c3ebfda6b49d2488525f249bc913feec9b0cbc'
EXPECTED_TRANSITIONS = 'c041bffa416d89b6a5582d924b41e3b51d8241e952103b4faa9383bd5588a368'


def source_hash(function):
    return hashlib.sha256(textwrap.dedent(inspect.getsource(function)).encode()).hexdigest()


def prepare_rows(module, relp, z, torch, rows=32, *, consume=False, fp32=True):
    """Same per-pair operations; only the materialization boundary changes."""
    if rows < 1 or z.ndim != 3 or relp.shape[:-1] != z.shape[:-1]:
        raise ValueError('Expected matching unbatched pair features and positive rows')
    output = None
    for start in range(0, z.shape[0], rows):
        end = min(start + rows, z.shape[0])
        if fp32:
            with torch.autocast('cuda', enabled=False):
                value = module.prepare_cache(relp[start:end].float(), z[start:end].float())
        else:
            # Inherit the consumer's active AMP; do not introduce new casts.
            value = module.prepare_cache(relp[start:end], z[start:end])
        if output is None:
            output = reuse_storage(z, relp, value, torch,
                                   allow_compaction=not fp32,
                                   allow_padding=True) if consume else None
            if output is None:
                output = value.new_empty((z.shape[0], *value.shape[1:]))
                STATS['allocating_calls'] += 1
            else:
                STATS['reused_calls'] += 1
                STATS['reused_bytes'] += output.numel() * output.element_size()
        output[start:end].copy_(value)
        del value
    if output is None:
        raise ValueError('Empty pair input')
    return output


def install(model_class, conditioning_class, torch, event, threshold_bytes=8 * 1024**3):
    threshold_bytes = int(os.environ.get('LIFERNEL_CP_PAIR_CACHE_MIN_BYTES', threshold_bytes))
    if threshold_bytes < 0:
        raise ValueError('pair cache threshold must be nonnegative')
    original = model_class.prepare_diffusion_cache
    expected = ((original, EXPECTED_MODEL),
                (conditioning_class.prepare_cache, EXPECTED_CACHE),
                (conditioning_class._apply_pair_z_transitions, EXPECTED_TRANSITIONS))
    if any(source_hash(fn) != sha for fn, sha in expected):
        raise ValueError('Not the frozen consumer cache implementation')
    source = textwrap.dedent(inspect.getsource(original))
    old = '''cache["pair_z"] = autocasting_disable_decorator(
            self.configs.skip_amp.sample_diffusion
        )(self.diffusion_module.diffusion_conditioning.prepare_cache)(
            input_feature_dict["relp"], z
        )'''
    assert source.count(old) == 1
    source = source.replace(old, 'cache["pair_z"] = _v040_pair_cache(self, input_feature_dict["relp"], z)')
    if source.count('    return cache\n')!=1:
        raise ValueError('Frozen complete diffusion cache boundary changed')
    source=source.replace('    return cache\n',
        '    _v040_prepare_token_bias(self, cache, input_feature_dict)\n    return cache\n')

    def pair_cache(self, relp, z):
        module = self.diffusion_module.diffusion_conditioning
        fp32 = bool(self.configs.skip_amp.sample_diffusion)
        compatible_policy = fp32 or (torch.is_autocast_enabled('cuda')
                                     and torch.get_autocast_dtype('cuda') == torch.bfloat16)
        from opendde_kernel.integrations import cp_owned_pair_cache as owned
        if owned.selected():
            from opendde_kernel.integrations.opendde_stage2_pairformer import _active_cp_coordinates
            incoming=owned.ownership(z)
            if (self.training or torch.is_grad_enabled() or z.requires_grad
                    or not z.is_cuda or z.ndim != 3 or (incoming is None and z.shape[0] != z.shape[1])
                    or not compatible_policy or type(module) is not conditioning_class):
                raise ValueError('owned pair cache requires the reviewed inference consumer')
            group,rank,size=_active_cp_coordinates(self._lifernel_nocp_topology)
            if size<=1:
                raise ValueError('owned pair cache requires CP')
            n=z.shape[0] if incoming is None else incoming.n
            tile=(n+size-1)//size;start=rank*tile
            length=max(0,min(tile,n-start))
            if not length:
                raise ValueError('owned conditioning with empty rows is not yet qualified')
            if incoming is not None and (incoming.start,incoming.length,incoming.rank,incoming.size)!=(start,length,rank,size):
                raise ValueError('refiner and conditioned pair ownership differ')
            local_z=z[start:start+length] if incoming is None else z
            relative_spec=owned.ownership(relp)
            if relative_spec is not None and relative_spec!=incoming:
                raise ValueError('relative positions and structural pair ownership differ')
            local_relp=relp[start:start+length] if relative_spec is None else relp
            output=prepare_rows(module,local_relp,local_z,
                                torch,consume=False,fp32=fp32)
            owned.mark(output,owned.PairRows(n,start,length,rank,size,group))
            event(z,output)
            return output
        enabled = (not self.training and not module.training
                   and not torch.is_grad_enabled() and not z.requires_grad
                   and z.is_cuda and z.ndim == 3 and relp.shape[:-1] == z.shape[:-1]
                   and compatible_policy
                   and z.numel() * 4 >= threshold_bytes
                   and type(module) is conditioning_class)
        if not enabled:
            decorator = original.__globals__['autocasting_disable_decorator']
            return decorator(self.configs.skip_amp.sample_diffusion)(module.prepare_cache)(relp, z)
        permission = _CONSUMED_PAIR.get()
        consume = permission is not None and permission[0] is self and permission[1] is z
        output = prepare_rows(module, relp, z, torch, consume=consume, fp32=fp32)
        event(z, output)
        return output

    from . import v040_cp_diffusion_bias_rows as cp_bias
    namespace = dict(original.__globals__, _v040_pair_cache=pair_cache,
        _v040_prepare_token_bias=lambda model,cache,features:cp_bias.prepare(model,cache,features,torch))
    exec(compile(source, '<v040-pair-cache-rows>', 'exec'), namespace)
    candidate = namespace['prepare_diffusion_cache']
    model_class.prepare_diffusion_cache = candidate

    def restore():
        assert model_class.prepare_diffusion_cache is candidate
        model_class.prepare_diffusion_cache = original
    return restore
