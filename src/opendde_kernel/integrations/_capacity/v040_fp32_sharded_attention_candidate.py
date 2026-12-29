"""Explicit no-grad FP32 CP attention candidate; original MHA core retained."""
import inspect
import textwrap

def install(pairformer, torch, distributed, event, threshold_bytes=8 * 1024**3):
    for name in ("distributed_triangle_attention_residual",
                 "distributed_triangle_attention_end_residual", "pair_rows_to_columns"):
        if not callable(getattr(pairformer, name, None)):
            raise ValueError(f"Missing distributed attention operation: {name}")
    local = pairformer._triangle_attention_start_local_forward
    source = textwrap.dedent(inspect.getsource(local))
    old = 'if triangle_attention != "torch":'
    if source.count(old) != 1:
        raise ValueError("Unsupported triangle attention selector")
    source = source.replace(old, 'if triangle_attention not in {"torch", "cuequivariance"}:')
    marker = 'skip_trivial_mask = (\n        os.environ.get('
    if source.count(marker) != 1:
        raise ValueError("Unsupported triangle attention mask policy")
    # OpenDDE's cuEq MHA reads biases[0] and biases[1] unconditionally.
    # Only the Torch core accepts the single-bias trivial-mask shortcut.
    source = source.replace(marker, 'skip_trivial_mask = (\n        triangle_attention == "torch"\n        and os.environ.get(')
    namespace = dict(local.__globals__)
    exec(compile(source, '<v040-fp32-local-attention>', 'exec'), namespace)
    local_forward = namespace[local.__name__]
    originals = {name: getattr(pairformer, name) for name in (
        'distributed_triangle_attention_residual', 'distributed_triangle_attention_end_residual')}

    def make(direction):
        name = 'distributed_triangle_attention' + ('_end' if direction == 'ending' else '') + '_residual'
        original = originals[name]
        kind = 'triangle_attention_end' if direction == 'ending' else 'triangle_attention_start'

        def forward(module, z_local, mask_local, spec, *, group, triangle_attention,
                    chunk_size, dropout, training, full_mask=None):
            enabled = (not training and not module.training and not torch.is_grad_enabled()
                and not z_local.requires_grad and z_local.is_cuda and z_local.ndim == 3
                and z_local.dtype == torch.float32 and not torch.is_autocast_enabled('cuda')
                and getattr(module, 'starting', False)
                and triangle_attention in {'torch', 'cuequivariance'}
                and group is not None and distributed.get_world_size(group) > 1
                and spec.original_size >= distributed.get_world_size(group)
                and spec.original_size**2 * z_local.shape[-1] * 4 >= threshold_bytes
                and (mask_local is not None or full_mask is None))
            if not enabled:
                return original(module,z_local,mask_local,spec,group=group,
                    triangle_attention=triangle_attention,chunk_size=chunk_size,
                    dropout=dropout,training=training,full_mask=full_mask)
            cached = pairformer._take_cached_pair_update(kind)
            if cached is not None:
                if cached.shape != z_local.shape:
                    raise RuntimeError('Cached attention shape changed')
                return z_local + cached if pairformer._cache_dropped_pair_updates_enabled() else cached
            event(dict(phase='entered',direction=direction,dtype=str(z_local.dtype),
                kernel=triangle_attention,shape=list(z_local.shape),n=spec.original_size))
            if direction == 'starting':
                update = local_forward(module,z_local,mask_local,spec,group,
                    triangle_attention=triangle_attention,chunk_size=chunk_size)
            else:
                columns = pairformer.pair_rows_to_columns(z_local,spec,group=group)
                end_rows = columns.transpose(-3,-2).contiguous(); del columns
                end_mask = None
                if mask_local is not None:
                    columns = pairformer.pair_rows_to_columns(mask_local.unsqueeze(-1),spec,group=group)
                    end_mask = columns.squeeze(-1).transpose(-2,-1).contiguous(); del columns
                end_update = local_forward(module,end_rows,end_mask,spec,group,
                    triangle_attention=triangle_attention,chunk_size=chunk_size)
                del end_rows, end_mask
                columns = pairformer.pair_rows_to_columns(end_update,spec,group=group)
                del end_update
                update = columns.transpose(-3,-2).contiguous(); del columns
            if spec.valid_rows < spec.local_size:
                update[spec.valid_rows:].zero_()
            output = z_local + update
            event(dict(phase='returned',direction=direction,kernel=triangle_attention,
                shape=list(output.shape),allocated=torch.cuda.memory_allocated()))
            if pairformer._cache_dropped_pair_updates_enabled():
                return pairformer._record_pair_update_payload(kind,update,output)
            return pairformer._record_pair_update(kind,output)
        return forward

    wrappers = {name: make('ending' if '_end_' in name else 'starting') for name in originals}
    for name, function in wrappers.items(): setattr(pairformer,name,function)

    def restore():
        for name, original in originals.items():
            assert getattr(pairformer,name) is wrappers[name]
            setattr(pairformer,name,original)
    return restore
