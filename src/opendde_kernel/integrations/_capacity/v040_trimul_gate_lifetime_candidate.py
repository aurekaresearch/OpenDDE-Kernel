"""Isolated inference-only gate-input lifetime candidate, not a default patch.

The frozen D function copies a local gate input while retaining the complete
normalized input and the contraction product. Recompute only local LN rows
after releasing all full-input aliases; retain dtype/affine/epsilon semantics.
The caller must bind this intervention to a new diagnostic receipt.
"""
import hashlib
import inspect

WAVE_STATS = {"calls": 0, "shapes": {}}
MASTER_RELEASE_STATS = {"calls": 0, "bytes": 0, "shapes": {}}


def wave_report():
    from . import v040_host_product_rows, v040_stack_output_reuse, v040_host_product_output, v040_update_residual_reuse
    from opendde_kernel.integrations import cp_msa_pair_stack
    return {"calls": WAVE_STATS["calls"], "shapes": dict(WAVE_STATS["shapes"]),
            "host_product_rows": v040_host_product_rows.report(),
            "stack_output_reuse": dict(v040_stack_output_reuse.STATS),
            "msa_pair_stack_rows": dict(cp_msa_pair_stack.STATS,shapes=dict(cp_msa_pair_stack.STATS['shapes'])),
            "host_product_output":dict(v040_host_product_output.STATS),
            "fresh_update_residual":dict(v040_update_residual_reuse.STATS),
            "normalized_master_release": dict(MASTER_RELEASE_STATS,
                shapes=dict(MASTER_RELEASE_STATS["shapes"]))}

EXPECTED_FUNCTION_SHA256 = 'e1bd89ff9ddd90c7f9c04fd2340b130be734db75a1314442383039e56a9c3b12'

CAST_OLD = '''    gate_a_x, value_a_x, gate_b_x, value_b_x, output_gate_x = (
        _shared_autocast_linear_inputs(z_norm, 5)
    )
'''

CAST_NEW = CAST_OLD + '''    # All five arithmetic branches already consume this shared AMP cast.
    # Keep only its metadata alias instead of retaining the dead FP32 master.
    # PRODUCT_NEW below preserves the original product dtype explicitly.
    if (
        not module.training and not torch.is_grad_enabled()
        and not verify_contraction and torch.is_autocast_enabled("cuda")
        and z_norm.dtype != gate_a_x.dtype
        and gate_a_x.dtype == torch.get_autocast_dtype("cuda")
        and gate_a_x.shape == z_norm.shape
        and gate_a_x is value_a_x is gate_b_x is value_b_x is output_gate_x
    ):
        z_norm = _v040_projection_cache_replaces_dead_master(z_norm, gate_a_x)
'''

OLD = '''    output_gate_local_x = (
        _local_pair_rows(output_gate_x, z_local, spec)
        if use_owned_projection
        else None
    )
    if use_owned_projection:
        del gate_a_x, value_a_x, gate_b_x, value_b_x, output_gate_x, z_norm
'''

NEW = '''    recompute_local_gate_input = (
        use_owned_projection
        and not verify_contraction
        and not torch.is_grad_enabled()
        and not z_local.requires_grad
        and (os.environ.get("LIFERNEL_CP_STREAM_HOST_PRODUCT_OUTPUT","0")=="1"
             or output_gate_x.numel() * output_gate_x.element_size()
             >= int(os.environ.get("V040_GATE_LIFETIME_THRESHOLD_BYTES", str(8 * 1024**3))))
    )
    output_gate_dtype = output_gate_x.dtype
    output_gate_local_x = (
        _local_pair_rows(output_gate_x, z_local, spec)
        if use_owned_projection and not recompute_local_gate_input
        else None
    )
    if use_owned_projection:
        del gate_a_x, value_a_x, gate_b_x, value_b_x, output_gate_x, z_norm
    if recompute_local_gate_input and os.environ.get("LIFERNEL_CP_STREAM_HOST_PRODUCT_OUTPUT","0")!="1":
        output_gate_local_x = _v040_local_gate_input_after_release(
            module, z_local, output_gate_dtype
        )
'''

# Keep the original BF16 wave opt-in intact. A separate opt-in permits exact
# FP32 projection waves for large structural-token inference. No contraction
# K dimension is split, and the FP32 product must never inherit BF16 z_norm.
WAVE_OLD = '''    channel_wave = int(os.environ.get("FOLDCP_OWNED_CHANNEL_WAVE", "0"))
    use_channel_wave = (
        use_owned_projection
        and channel_wave > 0
        and channel_wave < local_channels
        and os.environ.get("FOLDCP_FAST_BF16_CHANNEL_PROJECTION", "0") == "1"
    )
'''

WAVE_NEW = '''    exact_wave = int(os.environ.get("LIFERNEL_CP_EXACT_PROJECTION_WAVE", "0"))
    if exact_wave < 0 or exact_wave > 1024:
        raise ValueError("LIFERNEL_CP_EXACT_PROJECTION_WAVE must be in [0, 1024]")
    channel_wave = exact_wave or int(os.environ.get("FOLDCP_OWNED_CHANNEL_WAVE", "0"))
    fast_projection = os.environ.get("FOLDCP_FAST_BF16_CHANNEL_PROJECTION", "0") == "1"
    use_channel_wave = (
        use_owned_projection
        and 0 < channel_wave < local_channels
        and (fast_projection or (
            exact_wave > 0 and not module.training and not torch.is_grad_enabled()
            and not z_local.requires_grad and not verify_contraction
        ))
    )
    if use_channel_wave and exact_wave:
        _v040_projection_wave_used(z_local, local_channels, channel_wave, fast_projection)
'''

PRODUCT_OLD = '''        local_product = z_norm.new_empty(
            (
                *z_norm.shape[:-3],
                local_channels,
                spec.original_size,
                spec.original_size,
            )
        )
'''

PRODUCT_NEW = '''        local_product_device = z_norm.device
        host_staged_product = (
            os.environ.get("LIFERNEL_CP_CONTRACTION_PRODUCT_HOST_STAGING", "0") == "1"
            and not module.training and not torch.is_grad_enabled()
            and not verify_contraction
        )
        local_product = torch.empty(
            (
                *z_norm.shape[:-3],
                local_channels,
                spec.original_size,
                spec.original_size,
            ),
            device="cpu" if host_staged_product else z_norm.device,
            dtype=(torch.get_autocast_dtype("cuda") if torch.is_autocast_enabled("cuda")
                   else z_norm.dtype if fast_projection else torch.float32),
        )
'''

STAGING_OLD = '''    if not use_channel_wave:
        local_product = torch.matmul(a_local, b_local)
    check_finite("local_product", local_product)
'''

STAGING_NEW = '''    if not use_channel_wave:
        local_product = torch.matmul(a_local, b_local)
    elif host_staged_product and not _v040_stream_host_product_admitted(
        local_product_device, local_product, owned=use_owned_projection and not verify_contraction
    ):
        local_product = local_product.to(device=local_product_device)
    check_finite("local_product", local_product)
'''

GATHER_OLD = '''    full_input = _gather_pair_rows_no_autograd(
        z_local,
        spec,
        group,
    )
    check_finite("full_input_after_gather", full_input)
'''

GATHER_NEW = '''    streamed_projection_mode = _v040_streamed_projection_admitted(module, z_local, mask_local, spec, group)
    local_normalized_gather = (
        os.environ.get("LIFERNEL_CP_LOCAL_NORMALIZED_GATHER", "0") == "1"
        and not module.training and not torch.is_grad_enabled()
        and not z_local.requires_grad and torch.is_autocast_enabled("cuda")
        and not streamed_projection_mode
        and os.environ.get("FOLDCP_REUSE_AUTOCAST_LINEAR_INPUT", "1") == "1"
        and os.environ.get("FOLDCP_VERIFY_CHANNEL_SHARDED_TRI_MUL", "0") != "1"
    )
    if streamed_projection_mode:
        full_input = z_local
    elif local_normalized_gather:
        # Normalize independent local rows using the unchanged module, then
        # apply the same pointwise AMP cast already consumed by all branches.
        # No full FP32 gathered input is needed in this inference-only route.
        full_input = _v040_gather_local_normalized(module, z_local, spec, group)
    else:
        full_input = _gather_pair_rows_no_autograd(z_local, spec, group)
    check_finite("full_input_after_gather", full_input)
'''

NORM_OLD = '''    z_norm = _large_tensor_safe_layer_norm(
        module.layer_norm_in,
        full_input,
        reuse_input=not verify_contraction,
    )
'''

NORM_NEW = '''    z_norm = full_input if local_normalized_gather else _v040_streamed_normalize_input(module, full_input) if streamed_projection_mode else _large_tensor_safe_layer_norm(
        module.layer_norm_in,
        full_input,
        reuse_input=not verify_contraction and not streamed_projection_mode,
    )
'''

MASK_OLD = '''        full_mask = _gather_pair_mask_rows_no_autograd(
            mask_local,
            spec,
            group,
        )'''
MASK_NEW = '''        full_mask = mask_local if streamed_projection_mode else _gather_pair_mask_rows_no_autograd(
            mask_local, spec, group,
        )'''


def local_gate_input(pairformer, module, z_local, dtype):
    """Do not reuse z_local: the residual/next TriMul still owns its values."""
    return pairformer._large_tensor_safe_layer_norm(
        module.layer_norm_in, z_local, reuse_input=False
    ).to(dtype=dtype)


def rewrite(source):
    if source.count(OLD) != 1:
        raise ValueError('Frozen gate lifetime source changed or already patched')
    if source.count(WAVE_OLD) != 1 or source.count(PRODUCT_OLD) != 1:
        raise ValueError('Frozen projection wave source changed or already patched')
    if source.count(CAST_OLD) != 1:
        raise ValueError('Frozen shared autocast input source changed or already patched')
    if source.count(STAGING_OLD) != 1:
        raise ValueError('Frozen product consumption source changed or already patched')
    if source.count(GATHER_OLD) != 1 or source.count(NORM_OLD) != 1:
        raise ValueError('Frozen normalization gather source changed or already patched')
    if source.count(MASK_OLD) != 1:
        raise ValueError('Frozen projection mask gather source changed')
    projection_marker = '''        projection_start = channel_start + local_channel_offset'''
    if source.count(projection_marker) != 1:
        raise ValueError('Frozen channel projection boundary changed')
    streamed = '''        if streamed_projection_mode:
            return _v040_streamed_owned_projection(module, gate_a_x if a else gate_b_x,
                spec, group, a=a, local_offset=local_channel_offset, count=channel_count)
''' + projection_marker
    changed = (source.replace(OLD, NEW).replace(WAVE_OLD, WAVE_NEW)
            .replace(PRODUCT_OLD, PRODUCT_NEW).replace(CAST_OLD, CAST_NEW)
            .replace(STAGING_OLD, STAGING_NEW).replace(GATHER_OLD, GATHER_NEW)
            .replace(NORM_OLD, NORM_NEW).replace(MASK_OLD, MASK_NEW)
            .replace(projection_marker, streamed))
    changed = changed.replace('and full_channel_major_bytes > owned_projection_threshold',
        'and (streamed_projection_mode or full_channel_major_bytes > owned_projection_threshold)')
    changed = changed.replace('local_product_device = z_norm.device',
        'local_product_device = z_local.device if streamed_projection_mode else z_norm.device')
    changed = changed.replace('_local_pair_rows(output_gate_x, z_local, spec)',
        '(output_gate_x if streamed_projection_mode else _local_pair_rows(output_gate_x, z_local, spec))')
    changed = changed.replace('local_output\n            and _use_prepacked_contraction_row_redistribution',
        'local_output\n            and local_product.is_cuda\n            and _use_prepacked_contraction_row_redistribution')
    marker='''    output_gate = None
    if overlap_gather:
'''
    if changed.count(marker)!=1:raise ValueError('Frozen output transform boundary changed')
    changed=changed.replace(marker,'''    if _v040_host_output_requested() and pending_product is not None and local_output:
        staged = pending_product.wait()
        if staged.device.type != "cpu":
            raise RuntimeError("host output requested without host-staged row ownership")
        return _v040_finish_host_output(module,staged,z_local,spec)
''' + marker)
    return changed


def install(pairformer, event):
    original = pairformer._channel_sharded_triangle_forward
    source = inspect.getsource(original)
    if hashlib.sha256(source.encode()).hexdigest() != EXPECTED_FUNCTION_SHA256:
        raise ValueError('Not the frozen D TriangleMul function')
    changed = rewrite(source)
    namespace = dict(original.__globals__)
    from . import v040_host_product_rows, v040_host_product_output
    namespace['_v040_host_output_requested']=v040_host_product_output.requested
    namespace['_v040_finish_host_output']=lambda module,product,z_local,spec:v040_host_product_output.finish(pairformer,module,product,z_local,spec)
    namespace['_v040_stream_host_product_admitted']=v040_host_product_rows.admitted
    original_rows=namespace['_launch_redistribute_contraction_channels_to_rows']
    def rows(value, *, channels, spec, group):
        if value.device.type=='cpu':
            return v040_host_product_rows.redistribute(pairformer,value,channels=channels,spec=spec,group=group)
        return original_rows(value,channels=channels,spec=spec,group=group)
    namespace['_launch_redistribute_contraction_channels_to_rows']=rows

    def recompute(module, z_local, dtype):
        value = local_gate_input(pairformer, module, z_local, dtype)
        event(z_local, value)
        return value

    namespace['_v040_local_gate_input_after_release'] = recompute
    def gather_local_normalized(module, value, spec, group):
        import torch
        normalized = pairformer._large_tensor_safe_layer_norm(
            module.layer_norm_in, value, reuse_input=False
        )
        cached = normalized.to(dtype=torch.get_autocast_dtype('cuda'))
        del normalized
        return pairformer._gather_pair_rows_no_autograd(cached, spec, group)
    namespace['_v040_gather_local_normalized'] = gather_local_normalized
    from . import v040_streamed_trimul_projection as streamed
    namespace['_v040_streamed_normalize_input'] = lambda module,value: streamed.normalize_input(pairformer,module,value)
    namespace['_v040_streamed_projection_admitted'] = lambda module, value, mask, spec, group: streamed.admitted(pairformer, module, value, mask, spec, group)
    namespace['_v040_streamed_owned_projection'] = lambda module, value, spec, group, **kw: streamed.projection(pairformer, module, value, spec, group, **kw)
    def record_wave(value, channels, wave, fast):
        WAVE_STATS['calls'] += 1
        key = f'{tuple(value.shape)}:{value.dtype}:C{channels}:wave{wave}:fast{int(fast)}'
        WAVE_STATS['shapes'][key] = WAVE_STATS['shapes'].get(key, 0) + 1
    namespace['_v040_projection_wave_used'] = record_wave
    def release_master(master, cached):
        MASTER_RELEASE_STATS['calls'] += 1
        MASTER_RELEASE_STATS['bytes'] += master.numel() * master.element_size()
        key = f'{tuple(master.shape)}:{master.dtype}->{cached.dtype}'
        MASTER_RELEASE_STATS['shapes'][key] = MASTER_RELEASE_STATS['shapes'].get(key, 0) + 1
        return cached
    namespace['_v040_projection_cache_replaces_dead_master'] = release_master
    exec(compile(changed, '<v040-gate-lifetime-candidate>', 'exec'), namespace)
    candidate = namespace[original.__name__]
    pairformer._channel_sharded_triangle_forward = candidate
    from . import v040_update_residual_reuse
    restore_residual=v040_update_residual_reuse.install(pairformer)

    def restore():
        assert pairformer._channel_sharded_triangle_forward is candidate
        restore_residual()
        pairformer._channel_sharded_triangle_forward = original

    return restore, dict(original_function_sha256=hashlib.sha256(source.encode()).hexdigest(),
                         candidate_function_sha256=hashlib.sha256(changed.encode()).hexdigest())
