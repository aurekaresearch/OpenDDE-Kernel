"""Optional inference-only local-row, complete-key CP attention member.

The existing shell/collectives own projections, ragged exchange, masking and
output layout. Device-family availability is agreed once per CP group. No
GPU model name, dependency revision or public operator ABI is changed.
"""
import os
import weakref

_STATES = weakref.WeakKeyDictionary()
_MAX_ROW_BYTES = 4 * 1024**3
_OUTPUT_REUSE = dict(calls=0, bytes=0)


def output_reuse_report():
    return dict(_OUTPUT_REUSE)


def _private_output(rows, block, *, owned):
    """Only the caller-proven private transpose may be consumed, never z_local."""
    import torch
    if (owned and not torch.is_grad_enabled() and not rows.requires_grad
            and rows.is_contiguous() and rows.storage_offset()==0
            and rows.untyped_storage().nbytes()==rows.numel()*rows.element_size()
            and block.shape[1:]==rows.shape[1:] and block.dtype==rows.dtype
            and block.device==rows.device and not torch._C._overlaps(rows,block)):
        _OUTPUT_REUSE['calls']+=1
        _OUTPUT_REUSE['bytes']+=rows.numel()*rows.element_size()
        return rows
    return block.new_empty((rows.shape[0],rows.shape[1],block.shape[-1]))


def requested():
    value = os.environ.get("LIFERNEL_CP_FULL_KEY_ATTENTION", "0")
    if value not in {"0", "1"}:
        raise ValueError("LIFERNEL_CP_FULL_KEY_ATTENTION must be 0 or 1")
    return value == "1"


def reports():
    """Return counters, never tensors or strong references to process groups."""
    return [dict(row, shapes=dict(row["shapes"]), retained=dict(row["retained"]))
            for row in list(_STATES.values())]


def _state(group, size, rank):
    try:
        if group not in _STATES:
            _STATES[group] = dict(size=size, rank=rank, support_checked=False,
                supported=False, member=None, calls=0, ending_calls=0,
                core_calls=0, shapes={}, retained={})
        return _STATES[group]
    except TypeError:
        # An unfamiliar non-weak-referenceable group must not be kept alive
        # by a global cache, nor dispatch differently after partial work.
        return None


def _retain(state, reason):
    if state is not None:
        values = state["retained"]
        values[reason] = values.get(reason, 0) + 1
    return None


def _agree_member(state, x, group, torch, dist):
    if not state["support_checked"]:
        from opendde_kernel.ops import flashpairformer_attention as flash
        local = flash.flashpairformer_available(x.device)
        flag = torch.tensor(int(local), device=x.device, dtype=torch.int32)
        dist.all_reduce(flag, op=dist.ReduceOp.MIN, group=group)
        state["supported"] = bool(flag.item())
        state["support_checked"] = True
        if state["supported"]:
            state["member"] = flash.flashpairformer_member_name(x.device)
    return state["supported"]


def _core(state, q, k, v, mask, bias, **kwargs):
    if kwargs.get("save_backward_state", False):
        raise ValueError("full-key CP member is forward-only")
    from opendde_kernel.ops import flashpairformer_attention as flash
    mask, bias = mask.bool(), bias.float()
    flash._validate(q, k, v, mask, bias)
    rows = int(os.environ.get('LIFERNEL_CP_FULL_KEY_CORE_ROWS', '0'))
    if rows < 0:
        raise ValueError('LIFERNEL_CP_FULL_KEY_CORE_ROWS must be nonnegative')
    import torch
    def disjoint(left, right):
        if not left.is_contiguous() or not right.is_contiguous():
            return False
        a, b = left.data_ptr(), right.data_ptr()
        return a+left.numel()*left.element_size() <= b or b+right.numel()*right.element_size() <= a
    reuse_query = (rows > 0 and q.shape[1] > rows and not torch.is_grad_enabled()
        and not q.requires_grad and not k.requires_grad and not v.requires_grad
        and disjoint(q,k) and disjoint(q,v))
    if reuse_query:
        # Q is private inference workspace, consumed once per independent
        # outer-row block. K/V are disjoint and unchanged. Avoid a second full
        # output plane while all three projections remain live.
        for start in range(0, q.shape[1], rows):
            stop = min(start+rows, q.shape[1])
            block = flash._forward(q[:,start:stop], k[:,start:stop], v[:,start:stop],
                mask[:,start:stop], bias, return_lse=False)
            q[:,start:stop].copy_(block)
            del block
            state['core_row_chunks'] = state.get('core_row_chunks',0)+1
        result = q
    else:
        result = flash._forward(q, k, v, mask, bias, return_lse=False)
    if result.shape != q.shape or result.dtype != q.dtype:
        raise RuntimeError("full-key CP member returned a different tensor contract")
    state["core_calls"] += 1
    key = f"I{q.shape[1]}:H{q.shape[3]}:S{q.shape[2]}:D{q.shape[4]}"
    state["shapes"][key] = state["shapes"].get(key, 0) + 1
    return result


def _padded_head_bias(gathered,padded,torch):
    """One FP32 allocation for the exact cast/transpose/two-axis zero padding."""
    if gathered.ndim!=3 or min(gathered.shape[:2])<1 or padded<max(gathered.shape[:2]):
        raise ValueError('invalid gathered triangle-bias padding geometry')
    output=torch.zeros((1,gathered.shape[2],padded,padded),
        device=gathered.device,dtype=torch.float32)
    output[:,:,:gathered.shape[0],:gathered.shape[1]].copy_(
        gathered.permute(2,0,1).unsqueeze(0))
    return output


def _bounded_row_update(rows,mask,params,execution,*,eps,ring,core,chunk,reuse_owned_rows=False,host_output=False):
    """Keep the same full-key core while bounding all Q/K/V projections."""
    import torch
    from opendde_kernel.reference.triangle_multiplication import _layer_norm,_linear
    weights=dict(zip(ring._TRIANGLE_WEIGHT_NAMES,params))
    device=weights['norm_weight'].device
    heads=int(weights['triangle_bias_weight'].shape[0]);projected=int(weights['q_weight'].shape[0])
    hidden=projected//heads;n=rows.shape[1];padded=((n+7)//8)*8
    local_bias=None
    for first in range(0,rows.shape[0],chunk):
        stop=min(first+chunk,rows.shape[0])
        normalized=_layer_norm(rows[first:stop].to(device=device),weights['norm_weight'],weights['norm_bias'],eps)
        part=_linear(normalized,weights['triangle_bias_weight'])
        if local_bias is None:local_bias=part.new_empty((rows.shape[0],n,heads))
        local_bias[first:stop].copy_(part);del normalized,part
    gathered=ring._all_gather_ragged_dim(local_bias,0,execution.shard_spec,execution.process_group)
    bias=_padded_head_bias(gathered,padded,torch)
    del local_bias,gathered
    output=None
    for first in range(0,rows.shape[0],chunk):
        stop=min(first+chunk,rows.shape[0]);count=stop-first
        normalized=_layer_norm(rows[first:stop].to(device=device),weights['norm_weight'],weights['norm_bias'],eps)
        def project(weight):
            value=_linear(normalized,weight).view(count,n,heads,hidden).unsqueeze(0)
            return ring._pad_dim(value,padded,-3)
        q,k,v=(project(weights[name]) for name in ('q_weight','k_weight','v_weight'))
        padded_mask=ring._pad_dim(mask[first:stop].unsqueeze(0),padded,-1)
        result=core(q,k,v,padded_mask,bias,save_backward_state=False)
        del q,k,v,padded_mask
        value=result.squeeze(0)[:,:n].reshape(count,n,projected)
        gate=_linear(normalized,weights['gate_weight']).sigmoid()
        value=value*gate
        block=_linear(value,weights['output_weight'])
        # Bias for every row has already been gathered. Projections, core and
        # gate read only this outer-row tile, and have all completed before
        # writing its output. Later tiles never read an earlier outer row.
        if output is None:
            output=(torch.empty((rows.shape[0],n,block.shape[-1]),dtype=block.dtype,device='cpu')
                if host_output else _private_output(rows,block,owned=reuse_owned_rows))
        output[first:stop].copy_(block)
        del normalized,result,value,gate,block
    return output


def _materialize_update(update,device,output_rows=None):
    """Copy a host update directly into its final, possibly padded storage."""
    if output_rows is None or output_rows==update.shape[0]:
        return update.to(device=device)
    if not isinstance(output_rows,int) or output_rows<update.shape[0]:
        raise ValueError('output row padding must not truncate an update')
    result=update.new_empty((output_rows,*update.shape[1:]),device=device)
    result[:update.shape[0]].copy_(update)
    result[update.shape[0]:].zero_()
    return result


def _residual_result(rows,update,z_local,torch):
    """Consume private complete update storage, including zero padded tails."""
    count=rows.shape[0]
    if (rows.shape[1:]!=z_local.shape[1:] or update.shape[1:]!=z_local.shape[1:]
            or count>z_local.shape[0] or update.shape[0] not in (count,z_local.shape[0])):
        raise ValueError('attention update does not match the local row contract')
    if (update.shape==z_local.shape and update.dtype==z_local.dtype
            and update.is_contiguous() and update.untyped_storage().nbytes()==update.numel()*update.element_size()
            and not torch._C._overlaps(rows,update)):
        result=update
        torch.add(rows,update[:count],out=result[:count])
        result[count:].zero_()
    else:
        result=torch.zeros_like(z_local)
        if result.dtype==rows.dtype==update.dtype:
            torch.add(rows,update[:count],out=result[:count])
        else:result[:count]=rows+update[:count]
    return result


def _row_update(rows, mask, params, execution, *, ending, eps, ring, core, output_rows=None):
    target_device=rows.device
    exchange_budget=int(os.environ.get('FOLDCP_ROW_REDISTRIBUTION_CHUNK_BYTES','0'))
    if exchange_budget<0:raise ValueError('pair transpose budget must be nonnegative')
    if exchange_budget:
        from opendde_kernel.distributed.bounded_pair_transpose import exchange
    if ending:
        if exchange_budget:
            rows=exchange(rows,execution,budget=exchange_budget)
            mask=exchange(mask,execution,budget=exchange_budget)
        else:
            rows = ring._pair_rows_to_columns_raw(rows, execution).transpose(0, 1).contiguous()
            mask = ring._pair_rows_to_columns_raw(mask, execution).transpose(0, 1).contiguous()
    chunk=int(os.environ.get('LIFERNEL_CP_RING_PROJECTION_ROWS','0'))
    if chunk<0:raise ValueError('projection row chunk must be nonnegative')
    if chunk>0 and rows.shape[0]>chunk:
        reuse=os.environ.get('LIFERNEL_CP_REUSE_ENDING_ROW_OUTPUT','0')
        if reuse not in ('0','1'):raise ValueError('ending row output reuse must be 0 or 1')
        host=os.environ.get('LIFERNEL_CP_HOST_STARTING_ATTENTION_OUTPUT','0')
        if host not in ('0','1'):raise ValueError('host attention output must be 0 or 1')
        minimum=int(os.environ.get('LIFERNEL_CP_HOST_ATTENTION_OUTPUT_MIN_BYTES',str(1024**3)))
        if minimum<0:raise ValueError('host attention output threshold must be nonnegative')
        stage=os.environ.get('LIFERNEL_CP_HOST_ENDING_ATTENTION_ROWS','0')
        if stage not in ('0','1'):raise ValueError('host ending rows must be 0 or 1')
        staged=(stage=='1' and ending and exchange_budget>0
            and rows.numel()*rows.element_size()>=minimum)
        if staged:
            # Only exchange()'s freshly allocated transpose is consumed.
            # Keep the caller residual on GPU, but remove this private full
            # plane while the global attention bias is gathered/materialized.
            rows=rows.to(device='cpu')
            _OUTPUT_REUSE['host_rows']=_OUTPUT_REUSE.get('host_rows',0)+1
        update=_bounded_row_update(rows,mask,params,execution,eps=eps,ring=ring,core=core,chunk=chunk,
            reuse_owned_rows=(reuse=='1' and ending and exchange_budget>0),
            host_output=(staged or (host=='1' and not ending and rows.numel()*rows.element_size()>=minimum)))
        # _bounded_row_update has returned: global bias and all Q/K/V/gate
        # temporaries are now dead, before this single final GPU allocation.
        if update.device!=target_device and not (staged and ending):
            update=_materialize_update(update,target_device,output_rows=output_rows)
    else:
        update = ring._training_local_rows_bioir_update(
            rows, mask, params, execution, eps=eps, inference_core=core)
    if ending:
        update = (exchange(update,execution,budget=exchange_budget,device=target_device,output_rows=output_rows) if exchange_budget
            else ring._pair_columns_to_rows_raw(update.transpose(0, 1), execution))
    return update


def try_update(module, z_local, mask_local, spec, *, group, ending, policy,
               training, dispatch_observer=None):
    """Return an update-plus-residual, or None before any data redistribution.

    None retains the existing selected CP implementation, not an implicit
    substitution with Torch. The original FP32 and batched contracts remain
    with their original provider. Unexpected failures after selection propagate.
    """
    if not requested():
        return None
    import torch
    import torch.distributed as dist
    if group is None or dist.get_world_size(group) <= 1:
        return None
    size, rank = dist.get_world_size(group), dist.get_rank(group)
    state = _state(group, size, rank)
    if state is None:
        return None
    if training or module.training or torch.is_grad_enabled():
        return _retain(state, "training_or_grad")
    if z_local.ndim != 3:
        return _retain(state, f"input_ndim:{z_local.ndim}")
    if z_local.dtype != torch.bfloat16:
        return _retain(state, f"input_dtype:{z_local.dtype}")
    if (getattr(policy.backend, "value", None) != "bioir"
            or getattr(policy.numerical_mode, "value", None) != "fast"):
        return _retain(state, "policy")
    if not z_local.is_cuda:
        return _retain(state, "device")
    n = int(spec.original_size)
    if n < size:
        return _retain(state, "empty_owner_geometry")
    tile = (n + size - 1) // size
    if (os.environ.get('LIFERNEL_CP_OWNED_RESIDUE_BOUNDARY','0')=='1'
            and tile*n*z_local.shape[-1]*z_local.element_size()>=2*1024**3):
        # This member all-gathers an N*N*heads bias even when projections are
        # streamed. The owned large-pair policy must retain the Ring member,
        # not trade full-width feature copies for a global head-bias copy.
        return _retain(state,'owned_pair_forbids_global_bias')
    if (tile * n * z_local.shape[-1] * z_local.element_size() > _MAX_ROW_BYTES
            and int(os.environ.get('LIFERNEL_CP_RING_PROJECTION_ROWS','0'))<=0):
        return _retain(state, "capacity_guard")
    from opendde_kernel.integrations import opendde_bioir_pairformer as bridge
    weights = bridge._weights(module)
    if int(weights.q_weight.shape[0]) != int(weights.triangle_bias_weight.shape[0]) * 32:
        return _retain(state, "head_dim")
    if torch.cuda.is_current_stream_capturing():
        return _retain(state, "capture")
    if not _agree_member(state, z_local, group, torch, dist):
        return _retain(state, "member_unavailable")
    from opendde_kernel.distributed import bioir_ring as ring
    execution = bridge._execution_from_opendde_training(group, spec)
    count = execution.shard_spec.local_size
    rows = z_local[:count]
    mask = rows.new_ones(rows.shape[:-1]) if mask_local is None else mask_local[:count]
    params = tuple(getattr(weights, key) for key in ring._TRIANGLE_WEIGHT_NAMES)
    def core(*args, **kwargs):
        return _core(state, *args, **kwargs)
    update = _row_update(rows, mask, params, execution, ending=ending,
                         eps=module.layer_norm.eps, ring=ring, core=core,
                         output_rows=z_local.shape[0])
    result=_residual_result(rows,update,z_local,torch)
    state["calls"] += 1
    state["ending_calls"] += int(ending)
    if dispatch_observer is not None:
        dispatch_observer("opendde_kernel")
    return result
