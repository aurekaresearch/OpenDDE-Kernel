"""Compact owned-row projection and finish kernels for CP inference."""
import torch
import os
import torch.distributed as dist
import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice

from opendde_kernel._vendor.fpf_trimul import kernels as k


def output_row_chunks(total, block_rows, maximum_tiles=65535):
    """Legal axis1 extents; all non-final chunks end on the same GEMM tile."""
    if total<0 or block_rows<1 or maximum_tiles<1:
        raise ValueError('invalid output launch extent')
    extent=block_rows*maximum_tiles
    for first in range(0,total,extent):
        yield first,min(extent,total-first)


def norm_rows(z, w, cfg):
    count, c = z.numel()//z.shape[-1], z.shape[-1]
    norm = torch.empty(count, c, dtype=z.dtype, device=z.device)
    ln = cfg["LN"]
    if z.is_contiguous():
        k._k_ln_rows[(triton.cdiv(count, ln["BM"]),)](z,
            w["ln_in_w"], w["ln_in_b"], norm, count, c, 1e-5,
            BM=ln["BM"], CK=triton.next_power_of_2(c), num_warps=ln["num_warps"])
    else:
        # The row kernel has dense addressing. CP transpose views must be
        # read in logical order, without copying a complete large pair shard.
        chunk_rows=max(1,(64*1024**2)//(c*z.element_size()))
        for first in range(0,count,chunk_rows):
            length=min(chunk_rows,count-first)
            source=residual_row_chunk(z,first,length)
            k._k_ln_rows[(triton.cdiv(length,ln["BM"]),)](source,
                w["ln_in_w"],w["ln_in_b"],norm[first:first+length],length,c,1e-5,
                BM=ln["BM"],CK=triton.next_power_of_2(c),num_warps=ln["num_warps"])
    return norm


@triton.jit
def _project_compact(xin_ptr, wpg_ptr, mask_ptr, ab_ptr, N, NP, RP, NKT,
                     C: tl.constexpr, SOURCE_ROUND: tl.constexpr,
                     BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
                     CHANNEL_TILES: tl.constexpr, FLAT_GRID: tl.constexpr):
    if FLAT_GRID:
        channel_tile = tl.program_id(0) % CHANNEL_TILES
        program = tl.program_id(0) // CHANNEL_TILES
    else:
        channel_tile = tl.program_id(0)
        program = tl.program_id(1)
    i = program // NKT
    kt = program - i * NKT
    offsets_k = kt * BM + tl.arange(0, BM)
    valid_k = offsets_k < N
    rows = (i * N + offsets_k).to(tl.int64)
    offsets_n = channel_tile * BN + tl.arange(0, BN)
    accumulator = tl.zeros((BM, BN), dtype=tl.float32)
    for k0 in range(0, C, BK):
        offsets_c = k0 + tl.arange(0, BK)
        x = tl.load(xin_ptr + rows[:, None] * C + offsets_c[None, :], mask=valid_k[:, None], other=0.)
        weights = tl.load(wpg_ptr + offsets_n[None, :] * C + offsets_c[:, None])
        accumulator = k._dot(x, weights, accumulator, 0)
    packed = tl.reshape(accumulator, (BM, BN // 2, 2))
    projection, gate = tl.split(packed)
    if SOURCE_ROUND:
        projection = projection.to(tl.bfloat16).to(tl.float32)
        gate = gate.to(tl.bfloat16).to(tl.float32)
        gate = tl.div_rn(1., 1. + libdevice.exp(-gate)).to(tl.bfloat16).to(tl.float32)
    else:
        gate = 1. / (1. + tl.exp(-gate))
    mask = tl.load(mask_ptr + rows, mask=valid_k, other=0.).to(tl.float32)
    if SOURCE_ROUND:
        masked_gate = mask[:, None] * gate
        if mask_ptr.dtype.element_ty == tl.bfloat16:
            masked_gate = masked_gate.to(tl.bfloat16).to(tl.float32)
        output = masked_gate * projection
    else:
        # Preserve the accepted fast member's multiplication order.
        output = (gate * projection) * mask[:, None]
    output_channels = channel_tile * (BN // 2) + tl.arange(0, BN // 2)
    transposed = tl.trans(output.to(ab_ptr.dtype.element_ty))
    destination = ab_ptr + output_channels[:, None].to(tl.int64) * (RP * NP) + i.to(tl.int64) * NP + offsets_k[None, :]
    if (kt + 1) * BM <= N:
        tl.store(destination, transposed)
    else:
        tl.store(destination, transposed, mask=valid_k[None, :])


@triton.jit
def _normalize_compact(x_ptr, lnw_ptr, lnb_ptr, xo_ptr, N, NP, RP, C, NJT, eps,
                       BM: tl.constexpr, CK: tl.constexpr):
    program = tl.program_id(0)
    i = program // NJT
    jt = program - i * NJT
    offsets_j = jt * BM + tl.arange(0, BM)
    valid_j = offsets_j < N
    channels = tl.arange(0, CK)
    valid_c = channels < C
    valid = valid_c[:, None] & valid_j[None, :]
    value = tl.load(x_ptr + channels[:, None].to(tl.int64) * (RP * NP)
                    + i.to(tl.int64) * NP + offsets_j[None, :], mask=valid, other=0.)
    floating = value.to(tl.float32)
    mean = tl.sum(floating, 0) / C
    difference = tl.where(valid, floating - mean[None, :], 0.)
    inverse_std = tl.rsqrt(tl.sum(difference * difference, 0) / C + eps)
    weight = tl.load(lnw_ptr + channels, mask=valid_c, other=0.).to(tl.float32)
    bias = tl.load(lnb_ptr + channels, mask=valid_c, other=0.).to(tl.float32)
    normalized = ((floating - mean[None, :]) * inverse_std[None, :] * weight[:, None]
                  + bias[:, None]).to(value.dtype).to(xo_ptr.dtype.element_ty)
    flat_rows = i.to(tl.int64) * N + offsets_j
    tl.store(xo_ptr + flat_rows[None, :] * C + channels[:, None], normalized, mask=valid)


def project_compact(rows, mask, weights, cfg, *, source_math=False, norm_in=None):
    count, n, c = rows.shape
    npad, rpad = k.plane_xs(n, 16), k.plane_xs(count, 16)
    if not count or cfg["A"].get("v") != 14 or cfg["C"].get("v") != 9 or cfg.get("fp8"):
        raise RuntimeError("compact screen requires nonempty v14/v9 BF16 fast rows")
    if source_math and not callable(norm_in):
        raise ValueError('source-math projection requires the original normalization')
    norm = norm_in(rows).reshape(count*n, c) if source_math else norm_rows(rows, weights, cfg)
    if norm.dtype != rows.dtype or not norm.is_contiguous():
        raise ValueError('compact normalization must retain contiguous BF16 rows')
    planes = torch.empty(2*c, rpad, npad, dtype=rows.dtype, device=rows.device)
    planes[:, count:].zero_()
    planes[:, :, n:].zero_()
    ca = cfg["A"]
    tiles = triton.cdiv(n, ca["BM"])
    channels=(4*c)//ca['BN']
    flat=count*tiles>65535
    grid=(channels*count*tiles,) if flat else (channels,count*tiles)
    _project_compact[grid](norm, k._wPG(weights), mask,
        planes, n, npad, rpad, tiles, C=c, SOURCE_ROUND=source_math,
        BM=ca["BM"], BN=ca["BN"], BK=ca["BK"],
        CHANNEL_TILES=channels, FLAT_GRID=flat,
        num_warps=ca["num_warps"], num_stages=ca["num_stages"])
    return norm, planes


def residual_row_chunk(rows,first,length):
    """Flatten logical rows without duplicating a whole strided pair shard."""
    count,n,c=rows.shape
    if first<0 or length<0 or first+length>count*n:raise ValueError('invalid residual row slice')
    if rows.is_contiguous():return rows.view(count*n,c)[first:first+length]
    ids=torch.arange(first,first+length,device=rows.device)
    return rows[torch.div(ids,n,rounding_mode='floor'),ids.remainder(n)].contiguous()


def finish_compact(rows, norm, contracted, weights, cfg, *, source_math=False, norm_out=None,
                   source_layout_copy=False, layout_copy_stats=None):
    count, n, c = rows.shape
    npad, rpad = k.plane_xs(n, 16), k.plane_xs(count, 16)
    if source_math:
        if not callable(norm_out):
            raise ValueError('source-math finish requires the original normalization')
        if source_layout_copy:
            from opendde_kernel.ops.cp_layout_copy import source_pair_rows
            pair = source_pair_rows(contracted,count,n,stats=layout_copy_stats)
        else:
            pair = contracted[:, :count, :n].permute(1, 2, 0)
        normalized = norm_out(pair).reshape(count*n, c).contiguous()
        if source_layout_copy:
            # A materialized copy is no longer needed by the source norm.
            # Do not retain it through the output projection/gate peak.
            del pair
        if normalized.dtype != rows.dtype:
            raise ValueError('source-math output normalization changed compute dtype')
    else:
        normalized = torch.empty(count*n, c, dtype=rows.dtype, device=rows.device)
        ln = cfg["LNO"]
        tiles = triton.cdiv(n, ln["BM"])
        _normalize_compact[(count*tiles,)](contracted, weights["ln_out_w"], weights["ln_out_b"],
            normalized, n, npad, rpad, c, tiles, 1e-5,
            BM=ln["BM"], CK=triton.next_power_of_2(c), num_warps=ln["num_warps"])
    # A strided producer is legal. The output kernel writes contiguous rows;
    # empty_like would preserve its permuted strides and either make view()
    # fail or, worse, make the pointer-only kernel write a different layout.
    output = rows.new_empty((count,n,c))
    cc = cfg["C"]
    output_kernel = k._k_out9
    if source_math:
        from opendde_kernel._vendor.fpf_trimul.source_bf16 import native_round_out9
        output_kernel = native_round_out9
    # Keep the existing GEMM tile and arithmetic, but bound CUDA grid axis1.
    # Pointer slices are views; no extra output or complete pair is created.
    output_rows=output.view(count*n,c)
    for first,length in output_row_chunks(count*n,cc['BM']):
        copy_rows=(length if rows.is_contiguous() else max(1,(64*1024**2)//(c*rows.element_size()*cc['BM']))*cc['BM'])
        for begin in range(first,first+length,copy_rows):
            size=min(copy_rows,first+length-begin)
            source=residual_row_chunk(rows,begin,size)
            output_kernel[(c//cc["BN"], triton.cdiv(size, cc["BM"]))](
                normalized[begin:begin+size],norm[begin:begin+size],source,
                weights["p_out"], weights["g_out"], output_rows[begin:begin+size],size,C=c,RESIDUAL=True,
                PREC=0,BM=cc["BM"],BN=cc["BN"],BK=cc["BK"],
                num_warps=cc["num_warps"],num_stages=cc["num_stages"])
            del source
    return output



def contract_owned_planes(operands, outgoing, n, *, canonical=False, actual_n_view=False):
    """Contract complete K; optionally retain source GEMM physical geometry.

    Zero padding and a transposed view are algebraically equivalent, but can
    select another BF16 GEMM accumulation family. The explicit compatibility
    member crops to actual N and materializes the source orientation in bounded
    four-channel waves. An independent actual-N view candidate removes those
    materializations, without changing the actual reduction length. Its batch
    geometry still needs numerical qualification. Projection and transport stay
    accelerated; the original fast and canonical members remain unchanged.
    """
    if canonical and actual_n_view:
        raise ValueError('select one contraction geometry')
    cc, npad = operands.shape[1], operands.shape[-1]
    contracted = torch.empty(cc,npad,npad,device=operands.device,dtype=operands.dtype)
    if canonical:
        for begin in range(0,cc,4):
            a = operands[0,begin:begin+4,:n,:n]
            b = operands[1,begin:begin+4,:n,:n]
            if outgoing:
                b = b.transpose(-1,-2)
            else:
                a = a.transpose(-1,-2)
            value = torch.matmul(a.contiguous(),b.contiguous())
            contracted[begin:begin+4,:n,:n].copy_(value)
        contracted[:,:,n:].zero_()
        contracted[:,n:,:].zero_()
    elif actual_n_view:
        a, b = operands[0,:,:n,:n], operands[1,:,:n,:n]
        if outgoing:
            b = b.transpose(-1,-2)
        else:
            a = a.transpose(-1,-2)
        contracted[:,:n,:n].copy_(torch.matmul(a,b))
        contracted[:,:,n:].zero_()
        contracted[:,n:,:].zero_()
    elif outgoing:
        torch.matmul(operands[0],operands[1].transpose(-1,-2),out=contracted)
    else:
        torch.matmul(operands[0].transpose(-1,-2),operands[1],out=contracted)
    return contracted


def owned_channel_cp(rows, mask, weights, cfg, execution, outgoing=True, *,
                     source_math=False, norm_in=None, norm_out=None,
                     canonical_contraction=False, actual_n_view_contraction=False,
                     source_layout_copy=False, layout_copy_stats=None):
    if (canonical_contraction or actual_n_view_contraction) and not source_math:
        raise ValueError('actual-N contraction requires source numerical roundpoints')
    if canonical_contraction and actual_n_view_contraction:
        raise ValueError('select one actual-N contraction geometry')
    if source_layout_copy and not source_math:
        raise ValueError('source layout copy requires source normalization arithmetic')
    wave=int(os.environ.get('LIFERNEL_CP_TRIMUL_CHANNEL_WAVE','0'))
    if wave<0:raise ValueError('channel wave must be nonnegative')
    if wave:
        from .cp_streamed_trimul import streamed_channel_cp
        return streamed_channel_cp(rows,mask,weights,cfg,execution,outgoing,width=wave,
            source_math=source_math,norm_in=norm_in,norm_out=norm_out,
            canonical_contraction=canonical_contraction,actual_n_view_contraction=actual_n_view_contraction,
            source_layout_copy=source_layout_copy,layout_copy_stats=layout_copy_stats)
    shard, group = execution.shard_spec, execution.process_group
    n, count, c = shard.global_size, shard.local_size, rows.shape[-1]
    p, rank = shard.world_size, shard.rank
    cc = (c+p-1)//p
    rp = k.plane_xs(shard.padded_local_size,16)
    npad = k.plane_xs(n,16)
    norm, planes = project_compact(rows,mask,weights,cfg,source_math=source_math,norm_in=norm_in)
    plane_view = planes.view(2,c,planes.shape[-2],npad)
    send = torch.zeros(p,2,cc,rp,npad,device=rows.device,dtype=rows.dtype)
    for destination in range(p):
        begin=destination*cc; width=max(0,min(cc,c-begin))
        if width:
            send[destination,:,:width,:count].copy_(plane_view[:,begin:begin+width,:count])
    del plane_view,planes
    received=torch.empty_like(send)
    dist.all_to_all_single(received,send,group=group)
    del send
    operands=torch.zeros(2,cc,npad,npad,device=rows.device,dtype=rows.dtype)
    for origin in range(p):
        peer=shard.for_peer(origin)
        if peer.local_size:
            operands[:,:,peer.start:peer.stop].copy_(received[origin,:,:,:peer.local_size])
    del received
    contracted=contract_owned_planes(operands,outgoing,n,canonical=canonical_contraction,
        actual_n_view=actual_n_view_contraction)
    del operands
    send=torch.zeros(p,cc,rp,npad,device=rows.device,dtype=rows.dtype)
    for destination in range(p):
        peer=shard.for_peer(destination)
        if peer.local_size:
            send[destination,:,:peer.local_size].copy_(contracted[:,peer.start:peer.stop])
    del contracted
    received=torch.empty_like(send)
    dist.all_to_all_single(received,send,group=group)
    del send
    local=received.view(p*cc,rp,npad)[:c]
    local_rpad=k.plane_xs(count,16)
    if local_rpad!=rp:
        # Last ragged rank can cross a 16-row padding boundary. Preserve the
        # output kernel's actual row stride instead of treating it as dense.
        local=local[:,:local_rpad].contiguous()
    return finish_compact(rows,norm,local,weights,cfg,source_math=source_math,norm_out=norm_out,
        source_layout_copy=source_layout_copy,layout_copy_stats=layout_copy_stats)
