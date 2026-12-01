"""Opt-in inference-only sample-axis work sharing within an existing CP group.

The original sampler and its full-batch noise/RNG sequence remain untouched.
Only denoiser calls partition the sample axis; each step gathers owned outputs
back in generation order so every rank performs the same original sampler math.
"""
import hashlib
import inspect
import json
import os
import textwrap

EXPECTED = "636083028529572bc0d7fd39f26420f167543a32f992ba840dba958e4d62eef3"


def broadcast_replica_output(value,torch,dist,group,receipt):
    """Agree on private linear-size coordinates, never hide a nonfinite rank."""
    if value.ndim!=3 or value.shape[-1]!=3 or torch.is_grad_enabled():
        raise ValueError('replica agreement requires inference sample/atom/xyz output')
    valid=torch.isfinite(value).all().to(dtype=torch.int32)
    dist.all_reduce(valid,op=dist.ReduceOp.MIN,group=group)
    if not bool(valid):raise RuntimeError('nonfinite denoiser replica before agreement')
    result=value.contiguous().clone()
    source=dist.get_global_rank(group,0) if group is not None else 0
    dist.broadcast(result,src=source,group=group)
    receipt['replica_output_broadcasts']=receipt.get('replica_output_broadcasts',0)+1
    receipt['replica_output_bytes']=receipt.get('replica_output_bytes',0)+result.numel()*result.element_size()
    return result


def denoise_query_replicas(denoiser,kwargs,torch,dist,group,receipt,*,agree):
    if not agree:return denoiser(**kwargs)
    # CP queries must belong to one global trajectory. Independent BF16 atom
    # decoder replicas can otherwise diverge and feed unrelated rows into the
    # next query collective. The original sampler/RNG remains the owner.
    source=dist.get_global_rank(group,0) if group is not None else 0
    values=dict(kwargs)
    for key in ('x_noisy','t_hat_noise_level'):
        value=kwargs[key].contiguous().clone()
        dist.broadcast(value,src=source,group=group)
        values[key]=value
    receipt['replica_input_broadcasts']=receipt.get('replica_input_broadcasts',0)+2
    return broadcast_replica_output(denoiser(**values),torch,dist,group,receipt)


def sample_partition(samples, size, rank):
    if samples < 1 or size < 1 or not 0 <= rank < size:
        raise ValueError("invalid sample partition")
    base, tail = divmod(samples, size)
    lengths = [base + int(i < tail) for i in range(size)]
    return sum(lengths[:rank]), lengths[rank], lengths


def denoise_sharded(denoiser, kwargs, torch, dist, group, rank, size, receipt,*,force_collective=False):
    x, t = kwargs["x_noisy"], kwargs["t_hat_noise_level"]
    if x.ndim != 3 or t.ndim != 1 or t.shape[0] != x.shape[0]:
        raise ValueError("sample sharding requires unbatched sample/atom coordinates")
    start, length, lengths = sample_partition(x.shape[0], size, rank)
    local = None
    if length or force_collective:
        first,count=(start,length) if length else (0,1)
        local_kwargs = dict(kwargs, x_noisy=x.narrow(0, first, count),
                            t_hat_noise_level=t.narrow(0, first, count))
        local = denoiser(**local_kwargs)
        if local.shape != local_kwargs["x_noisy"].shape or local.dtype != x.dtype:
            raise RuntimeError("unexpected local denoiser output contract")
        if not length:
            local=None
            receipt['discarded_collective_calls']=receipt.get('discarded_collective_calls',0)+1
    padded = x.new_zeros((max(lengths), *x.shape[1:]))
    if length:
        padded[:length].copy_(local)
    parts = [torch.empty_like(padded) for _ in range(size)]
    dist.all_gather(parts, padded, group=group)
    result = torch.cat([p[:n] for p, n in zip(parts, lengths) if n], dim=0)
    receipt["calls"] += 1
    receipt["local_samples"] += length
    receipt["global_samples"] += x.shape[0]
    return result


def install(model_class, torch, dist):
    original = model_class.sample_diffusion
    source = textwrap.dedent(inspect.getsource(original))
    if hashlib.sha256(source.encode()).hexdigest() != EXPECTED:
        raise ValueError("Not the frozen sampler entry")

    def sample(self, *args, **kwargs):
        if self.training or torch.is_grad_enabled():
            return original(self, *args, **kwargs)
        from opendde_kernel.integrations.opendde_stage2_pairformer import _active_cp_coordinates
        topology = getattr(self, "_lifernel_nocp_topology", None)
        if topology is None:
            raise RuntimeError("sample sharding requires owned CP topology")
        group, rank, size = _active_cp_coordinates(topology)
        if size <= 1:
            return original(self, *args, **kwargs)
        if args or "denoise_net" not in kwargs:
            raise ValueError("unexpected sampler invocation")
        # Guidance can use differentiation or a different call schedule.
        guidance = self.configs.sample_diffusion.get("guidance")
        if guidance and guidance.get("enabled", False):
            raise ValueError("sample-sharded guidance is not qualified")
        original_denoiser = kwargs["denoise_net"]
        receipt = dict(rank=rank, size=size, calls=0, local_samples=0, global_samples=0)
        policy=os.environ.get('LIFERNEL_CP_DIFFUSION_REPLICA_SYNC','0')
        if policy not in ('0','1'):raise ValueError('replica agreement flag must be0 or1')

        def denoise(**inner):
            token_bias=getattr(self.diffusion_module,'_lifernel_cp_sharded_token_bias_v1',None)
            if token_bias is not None and getattr(token_bias,'query_sharded',False):
                # Query ownership requires the SAME complete samples on every
                # rank. Combining it with different per-rank samples mixes
                # unrelated attention outputs during the row gather.
                receipt['query_sharded_calls']=receipt.get('query_sharded_calls',0)+1
                result=denoise_query_replicas(original_denoiser,inner,torch,dist,group,receipt,agree=policy=='1')
                receipt['calls']+=1
                receipt['local_samples']+=inner['x_noisy'].shape[0]
                receipt['global_samples']+=inner['x_noisy'].shape[0]
                return result
            collective=token_bias is not None
            return denoise_sharded(original_denoiser, inner, torch, dist,
                                   group, rank, size, receipt,force_collective=collective)

        result = original(self, **dict(kwargs, denoise_net=denoise))
        if receipt["calls"] == 0:
            raise RuntimeError("sample sharding missed executed denoiser")
        token_bias=getattr(self.diffusion_module,'_lifernel_cp_sharded_token_bias_v1',None)
        if receipt.get('query_sharded_calls',0):
            if token_bias is None or token_bias.query_calls == 0:
                raise RuntimeError('query-row diffusion did not execute query attention')
            receipt['query_attention_calls']=token_bias.query_calls
            receipt['query_output_gather_bytes']=token_bias.query_output_gather_bytes
            if policy=='1':result=broadcast_replica_output(result,torch,dist,group,receipt)
        elif policy=='1':raise RuntimeError('replica agreement requires the query-owned route')
        print("LIFERNEL_CP_SAMPLE_SHARD=" + json.dumps(receipt, sort_keys=True), flush=True)
        return result

    model_class.sample_diffusion = sample

    def restore():
        if model_class.sample_diffusion is not sample:
            raise RuntimeError("sample sharding ownership changed")
        model_class.sample_diffusion = original
    return restore
