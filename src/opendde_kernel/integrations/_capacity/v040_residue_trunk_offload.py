"""Copy-only residue pair staging during the expanded structural refiner."""
import json,os
STATS=dict(calls=0,staged_bytes=0,restored_bytes=0)

def stage(model,mode,z,torch,threshold_bytes=1024**3):
    from ..cp_owned_pair_cache import ownership
    if ownership(z) is not None:return None
    flag=os.environ.get('LIFERNEL_CP_OFFLOAD_RESIDUE_AROUND_REFINER','0')
    if flag not in ('0','1'):raise ValueError('residue staging flag must be 0 or 1')
    if (flag!='1' or mode!='inference' or model.training or torch.is_grad_enabled()
            or not model.enable_structural_token_expansion or not z.is_cuda
            or z.requires_grad or not z.is_contiguous() or z.ndim!=3
            or z.numel()*z.element_size()<threshold_bytes):return None
    return dict(host=z.to(device='cpu'),device=z.device,dtype=z.dtype,shape=tuple(z.shape),bytes=z.numel()*z.element_size())

def expand_consuming(model,values,chunk_size):
    # Pop, rather than keep a tuple holding the old GPU pair during the call.
    return model.expand_to_structural_tokens(input_feature_dict=values.pop(0),
        s_inputs=values.pop(0),s=values.pop(0),z=values.pop(0),chunk_size=chunk_size)

def restore(staged):
    result=staged['host'].to(device=staged['device'])
    assert result.dtype==staged['dtype'] and tuple(result.shape)==staged['shape']
    STATS['calls']+=1;STATS['staged_bytes']+=staged['bytes'];STATS['restored_bytes']+=staged['bytes']
    print('LIFERNEL_CP_RESIDUE_STAGING='+json.dumps(dict(STATS,shape=staged['shape'],dtype=str(staged['dtype']),scope='copy_only_residue_pair_restored_before_branch_selection')),flush=True)
    return result
