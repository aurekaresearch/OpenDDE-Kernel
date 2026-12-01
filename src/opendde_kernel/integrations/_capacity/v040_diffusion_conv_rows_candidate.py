"""Inference-only spatial chunks of the original 1x1 convolution, no core change."""
import hashlib
import inspect
import textwrap

EXPECTED='fe52b9e8d0917d802f3f47dded7066822a928a9ebef7766053e59029bc9cdf4a'

def conv_rows(functional, value, weight, torch, rows=32):
    if value.ndim!=3 or weight.ndim!=4 or tuple(weight.shape[-2:])!=(1,1) or rows<1:
        raise ValueError('Only unbatched CHW 1x1 projection is supported')
    channels,height,width=value.shape
    if weight.shape[1]!=channels:raise ValueError('Channel mismatch')
    output=torch.empty((weight.shape[0],height,width),device=value.device,dtype=value.dtype)
    for start in range(0,height,rows):
        end=min(start+rows,height)
        # Only this small stripe may be copied by cuDNN, never the full CHW input.
        block=functional.conv2d(value[:,start:end,:],weight)
        output[:,start:end,:].copy_(block)
        del block
    return output

def install(module_class,torch,event,threshold_bytes=8*1024**3):
    original=module_class.standard_multihead_attention
    source=textwrap.dedent(inspect.getsource(original))
    if hashlib.sha256(source.encode()).hexdigest()!=EXPECTED:raise ValueError('Not frozen AttentionPairBias source')
    old='        bias = F.conv2d(z, weight)';assert source.count(old)==1
    source=source.replace(old,'        bias = _v040_conv_rows(self, z, weight)')
    functional=original.__globals__['F']
    def project(self,value,weight):
        enabled=(not self.training and not torch.is_grad_enabled()
            and not torch.is_autocast_enabled() and not value.requires_grad
            and value.is_cuda and value.dtype==torch.float32 and value.ndim==3
            and value.shape[0]==256 and weight.shape[0]==16 and value.shape[1]%32==0
            and value.numel()*value.element_size()>=threshold_bytes)
        if not enabled:return functional.conv2d(value,weight)
        before=torch.cuda.memory_allocated(value.device)
        result=conv_rows(functional,value,weight,torch)
        event(dict(input_shape=list(value.shape),output_shape=list(result.shape),rows=32,
            allocated_before=before,allocated_after=torch.cuda.memory_allocated(value.device)))
        return result
    namespace=dict(original.__globals__,_v040_conv_rows=project)
    exec(compile(source,'<v040-diffusion-conv-rows>','exec'),namespace)
    candidate=namespace['standard_multihead_attention'];module_class.standard_multihead_attention=candidate
    def restore():
        assert module_class.standard_multihead_attention is candidate
        module_class.standard_multihead_attention=original
    return restore
