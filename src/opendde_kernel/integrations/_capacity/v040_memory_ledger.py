"""Opt-in diagnostic stage events; never a formal performance timing mode."""
import functools,inspect,json,time


def _expand_consuming(original,model,values):
    # Do not retain an input pair after the original callee replaces its local
    # z during expansion. A normal *args/**kwargs observer keeps that storage
    # alive until the entire structural refiner returns.
    return original(model,input_feature_dict=values.pop('input_feature_dict'),
        s_inputs=values.pop('s_inputs'),s=values.pop('s'),z=values.pop('z'),
        chunk_size=values.pop('chunk_size'))


def install(model_class,torch):
    """Wrap semantic entry points after source-pinned capacity installation."""
    import torch.distributed as dist
    rank=dist.get_rank() if dist.is_initialized() else 0
    def emit(stage,event,**extra):
        torch.cuda.synchronize()
        free,total=torch.cuda.mem_get_info()
        payload=dict(event='cp_capacity_stage',stage=stage,phase=event,rank=rank,
            monotonic=time.monotonic(),allocated=torch.cuda.memory_allocated(),
            reserved=torch.cuda.memory_reserved(),free=free,total=total,
            timing_scope='synchronized_diagnostic_not_performance',**extra)
        print('LIFERNEL_CP_MEMORY_LEDGER='+json.dumps(payload,sort_keys=True),flush=True)
    originals={};installed={}
    names=('get_pairformer_output','expand_to_structural_tokens','prepare_diffusion_cache',
           'run_sample_diffusion_stage','run_distogram_contact_stage','run_confidence_head_stage',
           'finish_predictions','sample_diffusion')
    try:
        for name in names:
            original=getattr(model_class,name);originals[name]=original
            def make_wrapper(original,name):
                @functools.wraps(original)
                def wrapper(self,*args,**kwargs):
                    emit(name,'begin')
                    calls=0
                    if name=='sample_diffusion' and not args and 'denoise_net' in kwargs:
                        denoiser=kwargs['denoise_net']
                        def observed_denoiser(**inner):
                            nonlocal calls
                            result=denoiser(**inner);calls+=1
                            emit('denoiser','complete',call=calls)
                            return result
                        kwargs=dict(kwargs,denoise_net=observed_denoiser)
                    try:
                        if name=='expand_to_structural_tokens':
                            bound=inspect.signature(original).bind(self,*args,**kwargs)
                            bound.apply_defaults();bound.arguments.pop('self')
                            args=();kwargs.clear()
                            result=_expand_consuming(original,self,bound.arguments)
                        else:
                            result=original(self,*args,**kwargs)
                    except BaseException as exc:
                        # Do not allocate/call CUDA after an async device fault.
                        print('LIFERNEL_CP_MEMORY_LEDGER='+json.dumps(dict(
                            event='cp_capacity_stage',stage=name,phase='error',rank=rank,
                            error_type=type(exc).__name__,message=str(exc))),flush=True)
                        raise
                    emit(name,'end',denoiser_calls=calls)
                    return result
                return wrapper
            candidate=make_wrapper(original,name);installed[name]=candidate
            setattr(model_class,name,candidate)
    except BaseException:
        for name,value in originals.items():setattr(model_class,name,value)
        raise
    def restore():
        for name,candidate in installed.items():
            if getattr(model_class,name) is not candidate:
                raise RuntimeError('capacity observation ownership changed: '+name)
        for name,value in originals.items():setattr(model_class,name,value)
    return restore
