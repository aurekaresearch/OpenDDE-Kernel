"""Release a dead structural trunk after complete diffusion caches exist."""
import hashlib
import inspect
import textwrap

EXPECTED_MAIN = '21cf47b5632e6920adac661ecdb7b07aa9e4a11391e675a3232d7a156962a7f2'
# OpenDDE 2.0.0 retains the same ownership and rewrite sites.
PUBLIC_V2_EXPECTED_MAIN = 'dd3f07decd2a35af8d938b05c221eda0f30bc60aa7339fd4549c49bf458f0ffb'


def eligible(model, mode, cache, z, pair_z, torch, threshold_bytes):
    return (mode == 'inference' and not model.training and not torch.is_grad_enabled()
            and cache.get('pair_z') is not None and z is not None
            and z.is_cuda and not z.requires_grad
            and z.numel() * z.element_size() >= threshold_bytes
            and pair_z is not z
            and pair_z.untyped_storage().data_ptr() != z.untyped_storage().data_ptr())


def install(model_class, torch, event, threshold_bytes=8 * 1024**3):
    original = model_class.main_inference_loop
    source = textwrap.dedent(inspect.getsource(original))
    digest = hashlib.sha256(source.encode()).hexdigest()
    if digest not in (EXPECTED_MAIN, PUBLIC_V2_EXPECTED_MAIN):
        raise ValueError('Not the frozen consumer inference loop')
    if digest == PUBLIC_V2_EXPECTED_MAIN:
        # The v2 public entry rejects non-inference modes in its caller.
        # Its loop no longer receives the legacy mode argument.
        marker = "    step_st = time.time()"
        if source.count(marker) != 1:
            raise ValueError("Public inference entry changed")
        source = source.replace(marker, "    mode = 'inference'\n" + marker)
    marker = '''    self.run_sample_diffusion_stage(
        pred_dict=pred_dict,'''
    assert source.count(marker) == 1
    replacement = '''    if _v040_release_eligible(self, mode, cache, z, pair_z):
        _v040_metadata = dict(shape=list(z.shape), dtype=str(z.dtype),
            bytes=z.numel() * z.element_size(),
            allocated_before=_v040_torch.cuda.memory_allocated(z.device))
        z = None
        _v040_metadata['allocated_after'] = _v040_torch.cuda.memory_allocated()
        _v040_release_event(_v040_metadata)
    self.run_sample_diffusion_stage(
        pred_dict=pred_dict,'''
    source = source.replace(marker, replacement)
    cache_marker = '''    cache = self.prepare_diffusion_cache(
        input_feature_dict=input_feature_dict,
        z=z,
    )'''
    if source.count(cache_marker) != 1:
        raise ValueError('Frozen diffusion cache ownership boundary changed')
    source = source.replace(cache_marker,
        '    _v040_release_dead_features(self, mode, input_feature_dict, pair_input_feature_dict)\n'
        '    with _v040_consume_structural_pair(self, mode, z, pair_z):\n'
        + textwrap.indent(cache_marker, '    '))
    expansion='''    input_feature_dict, s_inputs, s, z = self.expand_to_structural_tokens(
        input_feature_dict=input_feature_dict,
        s_inputs=s_inputs,
        s=s,
        z=z,
        chunk_size=structural_chunk_size,
    )'''
    if source.count(expansion)!=1:raise ValueError('Frozen structural expansion boundary changed')
    expansion_new='''    _v040_residue_stage = _v040_stage_residue(self,mode,z)
    if _v040_residue_stage is None:
''' + textwrap.indent(expansion,'    ') + '''
    else:
        residue_z = _v040_residue_stage["host"]
        _v040_expand_values = [input_feature_dict,s_inputs,s,z]
        z = None
        input_feature_dict,s_inputs,s,z = _v040_expand_consuming(self,_v040_expand_values,structural_chunk_size)
        residue_z = _v040_restore_residue(_v040_residue_stage)
        del _v040_residue_stage,_v040_expand_values
'''
    source=source.replace(expansion,expansion_new)
    from . import v040_residue_trunk_offload as offload
    from . import v040_pair_cache_rows_candidate as cache_rows
    from . import v040_dead_trunk_features as dead_features
    namespace = dict(original.__globals__, _v040_torch=torch, _v040_release_event=event,
        _v040_release_dead_features=lambda model,mode,structural,residue:
            dead_features.release(model,mode,structural,residue,torch,event),
        _v040_stage_residue=lambda model,mode,z:offload.stage(model,mode,z,torch),
        _v040_expand_consuming=offload.expand_consuming,_v040_restore_residue=offload.restore,
        _v040_consume_structural_pair=lambda model,mode,z,pair_z:
            cache_rows.consume_structural_pair(model,mode,z,pair_z,torch),
        _v040_release_eligible=lambda model, mode, cache, z, pair_z:
            eligible(model, mode, cache, z, pair_z, torch, threshold_bytes))
    exec(compile(source, '<v040-cached-trunk-lifetime>', 'exec'), namespace)
    candidate = namespace['main_inference_loop']
    model_class.main_inference_loop = candidate

    def restore():
        assert model_class.main_inference_loop is candidate
        model_class.main_inference_loop = original
    return restore
