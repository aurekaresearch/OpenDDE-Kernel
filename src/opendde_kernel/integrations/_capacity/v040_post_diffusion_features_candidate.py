"""Drop consumed structural RelP only after cached inference sampling returns."""
import inspect
import os


def release_sampling_caches(model, torch, event):
    """Opt-in lifetime change; keep all graph replays within sampling intact."""
    if (os.environ.get("LIFERNEL_CP_RELEASE_AFTER_SAMPLING", "0") != "1"
            or model.training or torch.is_grad_enabled()):
        return
    release = getattr(model, "_lifernel_diffusion_release_caches_v1", None)
    if not callable(release):
        raise RuntimeError("Sampling-cache release requested without owned fusion cache")
    # Retire graph replay work before destroying graph/static-buffer ownership.
    torch.cuda.synchronize()
    before = torch.cuda.memory_allocated()
    release()
    member = getattr(model, "_lifernel_cp_diffusion_member_v1", None)
    if member is not None:
        member.release_rollout()
    after = torch.cuda.memory_allocated()
    event(dict(phase="sampling_caches_released", allocated_before=before,
               allocated_after=after))
    print(f"LIFERNEL_CP_SAMPLING_CACHE_RELEASE before={before} after={after}", flush=True)

def validate_sampling(model_class):
    for name in ("run_sample_diffusion_stage", "select_pair_output_branch", "finish_predictions"):
        if not callable(getattr(model_class, name, None)):
            raise ValueError(f"Missing inference stage: {name}")
    parameters = inspect.signature(model_class.run_sample_diffusion_stage).parameters
    if not any(p.kind == p.VAR_KEYWORD for p in parameters.values()):
        if not {"input_feature_dict", "cache"} <= parameters.keys():
            raise ValueError("Sampling requires input_feature_dict and cache")


def release_features(model, features, cache, torch, event, threshold_bytes):
    value = features.get('relp')
    enabled = (not model.training and not torch.is_grad_enabled()
               and model.enable_structural_token_expansion and model.pair_output_space == 'residue'
               and cache.get('pair_z') is not None and value is not None
               and value.is_cuda and not value.requires_grad
               and value.numel() * value.element_size() >= threshold_bytes)
    if not enabled:
        return
    metadata = dict(shape=list(value.shape), dtype=str(value.dtype),
        bytes=value.numel() * value.element_size(), allocated_before=torch.cuda.memory_allocated())
    del features['relp']; del value
    metadata['allocated_after'] = torch.cuda.memory_allocated()
    event(metadata)


def install(model_class, torch, event, threshold_bytes=4 * 1024**3):
    validate_sampling(model_class)
    original = model_class.run_sample_diffusion_stage

    def sample(self, **kwargs):
        result = original(self, **kwargs)
        release_sampling_caches(self, torch, event)
        release_features(self, kwargs['input_feature_dict'], kwargs['cache'], torch, event, threshold_bytes)
        return result

    model_class.run_sample_diffusion_stage = sample

    def restore():
        assert model_class.run_sample_diffusion_stage is sample
        model_class.run_sample_diffusion_stage = original
    return restore
