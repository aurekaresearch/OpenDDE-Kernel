"""Guard BioIR's packed AdaLN kernel against heterogeneous operand dtypes."""

from functools import wraps
import os


def atom_adaln_dtype_guard_enabled():
    """Default safe; explicit zero remains a diagnostic opt-out."""
    flag = "LIFERNEL_BIOIR_ATOM_ADALN_DTYPE_GUARD"
    value = os.environ.get(flag, "1")
    if value not in {"0", "1"}:
        raise ValueError(f"{flag} must be 0 or 1")
    return value == "1"


def _guarded_normalize(norm, counts):
    """Validate and prepare a wrapper without changing the delegate."""
    if (
        "normalize" in vars(norm)
        or not callable(getattr(norm, "normalize", None))
        or not callable(getattr(norm, "a_norm", None))
        or not callable(getattr(norm, "_maybe_mask", None))
    ):
        raise TypeError("unexpected BioIR AdaLN normalize contract")
    original = norm.normalize

    @wraps(original)
    def normalize(a, s_scale, s_bias, buffers=None, buffer_key="adaln_out",
                  mask=None, excluded=None):
        if a.dtype == s_scale.dtype == s_bias.dtype:
            return original(a, s_scale, s_bias, buffers, buffer_key, mask, excluded)
        label = f"{a.dtype}/{s_scale.dtype}/{s_bias.dtype}"
        counts[label] = counts.get(label, 0) + 1
        # Preserve the separate operands' original rounding and promotion.
        # The local SDPA path has no shared work buffers; the inline path
        # itself has no caller-owned output-buffer requirement.
        result = s_scale.sigmoid() * norm.a_norm(a) + s_bias
        return norm._maybe_mask(result, mask, excluded)

    return normalize


def guard_mixed_dtype_normalize(norm, counts):
    """Return exact inline BioIR math when its homogeneous CUBIN cannot serve."""
    norm.normalize = _guarded_normalize(norm, counts)


def install_atom_adaln_dtype_guard(delegate):
    """Own the two coordinate atom transformers only; never patch BioIR globally."""
    norms = []
    for site in ("atom_attention_encoder", "atom_attention_decoder"):
        transformer = getattr(delegate, site).atom_transformer
        for layer in transformer.layers:
            attention = layer.pair_bias_attn
            if not (attention.use_separate_layer_norm and attention.use_ada_layer_norm):
                raise TypeError("expected separate AdaLN in BioIR local attention")
            norms.extend((attention.layer_norm_a_q, attention.layer_norm_a_k,
                          layer.transition.adaln))
    if not norms or len({id(n) for n in norms}) != len(norms):
        raise TypeError("expected distinct BioIR atom AdaLN instances")
    counts = {}
    # Check every instance before installing any wrapper. An incompatible
    # later norm must not leave an otherwise rejected delegate half-patched.
    wrappers = [_guarded_normalize(norm, counts) for norm in norms]
    for norm, wrapper in zip(norms, wrappers):
        norm.normalize = wrapper
    return counts
