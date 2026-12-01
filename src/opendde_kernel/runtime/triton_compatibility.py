"""Select the installed Gluon Hopper TMA API without patching Triton."""
import inspect


def gluon_cta_barrier(language):
    """Select the same CTA barrier across Triton 3.6 and newer Gluon APIs."""
    for name in ("barrier", "thread_barrier"):
        function = getattr(language, name, None)
        if callable(function):
            return function
    raise ImportError("No compatible Gluon CTA barrier API; use the portable member")


def hopper_tma_loader(tma):
    # Triton 3.9 retains the old name as a callable that always raises.
    # Prefer the current API; older installations fall back to the old name.
    for name in ("async_load", "async_copy_global_to_shared"):
        function = getattr(tma, name, None)
        if callable(function):
            try:
                inspect.signature(function).bind(None, None, None, None)
            except (TypeError, ValueError) as error:
                raise ImportError("Unsupported Gluon TMA call signature: " + name) from error
            return function
    raise ImportError("No compatible Gluon Hopper TMA load API; use the portable member")
