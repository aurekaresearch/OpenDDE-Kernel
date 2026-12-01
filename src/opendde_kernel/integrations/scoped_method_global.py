"""Clone a verified bound Python method with an instance-local global override."""

from contextlib import contextmanager
from functools import update_wrapper
from types import FunctionType, MethodType


@contextmanager
def scoped_method_global(instances, name, key, value):
    """Bind one isolated clone; restore every instance even on model errors."""
    instances = tuple(instances)
    if not instances or len({id(instance) for instance in instances}) != len(instances):
        raise ValueError("expected distinct target instances")
    first = getattr(instances[0], name)
    if type(first) is not MethodType or first.__self__ is not instances[0]:
        raise TypeError("expected a Python instance method")
    original = first.__func__
    if key not in original.__globals__ or key not in original.__code__.co_names:
        raise ValueError("override is not used by the original function")
    for target in instances:
        bound = getattr(target, name)
        if (name in vars(target) or type(bound) is not MethodType
                or bound.__func__ is not original or bound.__self__ is not target):
            raise ValueError("target already patched or implements a different method")
    namespace = dict(original.__globals__, **{key: value})
    clone = FunctionType(original.__code__, namespace, original.__name__,
                         original.__defaults__, original.__closure__)
    clone.__kwdefaults__ = original.__kwdefaults__
    update_wrapper(clone, original)
    installed = []
    try:
        for target in instances:
            object.__setattr__(target, name, MethodType(clone, target))
            installed.append(target)
        yield
    finally:
        for target in reversed(installed):
            object.__delattr__(target, name)
