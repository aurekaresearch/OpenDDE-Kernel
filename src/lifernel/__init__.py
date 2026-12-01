"""Compatibility import for the former package name.

New code should use :mod:`opendde_kernel`.  The compatibility surface remains
for existing internal OpenDDE launchers while they migrate.
"""

from opendde_kernel import *  # noqa: F401,F403
from opendde_kernel import __all__, __path__ as _implementation_path, __version__

# Keep ``python -m lifernel.integrations...`` working while callers migrate.
__path__ = _implementation_path
