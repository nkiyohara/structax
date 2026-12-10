"""Array helpers shared by matrix-function actions."""

from typing import Any

from ... import kernels
from ...backends import providing
from ...ir import ask
from ...operators import Operator
from ...queries import apply

Array = Any


def _length(x):
    scale = kernels.max(kernels.abs(x))
    scaled = kernels.abs(x) / kernels.where(scale > 0, scale, 1)
    return scale * kernels.sqrt(kernels.sum(scaled * scaled))


def _columns(x):
    return x[:, None] if x.ndim == 1 else x


def _on_basis(basis, x):
    return ask(apply(basis, x), per_column=True)


def _square(a: Operator) -> None:
    """Require a square argument for a matrix-function query."""
    if int(a.shape[0]) != int(a.shape[1]):
        raise ValueError(f"expected a square operator, got {a.shape}")


def _register_action_kernel(operation) -> None:
    """Bind this package's region actions through the public backend registry."""
    for backend in providing("lanczos"):
        if operation.__name__ not in backend.kernels:
            implementation = getattr(backend.kernels["lanczos"].__self__, operation.__name__)
            backend.kernels.setdefault(operation.__name__, implementation)
