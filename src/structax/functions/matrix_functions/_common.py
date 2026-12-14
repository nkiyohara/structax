"""Array helpers shared by matrix-function actions."""

from typing import Any

from ... import kernels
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
