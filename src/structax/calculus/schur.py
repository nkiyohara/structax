"""Triangular forms shared by spectral and Kronecker reductions."""

from dataclasses import replace

from .. import kernels
from ..fields import map_nodes
from ..operators import (
    Operator,
    Triangular,
    operators_in,
)
from ..rules import forms as factored_forms


def without_properties(a):
    """Read the actual stored orientations without using a symmetry promise."""
    if any(part.properties for part in operators_in(a)):
        return map_nodes(
            a,
            lambda part: (
                replace(part, properties=frozenset()) if isinstance(part, Operator) else part
            ),
        )
    return a


def upper_core(core):
    transposed = core.orientation in ("transpose", "adjoint")
    if isinstance(core, Triangular):
        entries = core.entries()
        lower = transposed != core.lower
    else:
        entries = core.in_orientation(core.matrix)
        lower = transposed
    return (kernels.flip(entries, axis=(0, 1)) if lower else entries), lower


def _triangular_schur_parts(a):
    parts = factored_forms.schur.parts(a)
    return parts if parts is not None and isinstance(parts[1], Triangular) else None


triangular_schur = factored_forms.FactoredForm(
    "triangular Schur", _triangular_schur_parts, part_names=("basis", "Schur core")
)
