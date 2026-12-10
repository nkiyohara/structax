"""Forward queries through equal forms while preserving their result contract."""

from dataclasses import replace

import numpy as np

from .. import kernels
from ..ir import ask
from ..operators import Operator
from ..queries import Query
from .core import properties_of


def as_original(value, dtype):
    """Restore a result's declared field and dtype after evaluating an equal form."""
    if value.dtype.kind == "c" and (dtype == "real" or np.dtype(dtype).kind != "c"):
        value = kernels.real(value)
    return kernels.astype(value, dtype=dtype) if dtype != value.dtype else value


def forward_query(query: Query, operator: Operator):
    """Evaluate the same query on an equal operator, retaining dtype and column status.

    The caller supplies the complete replacement operator (including any inverse).
    Query parameters and methods are retained. Columns remain aligned with
    the parent's columns for every query kind; scalar and tuple results use their original
    schemas. Casting uses ordinary differentiable kernels and retains guards.
    """
    value = ask(replace(query, operator=operator), per_column=True)
    schema = query.output_spec(properties_of(query.operator))
    if isinstance(value, tuple):
        return tuple(as_original(v, part[1]) for v, part in zip(value, schema, strict=True))
    return as_original(value, schema[1])
