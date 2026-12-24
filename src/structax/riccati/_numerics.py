"""Array primitives shared by control problems."""

from __future__ import annotations

from array_api_compat import array_namespace

from .._domain import eye_like
from ..api import results as execute_results
from ..operators import dense
from ..properties import positive_definite
from ..queries import solve as linear_solve


def _checked_solve(a, b, limits, rules, verify_residuals):
    return execute_results(
        linear_solve(dense(a, positive_definite), b),
        limits=limits,
        verify_residuals=verify_residuals,
        rules=rules,
    )


def _norm(x):
    return array_namespace(x).linalg.vector_norm(x.reshape(-1))


def _scalar(xp, value, like, dtype=None):
    return xp.asarray(value, dtype=dtype, device=getattr(like, "device", None))


def _unit(x):
    return eye_like(x.shape[0], x)
