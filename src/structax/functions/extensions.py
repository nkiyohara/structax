"""Opt-in examples of query, operator and method extensions.

These narrow contracts are for evaluating the extension API. They do not
expand the default mathematical library.
"""

from dataclasses import dataclass
from math import isfinite
from typing import ClassVar

import numpy as np

from .. import kernels as k
from ..backends import register_kinds
from ..checks import pivot_tolerance, relation_tolerance, within_tolerance
from ..errors import Unsupported
from ..fields import static
from ..ir import ask, guard, hold, require
from ..methods import Lanczos, Method, iteration_tolerance
from ..operators import Dense, Diagonal, Operator, Orthonormal
from ..properties import hermitian, implied, positive_definite
from ..queries import Apply, Query, real_dtype, working_precision
from ..result import Status
from ..rules import forms
from ..rules.codecs import Codecs
from ..rules.core import reduction, variation
from ..rules.library import Provider
from .matrix_functions import matrix_function
from .matrix_functions.scalar import SCALAR_DESCRIPTOR
from .spectral import krylov_projection


@dataclass(frozen=True, repr=False, kw_only=True)
class LogPDet(Query):
    """Log product of the positive eigenvalues of B Bᴴ, given the factor B."""

    rank: int = static()

    def __post_init__(self):
        super().__post_init__()
        if type(self.rank) is not int or not 0 < self.rank <= min(self.operator.shape):
            raise ValueError("rank must be a positive integer within the factor dimensions")

    def output_spec(self, properties):
        return (), real_dtype(self.operator)


def log_pdet(factor, *, rank):
    """Use the fixed-rank covariance B Bᴴ without constructing it."""
    return LogPDet(operator=factor, rank=rank)


@reduction(LogPDet, forms=lambda a: (forms.isometric.of(a),), guarantee="numerical")
def log_pdet_svd(a: Dense, forms, rank):
    """Compute twice the sum of log active singular values from the shared thin SVD."""
    left, core, right = isometry_parts(forms[0])
    sigma = core.values
    keep = sigma > k.max(sigma) * pivot_tolerance(max(a.shape), sigma.dtype)
    count = k.sum(k.astype(keep, dtype="index"))
    valid = require(k.eq(count, rank))
    safe = k.where(keep, sigma, 1)
    hold("left", left.in_orientation(left.matrix))
    hold("right", right.in_orientation(right.matrix))
    hold("reciprocal", k.where(keep, 1 / safe, 0))
    return guard(2 * k.sum(k.log(safe)), valid)


def isometry_parts(form):
    parts = forms.isometric.parts(form)
    if (
        parts is None
        or not isinstance(parts[0], Orthonormal)
        or not isinstance(parts[1], Diagonal)
        or not isinstance(parts[2], Orthonormal)
    ):
        raise Unsupported("log_pdet requires an explicit thin singular decomposition")
    return parts


@variation(LogPDet, producers=(log_pdet_svd,))
def covariance_change(query, value, delta, *, held):
    """2 Re tr(B⁺ dB) on a constant-rank stratum, including repeated active values."""
    direction = delta.operator.in_orientation(delta.operator.matrix)
    inner = held["left"].conj().T @ direction @ held["right"]
    return 2 * k.real(k.sum(k.diagonal(inner) * held["reciprocal"]))


@dataclass(frozen=True)
class IntervalIndicator:
    """Store the endpoints as data, including in plan cache keys."""

    lo: float
    hi: float

    def __call__(self, nodes):
        x = k.real(nodes)
        return k.where((x >= self.lo) & (x < self.hi), k.ones(x.shape, dtype=x.dtype), 0)


def spectral_projector(operator, *, interval):
    """Lazy Hermitian spectral projector for [lo, hi). Include all multiplicities."""
    lo, hi = interval
    if not isfinite(lo) or not isfinite(hi) or lo >= hi:
        raise ValueError("Expected an increasing finite interval")
    if hermitian not in implied(operator.promises):
        raise ValueError("spectral_projector requires a Hermitian promise")

    return matrix_function("interval_indicator", IntervalIndicator(float(lo), float(hi)))(operator)


@dataclass(frozen=True, kw_only=True)
class IterativeRefinement(Method):
    """Real SPD refinement using one low-precision Cholesky factor."""

    _solves_system: ClassVar[bool] = True
    factor_dtype: str = static(default="float32")
    residual_dtype: str = static(default="float64")
    corrections: int = static(default=2)
    rtol: float | None = static(default=None)
    atol: float = static(default=0.0)

    @property
    def required_dtypes(self):
        return self.factor_dtype, self.residual_dtype

    def __post_init__(self):
        self._count("corrections")
        self._real("atol")
        if self.rtol is not None:
            self._real("rtol")
        for key in ("factor_dtype", "residual_dtype"):
            dtype = np.dtype(getattr(self, key))
            if dtype.name not in ("float32", "float64"):
                raise ValueError("Refinement requires float32 or float64")
            object.__setattr__(self, key, dtype.name)
        if np.dtype(self.factor_dtype).itemsize > np.dtype(self.residual_dtype).itemsize:
            raise ValueError("Residual precision cannot be narrower than factor precision")


def _correct(lower, a, b, method):
    dtype = np.result_type(a.dtype, b.dtype, method.residual_dtype)
    matrix = k.astype(a, dtype=dtype)
    rhs = k.astype(b, dtype=dtype)

    def solve(x):
        y = k.solve_triangular(lower, k.astype(x, dtype=lower.dtype), lower=True)
        return k.astype(
            k.solve_triangular(lower, y, lower=True, orientation="adjoint"), dtype=dtype
        )

    result = solve(rhs)
    for _ in range(method.corrections):
        result = result + solve(rhs - matrix @ result)
    return result


@reduction(Apply, method=IterativeRefinement, when=positive_definite, batchable=True)
def refine(a: Dense, vector, method: IterativeRefinement):
    """Use widened residuals and one retained Cholesky factor for every correction."""
    if a.dtype.kind != "f" or vector.dtype.kind != "f":
        raise Unsupported("Refinement requires real floating point data")
    matrix = a.in_orientation(a.matrix)
    lower = k.cholesky(k.astype(matrix, dtype=method.factor_dtype))
    lower = guard(lower, require(k.all(k.isfinite(lower))))
    hold("lower", lower)
    x = _correct(lower, matrix, vector, method)
    ax = k.astype(matrix, dtype=x.dtype) @ x
    valid = require(
        within_tolerance(
            ax, k.astype(vector, dtype=x.dtype), iteration_tolerance(method, x.dtype), method.atol
        ),
        Status.NOT_CONVERGED,
        per_column=True,
    )
    return guard(k.astype(x, dtype=working_precision(a, vector)), valid)


@variation(Apply, producers=(refine,))
def refinement_change(query, value, delta, *, held):
    """Differentiate the solved equation, using the retained approximate inverse."""
    a = query.operator.operand
    da = delta.operator.operand
    rhs = delta.vector - da.in_orientation(da.matrix) @ value
    return _correct(held["lower"], a.in_orientation(a.matrix), rhs, query.method)


@dataclass(frozen=True, repr=False, kw_only=True)
class ExpAction(Query):
    """Unweighted exp(t A) b at a single static time."""

    vector: object
    steps: int = static()
    time: float = static()

    def output_spec(self, properties):
        return self.vector.shape, working_precision(self.operator, self.vector)


def exp_action(operator, vector, *, times, steps):
    """One result per time. Compatible queries ask for the same Lanczos projection."""
    krylov_projection(operator, vector, method=Lanczos(), steps=steps)
    times = tuple(float(t) for t in times)
    if not times or not all(map(isfinite, times)):
        raise ValueError("Expected finite, nonempty times")
    return tuple(
        ExpAction(operator=operator, vector=vector, steps=int(steps), time=t) for t in times
    )


@reduction(ExpAction, when=hermitian, guarantee="numerical")
def projected_exponential(a: Operator, vector, steps, time):
    """Use an invariant Krylov space, refusing an unresolved final residual."""
    dtype = working_precision(a, vector)
    if time == 0:
        return k.astype(vector, dtype=dtype)
    basis, h, tail, _ = ask(krylov_projection(a, vector, method=Lanczos(), steps=steps))
    nodes, vectors = k.eigh((h + h.conj().T) * 0.5)
    coords = basis.conj().T @ k.astype(vector, dtype=dtype)
    coeffs = vectors.conj().T @ coords
    scaled = k.exp(nodes * time) * coeffs
    result = basis @ (vectors @ scaled)
    invariant = k.max(k.abs(tail)) <= relation_tolerance(int(a.shape[0]), h.dtype) * k.maximum(
        1, k.max(k.abs(h))
    )
    return guard(result, require(invariant), require(k.all(k.isfinite(result))))


register_kinds(LogPDet, ExpAction, IterativeRefinement)
PROVIDER = Provider(
    "examples.extensions",
    1,
    (log_pdet_svd, covariance_change, refine, refinement_change, projected_exponential),
    codecs=Codecs(
        plan_types=(LogPDet, ExpAction, IterativeRefinement, IntervalIndicator, SCALAR_DESCRIPTOR)
    ),
    requires=(("structax.functions", 1), ("families.dense", 1)),
)
