"""Condition queries with deterministic, matrix-free 1-norm estimation."""

from dataclasses import dataclass
from typing import Any

from .. import kernels as k
from ..backends import register_kinds
from ..errors import Unsupported
from ..fields import static
from ..ir import ask, measure
from ..operators import Diagonal, Identity, Kronecker, Operator
from ..properties import hermitian, unitary
from ..queries import Query, apply, is_square, real_dtype, solve, svdvals, working_precision
from .core import reduction

PROOF = "Structax.ConditionNumber."
REFERENCE = (
    "Higham, FORTRAN codes for estimating the one-norm of a real or complex matrix, "
    "with applications to condition estimation, ACM TOMS 1988, "
    "https://doi.org/10.1145/50063.214386"
)


@dataclass(frozen=True, repr=False, kw_only=True)
class Cond(Query):
    """A condition number, or its reciprocal; p=1 uses a lower estimate."""

    p: int = static(default=1)
    reciprocal: bool = static(default=False)

    def result(self, properties):
        return (), real_dtype(self.operator)


def cond(a, *, p=1, method=None):
    """Estimate κ₁(A) without forming A; p=2 uses singular values.

    The deterministic Hager–Higham estimate is a lower estimate, not a certified
    bound on forward error. Unitary matrices have κ₂=1, but generally κ₁>1.
    """
    if not isinstance(a, Operator):
        raise TypeError("cond expects a Structax operator")
    is_square(a)
    if not int(a.shape[0]):
        raise ValueError("cond requires a nonempty operator")
    if p not in (1, 2):
        raise ValueError("cond supports p=1 or p=2")
    if method is not None:
        raise ValueError("cond currently uses the deterministic Hager–Higham method")
    return Cond(operator=a, p=p)


def rcond(a, *, p=1, method=None):
    """Reciprocal condition estimate, zero when an exact reduction detects singularity.

    Matrix-free estimates retain failed solve statuses: a singular or unresolved
    factorization returns UNRESOLVED/NaN instead of asserting a trustworthy zero.
    """
    query = cond(a, p=p, method=method)
    return Cond(operator=query.operator, p=query.p, reciprocal=True)


def _answer(value, reciprocal):
    measure("condition_estimate", value)
    return k.where(k.eq(value, float("inf")), 0, 1 / value) if reciprocal else value


@reduction(Cond, proof=PROOF + "cond_diagonal")
def cond_diagonal(a: Diagonal, p: int, reciprocal: bool) -> Any:
    """A diagonal's condition number is its largest magnitude divided by its smallest."""
    values = k.abs(k.astype(a.checked_values(), dtype=working_precision(a)))
    largest, smallest = k.max(values), -k.max(-values)
    # The reciprocal remains finite even for an exactly singular diagonal.
    ratio = k.where(smallest > 0, largest / k.where(smallest > 0, smallest, 1), float("inf"))
    ratio = k.where(k.all(k.isfinite(values)), ratio, float("nan"))
    return _answer(ratio, reciprocal)


@reduction(Cond, proof=PROOF + "cond_identity_eq_one")
def cond_identity(a: Identity, p: int, reciprocal: bool) -> Any:
    """The identity has condition number one in every induced norm."""
    return _answer(k.ones((), dtype=real_dtype(a)), reciprocal)


@reduction(Cond, when=unitary, proof=PROOF + "cond_unitary_eq_one")
def cond_unitary(a: Operator, p: int, reciprocal: bool) -> Any:
    """A unitary operator has spectral condition number one."""
    if p != 2:
        raise Unsupported("unitary condition number one requires the spectral norm")
    return _answer(k.ones((), dtype=real_dtype(a)), reciprocal)


@reduction(Cond, proof=PROOF + "cond_kronecker_mul")
def cond_kronecker(a: Kronecker, p: int, reciprocal: bool) -> Any:
    """Induced 1- and 2-norm condition numbers multiply across Kronecker factors."""
    query = rcond if reciprocal else cond
    value = ask(query(a.factors[0], p=p))
    for part in a.factors[1:]:
        value = value * ask(query(part, p=p))
    return value


def _estimate(action, adjoint, vector):
    """Five Hager steps with Higham's alternating-vector safeguard and first ties."""
    n = int(vector.shape[0])
    positions = k.arange(vector, n=n)
    x = vector / n
    estimate = k.zeros((), dtype=vector.real.dtype)
    for _ in range(5):
        y = action(x)
        estimate = k.maximum(estimate, k.sum(k.abs(y)))
        magnitude = k.abs(y)
        phase = k.where(magnitude > 0, y / k.where(magnitude > 0, magnitude, 1), 1)
        z = k.abs(adjoint(phase))
        # argmax uses the first maximizer, hence deterministic even with repeated entries.
        j = -k.max(-k.where(k.eq(z, k.max(z)), positions, n))
        x = k.astype(k.eq(positions, j), dtype=vector.dtype)
    # Tile an exact sign pair with constant-size IR, including odd dimensions.
    one = k.ones((1,), dtype=vector.dtype)
    pair = k.concatenate((one, -one))
    pairs = (n + 1) // 2
    alternating = k.reshape(k.broadcast_to(pair, shape=(pairs, 2)), shape=(2 * pairs,))[:n]
    alternating = alternating * (1 + k.astype(positions, dtype=vector.dtype) / max(n - 1, 1))
    safeguard = k.sum(k.abs(action(alternating))) / k.sum(k.abs(alternating))
    return k.maximum(estimate, safeguard)


def _hager(a, adjoint, p, reciprocal):
    if p != 1:
        raise Unsupported("Hager–Higham estimates the 1-norm condition number")
    vector = k.ones((a.shape[0],), dtype=working_precision(a))
    norm = _estimate(lambda v: ask(apply(a, v)), lambda v: ask(apply(adjoint, v)), vector)
    inverse = _estimate(lambda v: ask(solve(a, v)), lambda v: ask(solve(adjoint, v)), vector)
    return _answer(k.maximum(norm * inverse, 1), reciprocal)


@reduction(Cond, proof=PROOF + "cond_lower_bound_one", reference=REFERENCE)
def cond_hager_higham(a: Operator, p: int, reciprocal: bool) -> Any:
    """Estimate κ₁ from actions and adjoint solves, sharing the planner's saved factors."""
    return _hager(a, a.H, p, reciprocal)


@reduction(Cond, when=hermitian, proof=PROOF + "cond_lower_bound_one", reference=REFERENCE)
def cond_hager_higham_hermitian(a: Operator, p: int, reciprocal: bool) -> Any:
    """A Hermitian operator shares its forward and adjoint estimator actions."""
    return _hager(a, a, p, reciprocal)


@reduction(Cond, proof=PROOF + "cond_diagonal")
def cond_spectral(a: Operator, p: int, reciprocal: bool) -> Any:
    """The spectral condition number is the ratio of extreme singular values."""
    if p != 2:
        raise Unsupported("singular values give the spectral condition number")
    values = ask(svdvals(a))
    ratio = k.where(
        values[-1] > 0, values[0] / k.where(values[-1] > 0, values[-1], 1), float("inf")
    )
    return _answer(ratio, reciprocal)


rules = (
    cond_diagonal,
    cond_identity,
    cond_unitary,
    cond_kronecker,
    cond_hager_higham,
    cond_hager_higham_hermitian,
    cond_spectral,
)
register_kinds()

__all__ = ["Cond", "cond", "rcond", "rules"]
