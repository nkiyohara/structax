"""Explicit Chebyshev queries and their shared streaming recurrence."""

from dataclasses import dataclass
from math import isfinite, prod
from numbers import Real

from ... import kernels
from ...backends import working_dtype
from ...fields import static
from ...ir import ask, guard, require
from ...kernels.declare import RegionArgument, kernel
from ...kernels.library import Kernels
from ...operators import Operator
from ...queries import Query, apply, working_precision
from ...rules.core import Pullback, pullback, reduction, tangent
from ...rules.forwarding import as_original
from ._common import Array, _square


@dataclass(frozen=True, repr=False, kw_only=True)
class _ChebyshevSeries(Query):
    """A polynomial action in a family of Chebyshev series on the same vector."""

    vector: Array
    coefficients: tuple[tuple[complex, ...], ...] = static()
    interval: tuple[float, float] = static()


@dataclass(frozen=True, repr=False, kw_only=True)
class ChebyshevAction(_ChebyshevSeries):
    """One explicit Chebyshev polynomial action."""

    index: int = static()

    def output_spec(self, properties):
        return self.vector.shape, _cheb_dtype(self.operator, self.vector, self.coefficients)


@dataclass(frozen=True, repr=False, kw_only=True)
class _ChebyshevActions(_ChebyshevSeries):
    def output_spec(self, properties):
        return (len(self.coefficients), *self.vector.shape), _cheb_dtype(
            self.operator, self.vector, self.coefficients
        )


def _cheb_dtype(a, vector, coefficients):
    dtype = working_precision(a, vector)
    if any(isinstance(c, complex) for row in coefficients for c in row):
        return working_dtype(dtype, "complex")
    return dtype


def chebyshev_actions(a: Operator, b: Array, coefficients, *, interval):
    """Build queries for several Chebyshev series, sharing one recurrence in a joint plan.

    Each coefficient sequence starts at degree zero. The endpoints map to −1 and
    +1 and specify the polynomial's argument, even outside the interval.
    """
    _square(a)
    apply(a, b)  # Validate the action through the public query builder.
    left, right = interval
    if not all(isinstance(x, Real) and isfinite(x) for x in interval) or not left < right:
        raise ValueError("the Chebyshev interval needs finite increasing endpoints")
    rows = tuple(
        tuple(float(c) if isinstance(c, Real) else complex(c) for c in row) for row in coefficients
    )
    if any(
        not row or any(not isfinite(c.real) or not isfinite(c.imag) for c in row) for row in rows
    ):
        raise ValueError("each Chebyshev series needs nonempty, finite coefficients")
    return tuple(
        ChebyshevAction(
            operator=a, vector=b, coefficients=rows, interval=(float(left), float(right)), index=i
        )
        for i in range(len(rows))
    )


def chebyshev_action(a: Operator, b: Array, coefficients, *, interval):
    """Apply the explicitly specified Chebyshev polynomial to b."""
    return chebyshev_actions(a, b, (coefficients,), interval=interval)[0]


def _cheb_scaled_action(a, interval):
    left, right = interval
    halfwidth = right / 2 - left / 2
    center = left / 2 + right / 2
    if halfwidth == 0:
        # A subnormal interval can have a representable width but no half-width.
        halfwidth, center = right - left, left

        def scaled(v):
            return 2 * ((ask(apply(a, v), per_column=True) - center * v) / halfwidth) - v
    else:

        def scaled(v):
            return (ask(apply(a, v), per_column=True) - center * v) / halfwidth

    return scaled


def _chebyshev_regions(action, vector, *, coefficients):
    return (RegionArgument(0, "scaled_action", ((vector, vector.shape),), len(coefficients) - 1),)


@kernel(
    result=lambda action, vector, coefficients: (
        ((len(coefficients[0]), *vector.shape), vector.dtype),
        ((), "index"),
    ),
    regions=_chebyshev_regions,
    flops=lambda action, vector, coefficients: (
        prod(vector.shape) * len(coefficients) * (4 + 2 * len(coefficients[0]))
    ),
    memory=lambda action, vector, coefficients: (
        prod(vector.shape) * (4 + 2 * len(coefficients[0]))
        + len(coefficients) * len(coefficients[0])
    ),
)
def chebyshev_stream(action, vector, *, coefficients): ...


# The streaming kernel exposes a scalar callback status for the whole RHS.
@reduction(_ChebyshevActions, batchable=False, proof="Structax.SpectralExtra.chebyshev")
def shared_chebyshev(a: Operator, vector: Array, coefficients, interval):
    """Stream all series through one Chebyshev three-term recurrence."""
    dtype = _cheb_dtype(a, vector, coefficients)
    vector = as_original(vector, dtype)
    width = max(map(len, coefficients))
    weights = tuple(
        tuple(row[j] if j < len(row) else 0 for row in coefficients) for j in range(width)
    )
    return chebyshev_stream(_cheb_scaled_action(a, interval), vector, coefficients=weights)


# The streaming kernel exposes a scalar callback status for the whole RHS.
@reduction(ChebyshevAction, batchable=False, proof="Structax.SpectralExtra.chebyshev")
def read_chebyshev(a: Operator, vector: Array, coefficients, interval, index):
    """Read this polynomial from the shared Chebyshev recurrence."""
    if len(coefficients[index]) == 1:
        dtype = _cheb_dtype(a, vector, coefficients)
        value = coefficients[index][0] * as_original(vector, dtype)
    else:
        batch = ask(
            _ChebyshevActions(
                operator=a, vector=vector, coefficients=coefficients, interval=interval
            )
        )
        value = batch[index]
    return guard(value, require(kernels.all(kernels.isfinite(value))))


def _cheb_value(q, a, vector):
    row = q.coefficients[q.index]
    dtype = _cheb_dtype(a, vector, q.coefficients)
    vector = as_original(vector, dtype)
    scaled = _cheb_scaled_action(a, q.interval)
    value = row[0] * vector
    previous, present = vector, vector
    for degree, coefficient in enumerate(row[1:], start=1):
        previous, present = (
            present,
            scaled(present) if degree == 1 else 2 * scaled(present) - previous,
        )
        if coefficient != 0:
            value = value + coefficient * present
    return value


@tangent(ChebyshevAction, proof="Structax.Derivatives.apply_variation")
def chebyshev_tangent(query, value, d):
    """Differentiate the fixed Chebyshev polynomial action."""
    return d(lambda q: _cheb_value(q, q.operator, q.vector))


@pullback(ChebyshevAction, proof="Structax.Derivatives.apply_pullback")
def chebyshev_pullback(query, value, cotangent):
    """Transpose the variation of the fixed Chebyshev polynomial action."""
    coefficients = tuple(c.conjugate() for c in query.coefficients[query.index])
    vector = ask(
        chebyshev_action(query.operator.H, cotangent, coefficients, interval=query.interval)
    )

    def scalar(a):
        action = _cheb_value(query, a, query.vector)
        return kernels.sum(kernels.real(kernels.conj(cotangent) * action))

    return Pullback({"vector": vector}, scalar)


KERNELS = Kernels(
    chebyshev_stream,
)
