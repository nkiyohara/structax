"""Scaled Taylor exponential and augmented phi-function actions."""

from dataclasses import dataclass

from ... import kernels
from ...calculus.derivatives import operator_variation
from ...errors import Unsupported
from ...fields import static
from ...ir import ask, guard, measure, require
from ...kernels.declare import RegionArgument, kernel
from ...kernels.library import Kernels
from ...kernels.scans import semiseparable_scan
from ...methods import TaylorExp, iteration_tolerance
from ...operators import AppliedFunction, Operator
from ...queries import Apply, Query, apply, working_precision
from ...result import Status
from ...rules.core import Pullback, pullback, reduction, tangent
from ...rules.forwarding import as_original
from ._common import Array, _columns, _square


@dataclass(frozen=True, repr=False, kw_only=True)
class PhiAction(Query):
    """The sum of φ-functions applied to successive right-hand sides."""

    right_sides: Array
    order: int = static()
    vector_rhs: bool = static()

    def output_spec(self, properties):
        n = self.operator.shape[0]
        shape = (n,) if self.vector_rhs else (n, self.right_sides.shape[-1])
        return shape, working_precision(self.operator, self.right_sides)


def phi_sum(a: Operator, *rhs: Array, method: TaylorExp):
    """Apply φ₀(A) B₀ + ⋯ + φₚ(A) Bₚ, where φⱼ(z) = Σₖ zᵏ/(k+j)!.

    AD evaluates the analytic Fréchet block identity with the specified Taylor
    degree and scaling. It does not differentiate adaptive stopping decisions.
    The derivative uses only operator actions and vector-sized block storage.
    """
    _square(a)
    if not isinstance(method, TaylorExp):
        raise TypeError("phi_sum needs TaylorExp")
    if not rhs:
        raise ValueError("phi_sum needs at least one right-hand side")
    for part in rhs:
        apply(a, part)  # Validate the action through the public query builder.
        if part.shape != rhs[0].shape:
            raise ValueError("all right-hand sides must have the same shape")
    dtype = working_precision(a, *rhs)
    packed = kernels.concatenate(
        tuple(kernels.astype(_columns(part), dtype=dtype)[None] for part in rhs)
    )
    return PhiAction(
        operator=a,
        right_sides=packed,
        order=len(rhs) - 1,
        vector_rhs=rhs[0].ndim == 1,
        method=method,
    )


def _taylor_regions(action, rhs, bound, *, max_terms, scale, **options):
    return (RegionArgument(0, "action", ((rhs, rhs.shape),), max_terms * scale),)


@kernel(
    result=lambda action, rhs, bound, **options: (
        (rhs.shape, rhs.dtype),
        (rhs.shape[1:], bool),
        ((), "index"),
        ((), "index"),
    ),
    regions=_taylor_regions,
    flops=lambda action, rhs, bound, max_terms, scale, **options: (
        24 * rhs.shape[0] * rhs.shape[1] * max_terms * scale
    ),
    memory=lambda action, rhs, bound, **options: (7 * rhs.shape[0] + 10) * rhs.shape[1],
    kind="iteration",
)
def taylor_exp_action(action, rhs, bound, *, rtol, max_terms, scale): ...


_AL_MOHY_HIGHAM = "A. H. Al-Mohy and N. J. Higham, SIAM J. Sci. Comput. 33 (2011), 488–511"


def _taylor(action, rhs, bound, method):
    if not all(map(int, rhs.shape)):
        return rhs, kernels.ones(rhs.shape[1:], dtype=bool, like=rhs)
    if bound is None:
        bound = kernels.constant(value=float("inf"), dtype="real")
    values, passed, iterations = taylor_exp_action(
        action,
        rhs,
        bound,
        rtol=iteration_tolerance(method, rhs.dtype),
        max_terms=int(method.max_terms),
        scale=int(method.num_substeps),
    )
    measure("iterations", iterations)
    return values, passed


# The kernel shares stopping, callback status and iteration counts across columns.
@reduction(
    Apply,
    batchable=False,
    method=TaylorExp,
    proof="Structax.SpectralExtra.exp_action",
    reference=_AL_MOHY_HIGHAM,
)
def apply_taylor_exp(a: AppliedFunction, vector: Array, method: TaylorExp):
    """Apply exp(A) with scaled Taylor steps and only actions of A."""
    if a.function.name != "expm":
        raise Unsupported("TaylorExp applies only to exp(A)")
    coefficient = a.operand
    rhs = as_original(_columns(vector), working_precision(coefficient, vector))
    values, passed = _taylor(
        lambda x: ask(apply(coefficient, x)), rhs, coefficient.norm_bound(), method
    )
    if vector.ndim == 1:
        return guard(values[:, 0], require(passed[0], Status.NOT_CONVERGED))
    return guard(values, require(passed, Status.NOT_CONVERGED, per_column=True))


# The augmentation norm and stopping decision couple RHS columns.
@reduction(
    PhiAction,
    batchable=False,
    method=TaylorExp,
    proof="Structax.SpectralExtra.phi_power",
    reference=_AL_MOHY_HIGHAM,
)
def augmented_phi_action(
    a: Operator, right_sides: Array, order: int, vector_rhs: bool, method: TaylorExp
):
    """Evaluate the φ-sum by a Taylor action of a block augmentation with a nilpotent shift."""
    n = a.shape[0]
    rhs = right_sides[0]
    if not int(n) or not int(rhs.shape[1]):
        return rhs[:, 0] if vector_rhs else rhs
    bound = a.norm_bound()
    if order:
        last = kernels.ones((1, rhs.shape[1]), dtype=rhs.dtype, like=rhs)
        rhs = kernels.concatenate(
            (rhs, kernels.zeros((order - 1, rhs.shape[1]), dtype=rhs.dtype, like=rhs), last)
        )
        if bound is not None:
            coupling = kernels.max(kernels.sum(kernels.abs(right_sides[1:]), axis=(0, 1)))
            bound = bound + coupling + int(order > 1)

    def action(x):
        image = ask(apply(a, x[:n]))
        if not order:
            return image
        bottom = x[n:]
        image = image + kernels.sum(right_sides[1:] * bottom[::-1, None, :], axis=0)
        return kernels.concatenate(
            (image, bottom[1:], kernels.zeros((1, x.shape[1]), dtype=x.dtype, like=x))
        )

    values, passed = _taylor(action, rhs, bound, method)
    result = values[:n, 0] if vector_rhs else values[:n]
    return guard(result, require(kernels.all(passed), Status.NOT_CONVERGED))


def _fixed_exp(action, rhs, method):
    """A fixed polynomial recurrence, admissible in a differential region."""
    degrees = kernels.arange(rhs, n=method.max_terms) + 1

    def stage(value, _):
        initial = kernels.concatenate((value[None], value[None]))

        def term(state, degree):
            following = action(state[0]) / (method.num_substeps * degree)
            return kernels.concatenate((following[None], (state[1] + following)[None])), degree

        result, _ = semiseparable_scan(term, initial, degrees)
        return result[1], kernels.sum(degrees)

    value, _ = semiseparable_scan(stage, rhs, kernels.arange(rhs, n=method.num_substeps))
    return value


def _phi_linearization(query, varied, sides):
    """Upper block of exp([[M,dM],[0,M]]) with the nilpotent φ augmentation M.

    ``varied`` and ``sides`` are affine proxies: differentiating this expression
    inserts dA and dB, while both diagonal blocks stay fixed at the primal M.
    No augmented matrix (of either dimension) is constructed.
    """
    a, fixed = query.operator, query.right_sides
    n, p = a.shape[0], query.order
    bottom = kernels.zeros((p, fixed.shape[-1]), dtype=fixed.dtype, like=fixed)
    if p:
        bottom = kernels.concatenate((bottom[:-1], bottom[-1:] + 1))
    lower = kernels.concatenate((fixed[0], bottom))
    upper = kernels.concatenate((sides[0], bottom * 0))
    size = n + p

    def primal(x):
        image = ask(apply(a, x[:n]), per_column=True)
        if not p:
            return image
        tail = x[n:]
        image += kernels.sum(fixed[1:] * tail[::-1, None, :], axis=0)
        return kernels.concatenate((image, tail[1:], tail[:1] * 0))

    def action(x):
        upper, lower = x[:size], x[size:]
        change = operator_variation(a, varied, lower[:n])
        if p:
            change += kernels.sum(sides[1:] * lower[n:][::-1, None, :], axis=0)
            change = kernels.concatenate((change, bottom * 0))
        return kernels.concatenate((primal(upper) + change, primal(lower)))

    result = _fixed_exp(action, kernels.concatenate((upper, lower)), query.method)[:n]
    return result[:, 0] if query.vector_rhs else result


def _phi_adjoint_rhs(query, bar):
    """All φₖ(A)ᴴ bar, using a single augmented fixed polynomial per order."""
    a, p = query.operator, query.order
    rhs = _columns(bar)
    n, count = rhs.shape
    if not int(n) or not int(count):
        return kernels.broadcast_to(rhs[None], shape=query.right_sides.shape)
    results = []
    for order in range(p + 1):
        # n-vector blocks avoid divisions by A and include singular operands.
        zero = kernels.zeros(rhs.shape, dtype=rhs.dtype, like=rhs)
        initial = kernels.concatenate(tuple(zero for _ in range(order)) + (rhs,))

        def action(x):
            image = ask(apply(a.H, x[:n]), per_column=True)
            if order:
                image += x[n : 2 * n]
                return kernels.concatenate((image, x[2 * n :], zero))
            return image

        result = _fixed_exp(action, initial, query.method)[:n]
        results.append(result[None])
    return kernels.concatenate(tuple(results))


@tangent(
    PhiAction,
    guarantee="numerical",
    proof="Structax.PhiDeriv.phi_frechet",
    reference=_AL_MOHY_HIGHAM,
)
def phi_action_tangent(query, value, d):
    """Differentiate φ actions through the exact upper triangular Fréchet identity."""
    if not int(value.shape[0]) or (value.ndim == 2 and not int(value.shape[1])):
        return value * 0
    return d(lambda q: _phi_linearization(query, q.operator, q.right_sides))


@pullback(
    PhiAction,
    guarantee="numerical",
    proof="Structax.PhiDeriv.phi_frechet",
    reference=_AL_MOHY_HIGHAM,
)
def phi_action_pullback(query, value, cotangent):
    """Transpose the matrix-free Fréchet block action, using the real Hilbert pairing."""
    sides = query.right_sides
    if not int(value.shape[0]) or (value.ndim == 2 and not int(value.shape[1])):
        return Pullback({"right_sides": sides * 0}, lambda _: kernels.real(kernels.sum(value * 0)))

    def scalar(a):
        change = _phi_linearization(query, a, sides * 0)
        return kernels.real(kernels.sum(kernels.conj(cotangent) * change))

    return Pullback({"right_sides": _phi_adjoint_rhs(query, cotangent)}, scalar)


KERNELS = Kernels(
    taylor_exp_action,
)
