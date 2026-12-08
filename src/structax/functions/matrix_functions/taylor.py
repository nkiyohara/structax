"""Scaled Taylor exponential and augmented phi-function actions."""

from dataclasses import dataclass

from ... import kernels
from ...answers import Status
from ...errors import Unsupported
from ...fields import static
from ...ir import ask, check, guard, measure
from ...kernels.declare import RegionArgument, kernel
from ...methods import Method, tolerance
from ...operators import Applied, Operator
from ...queries import Apply, Query, apply, working_precision
from ...rules.closure import as_original
from ...rules.core import reduction
from ._common import Array, _columns, _register_action_kernel, _square


@dataclass(frozen=True)
class TaylorExp(Method):
    """Scaled Taylor action with at most max_terms terms at each of scale substeps.

    With a structural norm bound the geometric tail controls each substep.
    Otherwise two consecutive Taylor terms provide the stopping estimate.
    """

    rtol: float | None = static(default=None)
    max_terms: int = static(default=40)
    scale: int = static(default=1)

    def __post_init__(self):
        for name in ("max_terms", "scale"):
            self._count(name)
        if self.rtol is not None:
            self._real("rtol")


@dataclass(frozen=True, repr=False, kw_only=True)
class PhiAction(Query):
    """The sum of φ-functions applied to successive right-hand sides."""

    right_sides: Array
    order: int = static()
    vector_rhs: bool = static()

    def result(self, properties):
        n = self.operator.shape[0]
        shape = (n,) if self.vector_rhs else (n, self.right_sides.shape[-1])
        return shape, working_precision(self.operator, self.right_sides)


def phi_action(a: Operator, *rhs: Array, method: TaylorExp):
    """Apply φ₀(A) B₀ + ⋯ + φₚ(A) Bₚ, where φⱼ(z) = Σₖ zᵏ/(k+j)!."""
    _square(a)
    if not isinstance(method, TaylorExp):
        raise TypeError("phi_action needs TaylorExp")
    if not rhs:
        raise ValueError("phi_action needs at least one right-hand side")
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
    _register_action_kernel(taylor_exp_action)
    if bound is None:
        bound = kernels.constant(value=float("inf"), dtype="real")
    values, passed, iterations = taylor_exp_action(
        action,
        rhs,
        bound,
        rtol=tolerance(method, rhs.dtype),
        max_terms=int(method.max_terms),
        scale=int(method.scale),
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
def apply_taylor_exp(a: Applied, vector: Array, method: TaylorExp):
    """Apply exp(A) with scaled Taylor steps and only actions of A."""
    if a.function.name != "exp":
        raise Unsupported("TaylorExp applies only to exp(A)")
    coefficient = a.operand
    rhs = as_original(_columns(vector), working_precision(coefficient, vector))
    values, passed = _taylor(
        lambda x: ask(apply(coefficient, x)), rhs, coefficient.norm_bound(), method
    )
    if vector.ndim == 1:
        return guard(values[:, 0], check(passed[0], Status.NOT_CONVERGED))
    return guard(values, check(passed, Status.NOT_CONVERGED, per_column=True))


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
    return guard(result, check(kernels.all(passed), Status.NOT_CONVERGED))
