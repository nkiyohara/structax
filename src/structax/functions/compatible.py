"""Hermitian solves with a known complete orthonormal kernel basis."""

from dataclasses import dataclass
from typing import ClassVar

from .. import checks, kernels
from ..backends import register_kinds, working_dtype
from ..calculus.derivatives import operator_variation
from ..ir import ask, guard, require
from ..ir.trace import current
from ..methods import CG, GMRES, MINRES, Method, iteration_tolerance
from ..operators import Array, Dense, Diagonal, Operator
from ..properties import Property, hermitian, positive_definite, positive_semidefinite
from ..queries import (
    Apply,
    Query,
    apply,
    diagonal,
    is_square,
    solve,
    vector_shape,
    working_precision,
)
from ..result import Status
from ..rules import forms as factored_forms
from ..rules.core import Pullback, fact, pullback, reduction, tangent

_PROOF = "Structax.CompatibleQZ.compatible"
_DERIVATIVE = "Structax.CompatibleQZ.sensitivity"


@dataclass(frozen=True, repr=False, eq=False)
class _KernelShift(Operator):
    """A + α N Nᴴ, with α on the scale of A whenever a bound is available."""

    _serializable: ClassVar[bool] = False
    _bound_fields = ("coefficient",)
    coefficient: Operator
    kernel: Operator

    @property
    def shape(self):
        return self.coefficient.shape

    @property
    def dtype(self):
        return working_dtype(self.coefficient.dtype, self.kernel.dtype)

    def norm_bound(self):
        # On ker(A) the eigenvalue is the shift; on its complement A is unchanged.
        bound = self.coefficient.norm_bound()
        return None if bound is None else kernels.where(kernels.eq(bound, 0), 1, bound)

    def _transform(self, adjoint):
        if adjoint:
            return _KernelShift(self.coefficient.H, self.kernel)
        return _KernelShift(self.coefficient.T, self.kernel.conj())

    def _apply_parts(self, vector, action):
        component = action(self.kernel.H, vector)
        scale = self.norm_bound()
        shift = 1 if scale is None else scale
        return action(self.coefficient, vector) + shift * action(self.kernel, component)


@fact(hermitian, when=hermitian, proof="Structax.CompatibleQZ.hermitian_shift")
def hermitian_kernel_shift(a: _KernelShift):
    """Shifting the orthogonal kernel projector preserves Hermiticity."""
    return (a.coefficient,)


@fact(positive_definite, when=positive_semidefinite, proof="Structax.CompatibleQZ.definite_shift")
def definite_kernel_shift(a: _KernelShift):
    """The complete kernel shift of a positive semidefinite operator is positive definite."""
    return (a.coefficient,)


def _act(a, x):
    return ask(apply(a, x), per_column=True)


@reduction(Apply, batchable=True, proof=_PROOF)
def apply_kernel_shift(a: _KernelShift, vector):
    """Apply the projector through its two thin factors."""
    return a._apply_parts(vector, _act)


@dataclass(frozen=True, repr=False, kw_only=True)
class CompatibleSolve(Query):
    """A Hermitian solve with a complete kernel basis and an orthogonal solution."""

    vector: Array

    def output_spec(self, properties: frozenset[Property]):
        return self.vector.shape, working_precision(self.operator, self.vector)


def compatible_solve(
    a: Operator, b: Array, *, kernel: Operator, method: Method | None = None
) -> Query:
    """Solve A x = b with Nᴴ x = 0, for a singular Hermitian A with kernel basis N.

    When the columns of N are an orthonormal basis of ker A and b is orthogonal to
    them, the system has exactly one solution orthogonal to the kernel, which this
    returns. A column of b with a component in the kernel has no solution; it is
    `VIOLATED` and NaN, column by column. A graph Laplacian, whose kernel holds the
    constant vectors, is a typical case.

    Args:
        a: A square operator, declared or inferred `stx.hermitian`.
        b: An array of shape ``(n,)`` or ``(n, k)``.
        kernel: An n × r operator whose columns are an orthonormal basis of the
            kernel of `a`, such as ``stx.orthonormal(N)``. Completeness of the basis
            is a promise for matrix-free iterations. An empty basis, r = 0, gives
            the ordinary solve.
        method: `stx.methods.CG()`, `stx.methods.MINRES()` or `stx.methods.GMRES()`
            or a direct method by default. CG also requires `a` to be positive semidefinite.

    Returns:
        A lazy query whose value has the shape of `b`.

    Raises:
        ValueError: If `kernel` has the wrong number of rows or more columns than
            rows, or `method` is not one of those above.
    """
    is_square(a)
    vector_shape(a, b)
    n, r = kernel.shape
    if n != a.shape[0] or int(r) > int(n):
        raise ValueError("kernel must have shape (n, r) with r <= n")
    if not int(r):
        return solve(a, b, method=method)
    if method is not None and not isinstance(method, (CG, MINRES, GMRES)):
        raise ValueError("compatible_solve supports CG, MINRES and GMRES")
    return CompatibleSolve(operator=_KernelShift(a, kernel), vector=b, method=method)


@reduction(
    CompatibleSolve,
    when=hermitian,
    where=lambda a: isinstance(a.coefficient, Diagonal),
    proof="Structax.CompatibleQZ.full_rank",
)
def diagonal_kernel_solve(a: _KernelShift, vector):
    """Divide on the nonzero diagonal and verify the dimension and supplied null frame."""
    values = kernels.astype(ask(diagonal(a.coefficient)), dtype=working_precision(a))
    nonzero = kernels.ne(values, 0)
    dimension = kernels.sum(kernels.astype(nonzero, dtype="index"))
    complete = kernels.eq(dimension, int(a.shape[0]) - int(a.kernel.shape[1]))
    magnitude = kernels.abs(values)
    cutoff = checks.pivot_tolerance(a.shape[0], values.dtype) * kernels.max(magnitude)
    resolved = kernels.all(kernels.where(nonzero, magnitude > cutoff, True))
    divisors = kernels.where(nonzero, values, 1)
    if vector.ndim == 2:
        nonzero, divisors = nonzero[:, None], divisors[:, None]
    x = kernels.where(nonzero, vector / divisors, 0)
    finite = kernels.all(kernels.isfinite(values))
    symmetric = kernels.all(kernels.eq(values.imag, 0))
    return _verify_solution(
        a,
        vector,
        guard(
            x,
            require(complete & resolved & finite),
            require(kernels.where(finite, symmetric, True), Status.VIOLATED),
        ),
        None,
    )


@reduction(
    CompatibleSolve,
    when=hermitian,
    forms=lambda a: (factored_forms.FormRequest(a, factored_forms.eigen),),
    proof="Structax.CompatibleQZ.full_rank",
)
def resolved_kernel_solve(a: _KernelShift, forms, vector):
    """Certify that the shifted spectrum separates from zero before dividing."""
    basis, spectrum = factored_forms.eigen.parts(forms[0])
    values = ask(diagonal(spectrum))
    ok = checks.resolved(values, kernels.max(kernels.abs(values)))
    divisors = kernels.where(kernels.ne(values, 0), values, 1)
    coordinates = _act(basis.H, vector)
    result = _act(basis, coordinates / (divisors if vector.ndim == 1 else divisors[:, None]))
    return _verify_solution(a, vector, guard(result, require(ok)), None)


@reduction(
    CompatibleSolve,
    when=hermitian,
    where=lambda q: q.method is not None,
    method=Method,
    guarantee="numerical",
    proof=_PROOF,
)
def iterative_kernel_solve(query: CompatibleSolve):
    """Use the requested iteration with the kernel shift applied matrix-free."""
    a = query.operator
    x = ask(solve(a, query.vector, method=query.method), per_column=True)
    return _verify_solution(a, query.vector, x, query.method)


def _verify_solution(a, vector, x, method):
    basis = a.kernel
    eye = kernels.eye(n=basis.shape[1], dtype=working_precision(basis))
    n = basis.in_orientation(basis.matrix) if isinstance(basis, Dense) else ask(apply(basis, eye))
    gram = ask(apply(basis.H, n))
    an = ask(apply(a.coefficient, n))
    rounding = checks.orthogonality_tolerance(a.shape[0], x.dtype)
    bound = a.coefficient.norm_bound()
    # Without a norm bound, a measured action supplies a conservative scale.
    scale = bound
    if scale is None:
        probe = kernels.astype(kernels.arange(n=a.shape[0]) + 1, dtype=x.dtype)
        scale = checks.column_norm(ask(apply(a.coefficient, probe))) / checks.column_norm(probe)
    basis_ok = kernels.all(kernels.abs(gram - eye) <= rounding)
    defect = checks.relation_tolerance(a.shape[0], x.dtype)
    kernel_ok = kernels.all(checks.column_norm(an) <= defect * scale * checks.column_norm(n))
    finite = kernels.all(kernels.isfinite(gram)) & kernels.all(kernels.isfinite(an))
    statuses = [
        require(finite),
        require(kernels.where(finite, basis_ok & kernel_ok, True), Status.VIOLATED),
    ]
    if isinstance(a.coefficient, Dense):
        entries = a.coefficient.matrix
        statuses.append(
            require(
                kernels.where(
                    kernels.all(kernels.isfinite(entries)),
                    kernels.all(
                        kernels.abs(entries - entries.conj().T)
                        <= checks.structure_tolerance(a.shape[0], x.dtype) * scale
                    ),
                    True,
                ),
                Status.VIOLATED,
            )
        )
    coordinates = _act(basis.H, vector)
    finite_rhs = kernels.all(kernels.isfinite(coordinates), axis=0) & kernels.all(
        kernels.isfinite(vector), axis=0
    )
    compatible = checks.column_norm(coordinates) <= rounding * checks.column_norm(vector)
    statuses.extend(
        (
            require(finite_rhs, per_column=True),
            require(kernels.where(finite_rhs, compatible, True), Status.VIOLATED, per_column=True),
        )
    )
    if method is None:
        cutoff, failure = rounding, Status.UNRESOLVED
        if current().verify_residuals:
            error = checks.backward_error(
                _act(a.coefficient, x), x, vector, a.coefficient.norm_bounds().lower
            )
            residual_limit = checks.solve_tolerance(a.shape[0], x.dtype)
            statuses.append(require(error <= residual_limit, failure, per_column=True))
    else:
        rtol = iteration_tolerance(method, x.dtype)
        cutoff, failure = max(rounding, rtol), Status.NOT_CONVERGED
        accurate = checks.within_tolerance(
            _act(a.coefficient, x), vector, max(defect, rtol), method.atol
        )
        statuses.append(require(accurate, failure, per_column=True))
    gauged = checks.column_norm(_act(basis.H, x)) <= cutoff * checks.column_norm(x)
    return guard(x, *statuses, require(gauged, failure, per_column=True))


def _bordered(query, kernel, f):
    # In K[y, μ] = [f, 0], μ=Nᴴf. The shifted solve is restricted to its
    # orthogonal complement; an inhomogeneous gauge g adds N g to y.
    mu = _act(kernel.H, f)
    rhs = f - _act(kernel, mu)
    # Direct primals retain an eigen form of the shift. Named iterations keep
    # its action and use the original method on the sensitivity right-hand side.
    y = ask(solve(query.operator, rhs, method=query.method), per_column=True)
    return y, mu


@tangent(CompatibleSolve, proof=_DERIVATIVE)
def compatible_tangent(query: CompatibleSolve, value, d, *, original):
    """Differentiate both bordered equations at the compatible solution (x, 0)."""
    a = original.operator
    f = d(lambda q: q.vector - operator_variation(a.coefficient, q.operator.coefficient, value))
    g = d(lambda q: -operator_variation(a.kernel.H, q.operator.kernel.H, value))
    y, _ = _bordered(query, a.kernel, f)
    return y + _act(a.kernel, g)


@pullback(CompatibleSolve, proof=_DERIVATIVE)
def compatible_pullback(query: CompatibleSolve, value, cotangent, *, original):
    """Solve one adjoint bordered system and pair its two rows with their variations."""
    a = original.operator
    y, mu = _bordered(query, a.kernel, cotangent)

    def scalar(varied):
        ax = operator_variation(a.coefficient, varied.coefficient, value)
        gauge = operator_variation(a.kernel.H, varied.kernel.H, value)
        return -kernels.real(kernels.sum(y.conj() * ax) + kernels.sum(mu.conj() * gauge))

    return Pullback({"vector": y}, scalar)


rules = (
    hermitian_kernel_shift,
    definite_kernel_shift,
    apply_kernel_shift,
    diagonal_kernel_solve,
    resolved_kernel_solve,
    iterative_kernel_solve,
    compatible_tangent,
    compatible_pullback,
)

register_kinds()
