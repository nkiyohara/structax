"""Cosine bases, shifted Krylov families and determinant polynomials."""

from dataclasses import dataclass
from math import isfinite, pi, sqrt
from numbers import Real
from operator import index
from typing import ClassVar

from .. import checks, kernels
from ..answers import Status
from ..backends import canonical_dtype, register_kinds
from ..errors import Unsupported
from ..fields import static
from ..functions.spectral import matrix_array
from ..ir import ask, check, guard, measure
from ..kernels.declare import RegionArgument, kernel
from ..methods import CG, Method, tolerance
from ..operators import (
    Array,
    BlockDiagonal,
    Diagonal,
    Identity,
    Inverse,
    Leaf,
    Operator,
    Product,
    Stack,
    diag,
    identity,
)
from ..operators.helpers import action_input, array_input, promote_dtypes
from ..properties import Property, assume, hermitian, positive_definite, symmetric, unitary
from ..queries import (
    Apply,
    LeastSquares,
    Query,
    apply,
    diagonal,
    eigvals,
    is_square,
    solve,
    vector_shape,
    working_precision,
)
from . import shapes, spectral
from .closure import as_original
from .core import Pullback, derivative, fact, factorization, properties_of, reduction, tangent
from .factorizations import separate_with_identity
from .structured import _family, _family_forms

_STRANG = "G. Strang, The discrete cosine transform, SIAM Review 41 (1999), 135–147"
_JEGERLEHNER = "B. Jegerlehner, Krylov space solvers for shifted linear systems, hep-lat/9612014"


@dataclass(frozen=True, repr=False, eq=False)
class Cosine(Leaf):
    """The orthonormal DCT-II on a cell-centered grid."""

    serializable: ClassVar[bool] = True

    n: int = static()
    properties: frozenset[Property] = static(default=frozenset((unitary,)), kw_only=True)

    @property
    def shape(self):
        return self.n, self.n

    @property
    def dtype(self):
        return "real"

    def norm_bound(self):
        return kernels.constant(value=1, dtype="real")

    def matvec(self, x):
        x = kernels.astype(x, dtype=working_precision(self, x))
        inverse = self.orientation in ("adjoint", "transpose")
        n = self.n
        k = kernels.arange(n=n)
        angle = kernels.astype(k, dtype=x.real.dtype) * (pi / (2 * n))
        phase = kernels.exp(1j * angle)
        weight = kernels.where(kernels.eq(k, 0), sqrt(2), 1)
        if x.ndim == 2:
            phase, weight = phase[:, None], weight[:, None]

        def transform(value):
            if inverse:
                spectrum = value * phase * weight
                spectrum = kernels.concatenate(
                    (
                        spectrum,
                        kernels.zeros(spectrum[:1].shape, dtype=spectrum.dtype, like=spectrum),
                        spectrum[1:][::-1].conj(),
                    )
                )
                return kernels.fft(spectrum, inverse=True)[:n].real
            extended = kernels.concatenate((value, value[::-1]))
            return (kernels.fft(extended)[:n] * phase.conj()).real / weight

        result = transform(x.real)
        if canonical_dtype(x).kind == "c":
            result = result + 1j * transform(x.imag)
        return as_original(result, x.dtype)


def cosine(n: int) -> Cosine:
    """The normalized DCT-II with rows ordered from constant to highest frequency."""
    n = index(n)
    if n < 1:
        raise ValueError("a cosine transform needs positive order")
    return Cosine(n)


@fact(unitary, proof="Structax.SpectralExtra.cosine_isometry")
def cosine_isometry(a: Cosine):
    """The normalized cosine transform preserves the inner product."""
    return ()


@dataclass(frozen=True, repr=False, eq=False)
class ReflectiveTridiagonal(Leaf):
    """A real symmetric tridiagonal stencil with cell-centered reflection."""

    serializable: ClassVar[bool] = True

    center: Array
    neighbor: Array
    n: int = static()

    @property
    def shape(self):
        return self.n, self.n

    @property
    def dtype(self):
        return promote_dtypes(canonical_dtype(self.center), canonical_dtype(self.neighbor))

    def norm_bound(self):
        return kernels.abs(self.center + 2 * self.neighbor) + 4 * kernels.abs(self.neighbor)

    def matvec(self, x):
        x = action_input(self, x)
        edges = x[1:] - x[:-1]
        zero = kernels.zeros(x[:1].shape, dtype=x.dtype, like=x)
        laplacian = kernels.concatenate((edges, zero)) - kernels.concatenate((zero, edges))
        return (self.center + 2 * self.neighbor) * x + self.neighbor * laplacian

    def _transform(self, adjoint):
        return self


def reflective_tridiagonal(n: int, diagonal=2.0, off_diagonal=-1.0, *properties: Property):
    """Build the stencil with ghost values x₋₁ = x₀ and xₙ = xₙ₋₁."""
    n = index(n)
    if n < 1:
        raise ValueError("a reflective stencil needs positive order")
    diagonal, off_diagonal = array_input(diagonal, 0), array_input(off_diagonal, 0)
    if any(canonical_dtype(v).kind == "c" for v in (diagonal, off_diagonal)):
        raise ValueError("the symmetric reflective stencil needs real coefficients")
    return assume(ReflectiveTridiagonal(diagonal, off_diagonal, n), *properties)


@fact(hermitian, symmetric, proof="Structax.SpectralExtra.reflective_diagonalization")
def reflective_is_hermitian(a: ReflectiveTridiagonal):
    """The real reflective stencil is symmetric."""
    return ()


@factorization(
    shapes.eigen, proof="Structax.SpectralExtra.reflective_diagonalization", reference=_STRANG
)
def diagonalize_reflective(a: ReflectiveTridiagonal) -> Operator:
    """The cosine eigenvalues are c + 2b − 4b sin²(kπ/(2n))."""
    basis = cosine(a.n)
    return basis.H @ diag(_reflective_values(a)) @ basis


def _reflective_values(a):
    k = kernels.astype(kernels.arange(n=a.n), dtype=working_precision(a))
    sine = kernels.exp(1j * k * (pi / (2 * a.n))).imag
    return a.center + 2 * a.neighbor - 4 * a.neighbor * sine * sine


@factorization(
    shapes.separated,
    where=_family(ReflectiveTridiagonal),
    fallback_for=separate_with_identity,
    proof="Structax.SpectralExtra.reflective_diagonalization",
    reference=_STRANG,
)
def diagonalize_reflectives(operators: tuple[Operator, ...]) -> tuple[Operator, ...]:
    """Reflective stencils of one order and scalar identities share the cosine basis."""
    return _family_forms(operators, cosine(operators[0].shape[0]).H, _reflective_values)


@reduction(
    Apply,
    batchable=True,
    where=lambda a: isinstance(a.operand, ReflectiveTridiagonal),
    forms=lambda a: (shapes.Request(a.operand, shapes.eigen),),
    proof="Structax.SpectralExtra.reflective_diagonalization",
)
def solve_reflective(a: Inverse, forms, vector: Array):
    """Solve in cosine coordinates with the diagonal singularity check."""
    basis, middle = shapes.eigen.parts(forms[0])
    coordinates = ask(apply(basis.H, vector), columns=True)
    solution = ask(solve(middle, coordinates), columns=True)
    return ask(apply(basis, solution), columns=True)


@reduction(
    LeastSquares,
    batchable=True,
    when=hermitian,
    where=lambda a: not isinstance(a, (Diagonal, Identity)),
    forms=lambda a: (shapes.Request(a, shapes.eigen),),
    proof="Structax.SpectralExtra.least_squares_eigenbasis",
)
def least_squares_in_eigenbasis(a: Operator, forms, vector: Array, rtol, rank):
    """Solve the diagonal least-squares problem in a unitary eigenbasis."""
    if rtol is not None:
        raise Unsupported("a singular value cutoff needs the retained isometric form")
    basis, middle = shapes.eigen.parts(forms[0])
    if unitary not in properties_of(basis):
        raise Unsupported("this least-squares reduction needs a unitary eigenbasis")
    values = ask(diagonal(middle))
    keep, statuses = spectral._rank_mask(a, kernels.abs(values), rtol, rank)
    safe = kernels.where(keep, values, 1)
    inverse = kernels.where(keep, 1 / safe, 0)
    coordinates = ask(apply(basis.H, vector), columns=True)
    scaled = (inverse if coordinates.ndim == 1 else inverse[:, None]) * coordinates
    value = ask(apply(basis, scaled), columns=True)
    return guard(as_original(value, working_precision(a, vector)), *statuses)


@dataclass(frozen=True, repr=False, kw_only=True)
class DetPoly(Query):
    """The ascending coefficients of det(I + t A), through a specified degree."""

    degree: int = static()

    def result(self, properties):
        return (self.degree + 1,), working_precision(self.operator)


def det_poly(a: Operator, degree: int) -> DetPoly:
    """Return [e₀, …, e_degree] with zeros beyond the degree of det(I + t A)."""
    is_square(a)
    degree = index(degree)
    if degree < 0:
        raise ValueError("degree must be nonnegative")
    return DetPoly(operator=a, degree=degree)


def _constant_poly(a, degree):
    return kernels.concatenate(
        (
            kernels.ones((1,), dtype=working_precision(a)),
            kernels.zeros((degree,), dtype=working_precision(a)),
        )
    )


def _finish_poly(result, degree):
    if int(result.shape[0]) < degree + 1:
        result = kernels.pad(result, after=degree + 1 - int(result.shape[0]))
    return guard(result, check(kernels.all(kernels.isfinite(result))))


def _elementary(a, nodes, degree):
    # Each multiplication uses the previous coefficient at j−1, the descending update.
    count = int(nodes.shape[0])
    result = _constant_poly(a, min(count, degree))
    zero = kernels.zeros((1,), dtype=result.dtype, like=result)
    for i in range(count):
        result = result + nodes[i] * kernels.concatenate((zero, result[:-1]))
    return _finish_poly(result, degree)


@reduction(DetPoly, proof="Structax.SpectralExtra.det_poly_constant")
def det_poly_constant(a: Operator, degree: int):
    """The constant term is one, and the empty determinant is one."""
    if degree and int(a.shape[0]):
        raise Unsupported(
            "positive degrees need the operator's spectrum or characteristic polynomial"
        )
    return _constant_poly(a, degree)


@reduction(
    DetPoly,
    where=lambda a: shapes.gram_factor(a) is not None,
    proof="Structax.SpectralExtra.det_poly_gram",
)
def det_poly_thin_gram(a: Product, degree: int):
    """A thin Gram product uses the spectrum of its smaller Gram matrix."""
    v = shapes.gram_factor(a)
    # A V Vᴴ from the wide side has no smaller reverse Gram.
    b = v.H @ v if int(v.shape[1]) < int(v.shape[0]) else a
    nodes = ask(eigvals(b))
    return _elementary(a, nodes, degree)


@reduction(
    DetPoly,
    when=hermitian,
    proof="Structax.SpectralExtra.det_poly_spectrum",
)
def det_poly_hermitian(a: Operator, degree: int):
    """Multiply 1 + tλ over the Hermitian spectrum."""
    return _elementary(a, ask(eigvals(a)), degree)


@reduction(DetPoly, proof="Structax.SpectralExtra.det_poly_spectrum")
def det_poly_diagonal(a: Diagonal | Identity, degree: int):
    """Multiply the linear factors of a diagonal determinant polynomial."""
    return _elementary(a, ask(diagonal(a)), degree)


@reduction(
    DetPoly,
    forms=lambda a: (shapes.Request(a, shapes.schur),),
    proof="Structax.SpectralExtra.det_poly_similarity",
    reference="Golub & Van Loan, Matrix Computations, 4th ed., §7.5",
)
def det_poly_schur(a: Operator, forms, degree: int):
    """Multiply the linear and quadratic factors of a Schur determinant polynomial."""
    _, core = shapes.schur.parts(forms[0])
    order = int(a.shape[0])
    visible = min(degree, order)
    result = _constant_poly(a, visible)
    if not visible:
        return kernels.pad(result, after=degree)
    data = matrix_array(core, result.dtype)
    diagonal_entries = kernels.diagonal(data)
    zero = kernels.zeros((1,), dtype=result.dtype, like=result)
    if result.dtype.kind == "c" or order < 2:
        return _elementary(a, diagonal_entries, degree)
    if core.orientation in ("transpose", "adjoint"):
        data = data.T
    lower = kernels.diagonal(data[1:, :-1])
    upper = kernels.diagonal(data[:-1, 1:])
    starts = kernels.pad(kernels.ne(lower, 0), after=1)
    ends = kernels.pad(starts[:-1], before=1)
    following = kernels.pad(diagonal_entries[1:], after=1)
    linear = kernels.where(ends, 0, diagonal_entries + kernels.where(starts, following, 0))
    quadratic = kernels.where(
        starts, diagonal_entries * following - kernels.pad(lower * upper, after=1), 0
    )
    for i in range(order):
        update = linear[i] * kernels.concatenate((zero, result[:-1]))
        if visible >= 2:
            update = update + quadratic[i] * kernels.concatenate((zero, zero, result[:-2]))
        result = result + update
    return _finish_poly(result, degree)


def _convolve(a, b):
    degree = int(a.shape[0]) - 1
    visible = tuple(kernels.sum(a[: j + 1] * b[j::-1]) for j in range(degree + 1))
    return kernels.concatenate(tuple(x[None] for x in visible))


@reduction(DetPoly, proof="Structax.SpectralExtra.det_poly_blocks")
def det_poly_direct_sum(a: BlockDiagonal, degree: int):
    """Multiply the determinant polynomials of the square blocks, truncating the product."""
    result = _constant_poly(a, degree)
    for part in a.blocks:
        if part.shape[0] != part.shape[1]:
            raise Unsupported("the determinant product needs square direct-sum blocks")
        result = _convolve(result, ask(det_poly(part, degree)))
    return guard(result, check(kernels.all(kernels.isfinite(result))))


@reduction(DetPoly, proof="Structax.SpectralExtra.det_poly_blocks")
def det_poly_stack(a: Stack, degree: int):
    """Multiply the determinant polynomials of a stack of identically shaped blocks."""
    parts = kernels.map(lambda *xs: ask(det_poly(a.block(xs), degree)), a.arrays(), count=a.count)
    result = _constant_poly(a, degree)
    for i in range(a.count):
        result = _convolve(result, parts[i])
    return guard(result, check(kernels.all(kernels.isfinite(result))))


@dataclass(frozen=True, repr=False, kw_only=True)
class ShiftedSolve(Query):
    """One member of a shifted positive definite family with the same right-hand side."""

    vector: Array
    shifts: tuple[float, ...] = static()
    methods: tuple[CG, ...] = static()
    index: int = static()

    def result(self, properties):
        return self.vector.shape, working_precision(self.operator, self.vector)


@dataclass(frozen=True, repr=False, kw_only=True)
class _ShiftedBatch(Query):
    vector: Array
    shifts: tuple[float, ...] = static()
    methods: tuple[CG, ...] = static()

    def result(self, properties):
        n, count = self.operator.shape[0], len(self.shifts)
        return (
            ((n, count), working_precision(self.operator, self.vector)),
            ((count,), "index"),
            ((count,), bool),
        )


def _shifted(a, shift, method):
    coefficient = a + shift * identity(a.shape[0])
    return assume(coefficient, positive_definite) if type(method) is CG else coefficient


def shifted_solves(a: Operator, b: Array, shifts, *, method=None):
    """Build solves of (A + σI)x = b, sharing unpreconditioned CG for one vector.

    A must be Hermitian. Each shifted coefficient supplied to CG must be positive
    definite. Pass one method or a sequence with one entry per shift.
    """
    is_square(a)
    vector_shape(a, b)
    shifts = tuple(shifts)
    if any(not isinstance(v, Real) or not isfinite(v) for v in shifts):
        raise ValueError("shifts must be finite real numbers")
    shifts = tuple(map(float, shifts))
    if method is None:
        method = CG(preconditioner=None)
    methods = (method,) * len(shifts) if isinstance(method, Method) else tuple(method)
    if len(shifts) != len(methods) or any(
        m is not None and not isinstance(m, Method) for m in methods
    ):
        raise ValueError("specify one method for every shift")
    group = tuple(
        i
        for i, m in enumerate(methods)
        if type(m) is CG and m.preconditioner is None and b.ndim == 1 and int(b.shape[0])
    )

    family = {}
    if len(group) > 1:
        shared_shifts = tuple(shifts[i] for i in group)
        shared_methods = tuple(methods[i] for i in group)
        family = {
            i: ShiftedSolve(
                operator=a, vector=b, shifts=shared_shifts, methods=shared_methods, index=j
            )
            for j, i in enumerate(group)
        }
    result = []
    for i, (shift, m) in enumerate(zip(shifts, methods, strict=True)):
        if i in family:
            result.append(family[i])
            continue
        result.append(solve(_shifted(a, shift, m), b, method=m))
    return tuple(result)


def _shifted_regions(action, b, *, max_iterations, **options):
    return (RegionArgument(0, "action", ((b, b.shape),), max_iterations),)


@kernel(
    result=lambda action, b, shifts, **options: (
        ((b.shape[0], len(shifts)), b.dtype),
        ((len(shifts),), "index"),
        ((len(shifts),), bool),
        ((), "index"),
    ),
    regions=_shifted_regions,
    flops=lambda action, b, shifts, max_iterations, **options: (
        30 * b.shape[0] * len(shifts) * max_iterations
    ),
    memory=lambda action, b, shifts, **options: 12 * b.shape[0] * (len(shifts) + 1),
    kind="iteration",
)
def shifted_lanczos(action, b, *, shifts, limits, tolerances, absolute, max_iterations): ...


@reduction(
    _ShiftedBatch,
    when=hermitian,
    proof="Structax.SpectralExtra.shifted_projection",
    reference=_JEGERLEHNER,
)
def shared_shifted_lanczos(a: Operator, vector: Array, shifts, methods):
    """Use one Lanczos recurrence and a separate projected LDLᵀ solve for each shift."""
    b = as_original(vector, working_precision(a, vector))
    n = int(a.shape[0])
    budgets = tuple(10 * n if m.max_iterations is None else int(m.max_iterations) for m in methods)
    tolerances = tuple(tolerance(m, b.dtype) for m in methods)
    absolute = tuple(float(m.atol) for m in methods)
    return shifted_lanczos(
        lambda v: ask(apply(a, v)),
        b,
        shifts=shifts,
        limits=budgets,
        tolerances=tolerances,
        absolute=absolute,
        max_iterations=max(budgets),
    )


@reduction(
    ShiftedSolve,
    when=hermitian,
    proof="Structax.SpectralExtra.shifted_projection",
    reference=_JEGERLEHNER,
)
def read_shifted_lanczos(a: Operator, vector: Array, shifts, methods, index):
    """Verify each shifted residual against its own operator and tolerance."""
    x, steps, positive = ask(
        _ShiftedBatch(operator=a, vector=vector, shifts=shifts, methods=methods)
    )
    value, method = x[:, index], methods[index]
    b = as_original(vector, value.dtype)
    image = ask(apply(a, value)) + shifts[index] * value
    acceptable = (
        checks.column_norm(b - image)
        <= tolerance(method, value.dtype) * checks.column_norm(b) + method.atol
    )
    measure("iterations", steps[index])
    return guard(
        value, check(acceptable, Status.NOT_CONVERGED), check(positive[index], Status.VIOLATED)
    )


@tangent(ShiftedSolve, proof="Structax.SpectralExtra.shifted_variation")
def shifted_solve_tangent(query, value, d):
    """Solve the shifted system against db − dA x."""
    shift, method = query.shifts[query.index], query.methods[query.index]
    residual = d(lambda q: q.vector - ask(apply(q.operator, value)))
    return ask(solve(_shifted(query.operator, shift, method), residual, method=method))


@derivative(ShiftedSolve, proof="Structax.SpectralExtra.shifted_variation")
def shifted_solve_pullback(query, value, cotangent):
    """Solve the adjoint shifted system and transpose the residual variation."""
    shift, method = query.shifts[query.index], query.methods[query.index]
    adjoint = ask(solve(_shifted(query.operator.H, shift, method), cotangent, method=method))

    def scalar(a):
        return -kernels.real(kernels.sum(adjoint.conj() * ask(apply(a, value))))

    return Pullback({"vector": adjoint}, scalar)


rules = (
    cosine_isometry,
    reflective_is_hermitian,
    diagonalize_reflective,
    diagonalize_reflectives,
    solve_reflective,
    least_squares_in_eigenbasis,
    det_poly_constant,
    det_poly_thin_gram,
    det_poly_diagonal,
    det_poly_hermitian,
    det_poly_schur,
    det_poly_direct_sum,
    det_poly_stack,
    shared_shifted_lanczos,
    read_shifted_lanczos,
    shifted_solve_tangent,
    shifted_solve_pullback,
)

register_kinds()
