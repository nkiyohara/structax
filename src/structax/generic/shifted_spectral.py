"""DCT bases, shifted Krylov families and determinant polynomials."""

from math import pi

from .. import checks, kernels
from ..backends import register_kinds
from ..calculus.factorizations import separate_with_identity
from ..calculus.matrix import matrix_array
from ..calculus.spectral import rank_mask
from ..calculus.structured import identity_family, shared_basis_forms
from ..errors import Unsupported
from ..ir import ask, guard, measure, require
from ..kernels.declare import RegionArgument, kernel
from ..kernels.library import Kernels
from ..methods import iteration_tolerance
from ..operators import (
    DCT,
    Array,
    BlockDiagonal,
    Diagonal,
    Identity,
    Inverse,
    MappedDirectSum,
    Operator,
    Product,
    ReflectiveTridiagonal,
    dct,
    diag,
)
from ..planner.internal_queries import ShiftedSolveBatch
from ..properties import hermitian, symmetric, unitary
from ..queries import (
    Apply,
    DetPolynomial,
    LeastSquares,
    ShiftedSolve,
    apply,
    det_polynomial,
    diagonal,
    eigvals,
    shifted_operator,
    solve,
    working_precision,
)
from ..result import Status
from ..rules import forms as factored_forms
from ..rules.core import (
    Pullback,
    fact,
    factorization,
    properties_of,
    pullback,
    reduction,
    tangent,
)
from ..rules.forwarding import as_original

_STRANG = "G. Strang, The discrete cosine transform, SIAM Review 41 (1999), 135–147"
_JEGERLEHNER = "B. Jegerlehner, Krylov space solvers for shifted linear systems, hep-lat/9612014"


@fact(unitary, proof="Structax.SpectralExtra.cosine_isometry")
def cosine_isometric(a: DCT):
    """The normalized cosine transform preserves the inner product."""
    return ()


@fact(hermitian, symmetric, proof="Structax.SpectralExtra.reflective_diagonalization")
def reflective_is_hermitian(a: ReflectiveTridiagonal):
    """The real reflective stencil is symmetric."""
    return ()


@factorization(
    factored_forms.eigen,
    proof="Structax.SpectralExtra.reflective_diagonalization",
    reference=_STRANG,
)
def diagonalize_reflective(a: ReflectiveTridiagonal) -> Operator:
    """The cosine eigenvalues are c + 2b − 4b sin²(kπ/(2n))."""
    basis = dct(a.n)
    return basis.H @ diag(_reflective_values(a)) @ basis


def _reflective_values(a):
    k = kernels.astype(kernels.arange(n=a.n), dtype=working_precision(a))
    sine = kernels.exp(1j * k * (pi / (2 * a.n))).imag
    return a.center + 2 * a.neighbor - 4 * a.neighbor * sine * sine


@factorization(
    factored_forms.separated,
    where=identity_family(ReflectiveTridiagonal),
    fallback_for=separate_with_identity,
    proof="Structax.SpectralExtra.reflective_diagonalization",
    reference=_STRANG,
)
def diagonalize_reflectives(operators: tuple[Operator, ...]) -> tuple[Operator, ...]:
    """Reflective stencils of one order and scalar identities share the cosine basis."""
    return shared_basis_forms(operators, dct(operators[0].shape[0]).H, _reflective_values)


@reduction(
    Apply,
    batchable=True,
    where=lambda a: isinstance(a.operand, ReflectiveTridiagonal),
    forms=lambda a: (factored_forms.FormRequest(a.operand, factored_forms.eigen),),
    proof="Structax.SpectralExtra.reflective_diagonalization",
)
def solve_reflective(a: Inverse, forms, vector: Array):
    """Solve in cosine coordinates with the diagonal singularity check."""
    basis, middle = factored_forms.eigen.parts(forms[0])
    coordinates = ask(apply(basis.H, vector), per_column=True)
    solution = ask(solve(middle, coordinates), per_column=True)
    return ask(apply(basis, solution), per_column=True)


@reduction(
    LeastSquares,
    batchable=True,
    when=hermitian,
    where=lambda a: not isinstance(a, (Diagonal, Identity)),
    forms=lambda a: (factored_forms.FormRequest(a, factored_forms.eigen),),
    proof="Structax.SpectralExtra.least_squares_eigenbasis",
)
def least_squares_in_eigenbasis(a: Operator, forms, vector: Array, rtol, rank):
    """Solve the diagonal least-squares problem in a unitary eigenbasis."""
    if rtol is not None:
        raise Unsupported("a singular value cutoff needs the retained isometric form")
    basis, middle = factored_forms.eigen.parts(forms[0])
    if unitary not in properties_of(basis):
        raise Unsupported("this least-squares reduction needs a unitary eigenbasis")
    values = ask(diagonal(middle))
    keep, statuses = rank_mask(a, kernels.abs(values), rtol, rank)
    safe = kernels.where(keep, values, 1)
    inverse = kernels.where(keep, 1 / safe, 0)
    coordinates = ask(apply(basis.H, vector), per_column=True)
    scaled = (inverse if coordinates.ndim == 1 else inverse[:, None]) * coordinates
    value = ask(apply(basis, scaled), per_column=True)
    return guard(as_original(value, working_precision(a, vector)), *statuses)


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
    return guard(result, require(kernels.all(kernels.isfinite(result))))


def _elementary(a, nodes, degree):
    # Each multiplication uses the previous coefficient at j−1, the descending update.
    count = int(nodes.shape[0])
    result = _constant_poly(a, min(count, degree))
    zero = kernels.zeros((1,), dtype=result.dtype, like=result)
    for i in range(count):
        result = result + nodes[i] * kernels.concatenate((zero, result[:-1]))
    return _finish_poly(result, degree)


@reduction(DetPolynomial, proof="Structax.SpectralExtra.det_poly_constant")
def det_polynomial_constant(a: Operator, degree: int):
    """The constant term is one, and the empty determinant is one."""
    if degree and int(a.shape[0]):
        raise Unsupported(
            "positive degrees need the operator's spectrum or characteristic polynomial"
        )
    return _constant_poly(a, degree)


@reduction(
    DetPolynomial,
    where=lambda a: factored_forms.gram_factor(a) is not None,
    proof="Structax.SpectralExtra.det_poly_gram",
)
def det_polynomial_thin_gram(a: Product, degree: int):
    """A thin Gram product uses the spectrum of its smaller Gram matrix."""
    v = factored_forms.gram_factor(a)
    # A V Vᴴ from the wide side has no smaller reverse Gram.
    b = v.H @ v if int(v.shape[1]) < int(v.shape[0]) else a
    nodes = ask(eigvals(b))
    return _elementary(a, nodes, degree)


@reduction(
    DetPolynomial,
    when=hermitian,
    proof="Structax.SpectralExtra.det_poly_spectrum",
)
def det_polynomial_hermitian(a: Operator, degree: int):
    """Multiply 1 + tλ over the Hermitian spectrum."""
    return _elementary(a, ask(eigvals(a)), degree)


@reduction(DetPolynomial, proof="Structax.SpectralExtra.det_poly_spectrum")
def det_polynomial_diagonal(a: Diagonal | Identity, degree: int):
    """Multiply the linear factors of a diagonal determinant polynomial."""
    return _elementary(a, ask(diagonal(a)), degree)


@reduction(
    DetPolynomial,
    forms=lambda a: (factored_forms.FormRequest(a, factored_forms.schur),),
    proof="Structax.SpectralExtra.det_poly_similarity",
    reference="Golub & Van Loan, Matrix Computations, 4th ed., §7.5",
)
def det_polynomial_schur(a: Operator, forms, degree: int):
    """Multiply the linear and quadratic factors of a Schur determinant polynomial."""
    _, core = factored_forms.schur.parts(forms[0])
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


@reduction(DetPolynomial, proof="Structax.SpectralExtra.det_poly_blocks")
def det_polynomial_direct_sum(a: BlockDiagonal, degree: int):
    """Multiply the determinant polynomials of the square blocks, truncating the product."""
    result = _constant_poly(a, degree)
    for part in a.blocks:
        if part.shape[0] != part.shape[1]:
            raise Unsupported("the determinant product needs square direct-sum blocks")
        result = _convolve(result, ask(det_polynomial(part, degree)))
    return guard(result, require(kernels.all(kernels.isfinite(result))))


@reduction(DetPolynomial, proof="Structax.SpectralExtra.det_poly_blocks")
def det_polynomial_mapped_direct_sum(a: MappedDirectSum, degree: int):
    """Multiply the determinant polynomials of a stack of identically shaped blocks."""
    parts = kernels.map(
        lambda *xs: ask(det_polynomial(a.bind_block(xs), degree)), a.arrays(), count=a.num_blocks
    )
    result = _constant_poly(a, degree)
    for i in range(a.num_blocks):
        result = _convolve(result, parts[i])
    return guard(result, require(kernels.all(kernels.isfinite(result))))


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
    ShiftedSolveBatch,
    when=hermitian,
    guarantee="numerical",
    proof="Structax.SpectralExtra.shifted_projection",
    reference=_JEGERLEHNER,
)
def shared_shifted_lanczos(a: Operator, vector: Array, shifts, methods):
    """Use one Lanczos recurrence and a separate projected LDLᵀ solve for each shift."""
    b = as_original(vector, working_precision(a, vector))
    n = int(a.shape[0])
    budgets = tuple(10 * n if m.max_iterations is None else int(m.max_iterations) for m in methods)
    tolerances = tuple(iteration_tolerance(m, b.dtype) for m in methods)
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
    guarantee="numerical",
    proof="Structax.SpectralExtra.shifted_projection",
    reference=_JEGERLEHNER,
)
def read_shifted_lanczos(a: Operator, vector: Array, shifts, methods, index):
    """Verify each shifted residual against its own operator and tolerance."""
    x, steps, positive = ask(
        ShiftedSolveBatch(operator=a, vector=vector, shifts=shifts, methods=methods)
    )
    value, method = x[:, index], methods[index]
    b = as_original(vector, value.dtype)
    image = ask(apply(a, value)) + shifts[index] * value
    rtol = iteration_tolerance(method, value.dtype)
    acceptable = checks.within_tolerance(image, b, rtol, method.atol)
    measure("iterations", steps[index])
    return guard(
        value, require(acceptable, Status.NOT_CONVERGED), require(positive[index], Status.VIOLATED)
    )


@tangent(ShiftedSolve, guarantee="numerical", proof="Structax.SpectralExtra.shifted_variation")
def shifted_solve_tangent(query, value, d):
    """Solve the shifted system against db − dA x."""
    shift, method = query.shifts[query.index], query.methods[query.index]
    residual = d(lambda q: q.vector - ask(apply(q.operator, value)))
    return ask(solve(shifted_operator(query.operator, shift, method), residual, method=method))


@pullback(ShiftedSolve, guarantee="numerical", proof="Structax.SpectralExtra.shifted_variation")
def shifted_solve_pullback(query, value, cotangent):
    """Solve the adjoint shifted system and transpose the residual variation."""
    shift, method = query.shifts[query.index], query.methods[query.index]
    adjoint = ask(
        solve(shifted_operator(query.operator.H, shift, method), cotangent, method=method)
    )

    def scalar(a):
        return -kernels.real(kernels.sum(adjoint.conj() * ask(apply(a, value))))

    return Pullback({"vector": adjoint}, scalar)


rules = (
    cosine_isometric,
    reflective_is_hermitian,
    diagonalize_reflective,
    diagonalize_reflectives,
    solve_reflective,
    least_squares_in_eigenbasis,
    det_polynomial_constant,
    det_polynomial_thin_gram,
    det_polynomial_diagonal,
    det_polynomial_hermitian,
    det_polynomial_schur,
    det_polynomial_direct_sum,
    det_polynomial_mapped_direct_sum,
    shared_shifted_lanczos,
    read_shifted_lanczos,
    shifted_solve_tangent,
    shifted_solve_pullback,
)

register_kinds()


KERNELS = Kernels(
    shifted_lanczos,
)
