"""Scalar matrix functions, Schur–Parlett evaluation and Krylov queries."""

from collections.abc import Callable
from dataclasses import KW_ONLY, dataclass, replace
from math import factorial, isfinite, prod
from math import log as scalar_log
from numbers import Real
from typing import Any

from . import kernels
from .answers import Status
from .backends import register_kinds, working_dtype
from .checks import tolerance as roundoff
from .errors import Unsupported
from .fields import static
from .ir import ask, check, guard, hold, measure, verify
from .kernels.declare import RegionArgument, kernel
from .methods import SLQ, Method, tolerance
from .operators import Applied, Dense, MatrixFunction, Operator, Triangular, diag, orthonormal
from .properties import (
    Property,
    hermitian,
    invertible,
    normal,
    positive_definite,
    positive_semidefinite,
    unitary,
)
from .queries import (
    Apply,
    Diag,
    Quad,
    Query,
    Trace,
    _square,
    _vector_shape,
    apply,
    diagonal,
    working_precision,
)
from .rules import derivatives, shapes, tangents
from .rules.closure import as_original
from .rules.core import Pullback, derivative, fact, factorization, properties_of, reduction, tangent
from .rules.named import _mean, sign_probes
from .spectral_decompositions import _register_krylov_kernel

Array = Any
DALECKII_KREIN = "Ju. L. Daleckii and S. G. Krein, 1965; Higham, Functions of Matrices, §3.2"
SCHUR_PARLETT = "P. I. Davies and N. J. Higham, SIAM J. Matrix Anal. Appl. 25 (2003), 464–485"
FRECHET = f"{DALECKII_KREIN}; N. J. Higham, Functions of Matrices, 2008, §3.1"
QUADRATURE = "S. Ubaru, J. Chen and Y. Saad, SIAM J. Matrix Anal. Appl. 38 (2017), 1075–1099"
KRYLOV = "Y. Saad, SIAM J. Numer. Anal. 29 (1992), 209–228; Higham, Functions of Matrices, §13"

_DOMAINS = ("complex", "positive", "nonnegative", "nonzero", "unit_disk")
_TAYLOR_TAIL = 12
_LOG_TWO = scalar_log(2)


@dataclass(frozen=True, eq=False)
class _ScalarFunction(MatrixFunction):
    _: KW_ONLY
    fn: Callable
    derivative: Callable | None
    declared_domain: str | Callable
    taylor: Callable | None
    reference: str | None

    def __post_init__(self):
        if not isinstance(self.name, str) or not self.name:
            raise ValueError("a scalar function needs a nonempty string name")
        if self.name in ("sqrt", "exp", "log", "power"):
            raise ValueError(f"{self.name!r} is already a built-in matrix function")
        if not callable(self.fn):
            raise TypeError("fn must be callable")
        if any(f is not None and not callable(f) for f in (self.derivative, self.taylor)):
            raise TypeError("derivative and taylor must be callable")
        if not callable(self.declared_domain) and self.declared_domain not in _DOMAINS:
            raise ValueError(f"unknown scalar function domain {self.declared_domain!r}")
        # The expression stores this descriptor as static pytree data.
        hash(self)

    @property
    def domain(self):
        return self.declared_domain

    def scalar(self, values):
        return self.fn(values)

    def slope(self, values):
        if self.derivative is not None:
            return self.derivative(values)
        if self.taylor is not None:
            return self.taylor(values, 1)
        # Distinct nodes require only values. A repeated node requires its slope.
        return kernels.ones(values.shape, dtype=values.dtype, like=values) * float("nan")


def scalar_function(name, fn, *, derivative=None, domain="all", reference=None, taylor=None):
    """Define a scalar function whose call on an operator constructs f(A).

    Write callbacks with Structax kernels. They act elementwise and should commute
    with conjugation. A domain predicate takes spectral nodes and returns a boolean
    array. The optional Taylor callback takes (center, order) and gives f⁽ᵏ⁾/k!.
    Supply it for analytic evaluation on clusters and defective matrices.
    """
    return _ScalarFunction(
        name,
        fn=fn,
        derivative=derivative,
        declared_domain="complex" if domain == "all" else domain,
        taylor=taylor,
        reference=reference,
    )


def _sin(x):
    if x.dtype.kind != "c":
        return kernels.imag(kernels.exp(1j * x))
    real, imaginary = kernels.real(x), kernels.imag(x)
    return _sin(real) * _cosh(imaginary) + 1j * (kernels.cos(real) * _sinh(imaginary))


def _sinh(x):
    small = kernels.abs(x) <= 0.5
    z = kernels.where(small, x, 0)
    square = z * z
    series = 1 / factorial(15)
    for degree in range(13, 0, -2):
        series = 1 / factorial(degree) + square * series
    return kernels.where(small, z * series, kernels.exp(x - _LOG_TWO) - kernels.exp(-x - _LOG_TWO))


def _cosh(x):
    return kernels.exp(x - _LOG_TWO) + kernels.exp(-x - _LOG_TWO)


def _tanh(x):
    sign = kernels.where(kernels.real(x) >= 0, 1, -1)
    decaying = kernels.exp(-2 * sign * x)
    small = kernels.abs(x) <= 0.5
    z = kernels.where(small, x, 0)
    return kernels.where(small, _sinh(z) / _cosh(z), sign * (1 - decaying) / (1 + decaying))


def _factorial_inverse(order):
    # Converting a huge Python integer to float can overflow before division.
    return 1 / factorial(order) if order < 171 else 0.0


def _tanh_coefficient(center, order):
    coefficients = [_tanh(center)]
    for k in range(order):
        # y' = 1 − y².
        convolution = sum(coefficients[j] * coefficients[k - j] for j in range(k + 1))
        coefficients.append((int(k == 0) - convolution) / (k + 1))
    return coefficients[-1]


sin = scalar_function(
    "sin",
    _sin,
    derivative=kernels.cos,
    taylor=lambda x, k: (
        (_sin if k % 2 == 0 else kernels.cos)(x) * ((-1) ** (k // 2) * _factorial_inverse(k))
    ),
)
cos = scalar_function(
    "cos",
    kernels.cos,
    derivative=lambda x: -_sin(x),
    taylor=lambda x, k: (
        (kernels.cos if k % 2 == 0 else _sin)(x) * ((-1) ** ((k + 1) // 2) * _factorial_inverse(k))
    ),
)
sinh = scalar_function(
    "sinh",
    _sinh,
    derivative=_cosh,
    taylor=lambda x, k: (_cosh if k % 2 else _sinh)(x) * _factorial_inverse(k),
)
cosh = scalar_function(
    "cosh",
    _cosh,
    derivative=_sinh,
    taylor=lambda x, k: (_sinh if k % 2 else _cosh)(x) * _factorial_inverse(k),
)
tanh = scalar_function(
    "tanh",
    _tanh,
    derivative=lambda x: 1 - _tanh(x) * _tanh(x),
    taylor=_tanh_coefficient,
    domain=lambda x: kernels.abs(_cosh(x)) > roundoff(1, x.dtype),
)
inv_sqrt = scalar_function(
    "inv_sqrt",
    lambda x: 1 / kernels.sqrt(x),
    derivative=lambda x: -0.5 / (x * kernels.sqrt(x)),
    domain="positive",
)


def _domain(function):
    if function.name == "power" and function.exponent < 0 and function.domain == "complex":
        return "nonzero"
    return function.domain


def _map_nodes(a, nodes, *, schur=False):
    domain = _domain(a.function)
    finite = kernels.isfinite(nodes)
    real = kernels.real(nodes)
    if domain in ("positive", "nonnegative"):
        imaginary = kernels.abs(kernels.imag(nodes))
        # A complex Schur factor may round a real root off the real axis.
        threshold = roundoff(a.shape[0], nodes.dtype) * kernels.abs(nodes) if schur else 0
        allowed = (imaginary <= threshold) & (real > 0 if domain == "positive" else real >= 0)
        nodes = real
    elif domain == "nonzero":
        allowed = kernels.ne(nodes, 0)
    elif domain == "unit_disk":
        allowed = kernels.abs(nodes) < 1
    elif callable(domain):
        allowed = domain(kernels.where(finite, nodes, 1))
    else:
        allowed = finite
    safe = kernels.where(finite & allowed, nodes, 1)
    if a.function.name == "sqrt":
        # Sample differentiates this factor. Fixed zero modes contribute zero.
        nonzero = kernels.ne(safe, 0)
        mapped = kernels.where(nonzero, a.function.scalar(kernels.where(nonzero, safe, 1)), 0)
    else:
        mapped = a.function.scalar(safe)
    return safe, mapped, kernels.where(finite, allowed, True), finite & kernels.isfinite(mapped)


def _spectrum(a, nodes, *, ritz=False, schur=False):
    """Map spectral nodes with the status of the scalar domain check."""
    safe, mapped, allowed, finite = _map_nodes(a, nodes, schur=schur)
    domain = _domain(a.function)
    defined = kernels.all(allowed)
    premise = (
        {
            "positive": positive_definite,
            "nonnegative": positive_semidefinite,
            "nonzero": invertible,
        }.get(domain)
        if isinstance(domain, str)
        else None
    )
    if premise is not None and not ritz and not schur:
        status = verify(premise, a.operand, defined)
    else:
        status = check(defined, Status.UNRESOLVED if ritz else Status.VIOLATED)
    return safe, guard(mapped, status, check(kernels.all(finite)))


def _eigen_request(a):
    return (shapes.Request(a.operand, shapes.eigen),)


def _spectral_parts(a, form):
    basis, middle = shapes.eigen.parts(form)
    if unitary not in properties_of(basis):
        raise Unsupported("a matrix function needs a unitary eigenbasis")
    values = ask(diagonal(middle))
    values, mapped = _spectrum(a, values)
    operand = a.operand
    if hermitian in properties_of(operand) and isinstance(operand, Dense) and int(operand.shape[0]):
        stored = operand.matrix
        finite = kernels.isfinite(stored)
        scale = kernels.max(kernels.where(finite, kernels.abs(stored), 0))
        error = kernels.abs(stored - kernels.conj(stored).T)
        matches = error <= roundoff(operand.shape[0], stored.dtype) * scale
        status = verify(
            hermitian, operand, kernels.all(kernels.where(finite & finite.T, matches, True))
        )
        mapped = guard(mapped, status, check(kernels.all(finite)))
    return basis, values, mapped


@factorization(
    shapes.eigen,
    forms=_eigen_request,
    proof="Structax.Functions.of_eigen",
    reference="N. J. Higham, Functions of Matrices, 2008",
)
def scalar_function_of_eigen(a: Applied, forms: Any) -> Operator:
    """Apply the scalar function in the operand's unitary eigenbasis."""
    basis, values, mapped = _spectral_parts(a, forms[0])
    if a.function.name == "sqrt":
        # A sample's fixed zero modes have zero derivative.
        nonzero = kernels.ne(values, 0)
        safe = a.function.scalar(kernels.where(nonzero, values, 1))
        mapped = guard(kernels.where(nonzero, safe, 0), *mapped.guards)
    return basis @ diag(mapped) @ basis.H


def _exact_function_query(q):
    return (
        q.method is None
        and isinstance(q.operator, Applied)
        and isinstance(q, (Apply, Diag, Trace, Quad))
    )


@reduction(
    Query,
    where=_exact_function_query,
    forms=_eigen_request,
    proof="Structax.Functions.of_eigen",
    reference="N. J. Higham, Functions of Matrices, 2008",
)
def matrix_function_eigen(query: Query, forms: Any) -> Array:
    """Answer in the operand's unitary eigenbasis."""
    a = query.operator
    basis, _, mapped = _spectral_parts(a, forms[0])
    if isinstance(query, Trace):
        value = kernels.sum(mapped)
    elif isinstance(query, (Apply, Quad)):
        coordinates = _on_basis(basis.H, query.vector)
        image = diag(mapped).matvec(coordinates)
        value = (
            _on_basis(basis, image)
            if isinstance(query, Apply)
            else kernels.sum(kernels.conj(coordinates) * image, axis=0)
        )
    else:
        value = ask(diagonal(basis @ diag(mapped) @ basis.H, query.offset))
    return _function_result(query, value)


def _function_result(query, value):
    value = as_original(value, query.result(frozenset())[1])
    finite = kernels.isfinite(value)
    per_column = isinstance(query, (Apply, Quad)) and query.vector.ndim == 2
    if isinstance(query, Apply) and per_column:
        finite = kernels.all(finite, axis=0)
    return guard(value, check(finite if per_column else kernels.all(finite), per_column=per_column))


def _stored(a):
    return (shapes.Request(a, shapes.dense),)


def _complex_schur(entries):
    dtype = working_dtype(entries.dtype, "complex")
    core, basis, status = kernels.schur(kernels.astype(entries, dtype=dtype))
    return guard(core, status), guard(basis, status)


@factorization(
    shapes.eigen,
    when=normal,
    where=lambda a: hermitian not in properties_of(a),
    forms=_stored,
    verifies=(normal,),
    proof="Structax.Functions.normal_schur",
    reference="N. J. Higham, Functions of Matrices, 2008",
)
def normal_schur_eigen(a: Operator, forms: Any) -> Operator:
    """A triangular normal matrix is diagonal, so a complex Schur form is an eigenform."""
    (stored,) = forms
    core, basis = _complex_schur(stored.oriented(stored.matrix))
    n = int(a.shape[0])
    values = kernels.diagonal(core)
    if n:
        magnitude = kernels.max(kernels.abs(core))
        finite = kernels.all(kernels.isfinite(core))
        diagonal_core = kernels.all(
            kernels.abs(kernels.triu(core, k=1)) <= roundoff(n, core.dtype) * magnitude
        )
        values = guard(values, verify(normal, a, kernels.where(finite, diagonal_core, True)))
    q = orthonormal(basis)
    return q @ diag(values) @ q.H


def _schur_request(a):
    return (shapes.Request(a.operand, shapes.schur),)


def _schur_parts(form):
    basis, core = shapes.schur.parts(form)
    if isinstance(core, Triangular):
        entries = core.entries()
        lower = core.lower != (core.orientation in ("adjoint", "transpose"))
        return (
            kernels.flip(entries, axis=(0, 1)) if lower else entries,
            basis,
            lower,
        )
    entries, rotation = _complex_schur(core.oriented(core.matrix))
    return entries, basis @ orthonormal(rotation), False


def _length(x):
    scale = kernels.max(kernels.abs(x))
    scaled = kernels.abs(x) / kernels.where(scale > 0, scale, 1)
    return scale * kernels.sqrt(kernels.sum(scaled * scaled))


def _columns(x):
    return x[:, None] if x.ndim == 1 else x


def _on_basis(basis, x):
    return ask(apply(basis, x), columns=True)


def _cluster_labels(function, values):
    """Connected components of close Schur roots, labeled by first occurrence."""
    n = int(values.shape[0])
    grid = kernels.arange(n=n)
    x, y = values[:, None], values[None, :]
    magnitude_x, magnitude_y = kernels.abs(x), kernels.abs(y)
    local = -kernels.maximum(-magnitude_x, -magnitude_y)
    domain = _domain(function)
    if domain == "complex" and function.name != "power":
        local = 1
    elif function is tanh:
        distance = kernels.abs(_cosh(values))
        distance = -kernels.maximum(-distance, -1)
        local = -kernels.maximum(-distance[:, None], -distance[None, :])
    gap = kernels.abs(x - y)
    # Leave room for the within-block series to converge after transitive clustering.
    near = gap <= (0.0625 / max(n, 1)) * local
    if (
        isinstance(function, _ScalarFunction)
        and function.taylor is None
        and function is not inv_sqrt
    ):
        near = kernels.eq(gap, 0)
    for k in range(n):
        near = kernels.where(near, True, near[:, k, None] & near[k, None, :])
    return -kernels.max(kernels.where(near, -grid[None, :], -n), axis=1)


def _replace_pair(x, k, pair, *, axis):
    x = x if axis == 0 else x.T
    x = kernels.concatenate((x[:k], pair if axis == 0 else pair.T, x[k + 2 :]), axis=0)
    return x if axis == 0 else x.T


def _reorder(core, labels):
    """Put related roots in adjacent Schur positions using unitary adjacent exchanges."""
    n = int(core.shape[0])
    rotation = kernels.eye(n=n, dtype=core.dtype)
    order = [labels[k] for k in range(n)]
    columns = kernels.arange(n=n)
    for end in range(n - 1, 0, -1):
        for k in range(end):
            swap = order[k] > order[k + 1]
            difference = core[k + 1, k + 1] - core[k, k]
            entry = core[k, k + 1]
            scale = kernels.maximum(kernels.abs(entry), kernels.abs(difference))
            safe = kernels.where(scale > 0, scale, 1)
            x, y = entry / safe, difference / safe
            norm = kernels.sqrt(kernels.abs(x) * kernels.abs(x) + kernels.abs(y) * kernels.abs(y))
            norm = kernels.where(norm > 0, norm, 1)
            x = kernels.where(swap, x / norm, 1)
            y = kernels.where(swap, y / norm, 0)
            # The first new vector is the eigenvector for the second root.
            u = kernels.concatenate((x[None], y[None]), axis=0)
            v = kernels.concatenate((-kernels.conj(y)[None], kernels.conj(x)[None]), axis=0)
            pair = kernels.concatenate((u[:, None], v[:, None]), axis=1)
            core = _replace_pair(core, k, core[:, k : k + 2] @ pair, axis=1)
            rows = pair.conj().T @ core[k : k + 2]
            rows = kernels.where(columns[None, :] >= k + kernels.arange(n=2)[:, None], rows, 0)
            core = _replace_pair(core, k, rows, axis=0)
            rotation = _replace_pair(rotation, k, rotation[:, k : k + 2] @ pair, axis=1)
            order[k], order[k + 1] = (
                kernels.where(swap, order[k + 1], order[k]),
                kernels.where(swap, order[k], order[k + 1]),
            )
    return core, rotation, kernels.concatenate(tuple(i[None] for i in order))


def _coefficient(function, center, k):
    if k == 0:
        return function.scalar(center)
    if k == 1:
        return function.slope(center)
    if isinstance(function, _ScalarFunction) and function.taylor is not None:
        return function.taylor(center, k)
    if function.name == "exp":
        return kernels.exp(center) * _factorial_inverse(k)
    if function.name == "log":
        return ((-1) ** (k - 1) / k) * kernels.power(center, exponent=-k)
    if function.name in ("sqrt", "power") and not isinstance(function, _ScalarFunction):
        exponent = 0.5 if function.name == "sqrt" else function.exponent
    elif function is inv_sqrt:
        exponent = -0.5
    else:
        return kernels.ones(center.shape, dtype=center.dtype, like=center) * float("nan")
    scale = 1.0
    for j in range(k):
        scale *= (exponent - j) / (j + 1)
    if scale == 0:
        return kernels.zeros(center.shape, dtype=center.dtype, like=center)
    return scale * kernels.power(center, exponent=exponent - k)


def _taylor_table(function, values, labels):
    """Newton divided differences within blocks, with a confluent Taylor expansion."""
    n = int(values.shape[0])
    same = kernels.eq(labels[:, None], labels[None, :])
    weights = kernels.where(same, 1, 0)
    centers = kernels.sum(kernels.where(same, values[None, :], 0), axis=1)
    centers = centers / kernels.sum(weights, axis=1)
    has_taylor = not isinstance(function, _ScalarFunction) or function.taylor is not None
    tail = _TAYLOR_TAIL if has_taylor or function is inv_sqrt else 0
    coeff = [_coefficient(function, centers, k) for k in range(1, n + tail)]
    one = kernels.ones(values.shape, dtype=values.dtype, like=values)
    homogeneous = [one]
    for j in range(tail):
        homogeneous.append(homogeneous[-1] * (values - centers))
    for k in range(1, n):
        length = n - k
        shift = values[k:] - centers[:length]
        current = [one[:length]]
        for j in range(1, tail + 1):
            current.append(homogeneous[j][:length] + shift * current[-1])
        homogeneous = current
        terms = [coeff[k - 1][:length]]
        for j in range(1, tail + 1):
            power = current[j]
            terms.append(kernels.where(kernels.ne(power, 0), coeff[k + j - 1][:length] * power, 0))
        yield sum(terms[1:], terms[0])


def _atomic_blocks(a, core, values, mapped, labels):
    """Evaluate the clustered triangular blocks by Newton interpolation."""
    n = int(values.shape[0])
    same = kernels.eq(labels[:, None], labels[None, :])
    block = kernels.where(same, core, 0)
    identity = kernels.eye(n=n, dtype=core.dtype)
    diagonal_map = identity * mapped
    result = diagonal_map
    product = identity
    for k, coefficients in enumerate(_taylor_table(a.function, values, labels), start=1):
        # The kth row Newton product vanishes in blocks of size ≤ k.
        nodes = kernels.pad(values[k - 1 :], after=k - 1)
        products = product @ block - nodes[:, None] * product
        rows = kernels.arange(n=n)
        valid = kernels.pad(kernels.eq(labels[:-k], labels[k:]), after=k)
        product = kernels.where(valid[:, None] & (rows[:, None] + k <= rows[None, :]), products, 0)
        weights = kernels.pad(coefficients, after=k)
        result += kernels.where(kernels.ne(product, 0), product * weights[:, None], 0)
    return result


def _parlett(core, atomic, labels):
    """Fill off-diagonal blocks by triangular substitution in their Sylvester equations."""
    n = int(core.shape[0])
    roots = kernels.diagonal(core)
    mapped = kernels.diagonal(atomic)
    indices = kernels.arange(n=n)
    result = atomic
    # The distance from the diagonal orders every dependency in the substitution.
    for gap in range(1, n):
        length = n - gap
        rows, cols = indices[:length], indices[gap:]
        separate = kernels.ne(labels[:length], labels[gap:])
        difference = kernels.where(separate, roots[:length] - roots[gap:], 1)
        between = (rows[:, None] < indices[None, :]) & (indices[None, :] < cols[:, None])
        products = result[:length, :] * core.T[gap:, :] - core[:length, :] * result.T[gap:, :]
        correction = kernels.sum(kernels.where(between, products, 0), axis=1)
        direct = kernels.diagonal(core[:length, gap:]) * (mapped[:length] - mapped[gap:])
        update = kernels.where(separate, (direct + correction) / difference, 0)
        flat = kernels.scatter_add(update, rows * n + cols, n=n * n)
        result += kernels.reshape(flat, shape=core.shape)
    return result


@reduction(
    Query,
    where=lambda q: _exact_function_query(q) and normal not in properties_of(q.operator.operand),
    forms=_schur_request,
    proof="Structax.Functions.schur_parlett",
    reference=SCHUR_PARLETT,
)
def matrix_function_schur(query: Query, forms: Any) -> Array:
    """Evaluate f(A) in complex triangular Schur form."""
    a = query.operator
    core, basis, reverse = _schur_parts(forms[0])
    values, mapped = _spectrum(a, kernels.diagonal(core), schur=True)
    if int(a.shape[0]):
        labels = _cluster_labels(a.function, values)
        core, rotation, labels = _reorder(core, labels)
        values, mapped = _spectrum(a, kernels.diagonal(core), schur=True)
        atomic = _atomic_blocks(a, core, values, mapped, labels)
        matrix = _parlett(core, atomic, labels)
        matrix = guard(matrix, check(kernels.all(kernels.isfinite(matrix))))
        if reverse:
            rotation = kernels.flip(rotation, axis=0)
        basis = basis @ orthonormal(rotation)
    else:
        labels = kernels.arange(n=0)
        matrix = core
    hold("nodes", values)
    hold("values", mapped)
    hold("labels", labels)
    if isinstance(query, Trace):
        value = kernels.sum(mapped)
        if _domain(a.function) == "nonnegative" or (
            isinstance(a.function, _ScalarFunction) and a.function.taylor is None
        ):
            value = guard(value, *matrix.guards)
    elif isinstance(query, (Apply, Quad)):
        vector = _on_basis(basis.H, query.vector)
        image = matrix @ vector
        if isinstance(query, Apply):
            value = _on_basis(basis, image)
        else:
            value = kernels.sum(kernels.conj(vector) * image, axis=0)
    else:
        value = ask(diagonal(basis @ Triangular(matrix, lower=False) @ basis.H, query.offset))
    return _function_result(query, value)


def _apply_where(q):
    return isinstance(q.operator, Applied)


def _function_basis(a):
    base, functions = derivatives._function_chain(a)
    parts = shapes.eigen.parts(base)
    if parts is None or unitary not in properties_of(parts[0]):
        return None
    first, *rest = functions
    current = first(base)
    basis, values, mapped = _spectral_parts(current, base)
    stages = [(first, values, mapped)]
    for function in rest:
        current = function(current)
        values, mapped = _spectrum(current, mapped)
        stages.append((function, values, mapped))
    return base, basis, stages


def _divided_difference(function, values, mapped, node, image):
    gap = values - node
    nonzero = kernels.ne(gap, 0)
    quotient = (mapped - image) / kernels.where(nonzero, gap, 1)
    if function is sin:
        # For nearby nodes, use the average endpoint cosine times tan(h)/h,
        # where h is half the gap. This also gives the slope at a repeated node.
        close = kernels.abs(gap) <= 1
        half_gap = kernels.where(close, gap * 0.5, 0)
        distinct = kernels.ne(half_gap, 0)
        denominator = kernels.where(distinct, half_gap, 1) * kernels.cos(half_gap)
        factor = kernels.where(distinct, _sin(half_gap) / denominator, 1)
        cosine = kernels.cos(values) * 0.5 + kernels.cos(node) * 0.5
        return kernels.where(close, cosine * factor, quotient)
    midpoint = values * 0.5 + node * 0.5
    slope = function.slope(midpoint)
    # The midpoint slope has second-order error for neighbouring unequal nodes.
    # Use it only when the omitted term is at the level of rounding.
    scale = -kernels.maximum(-kernels.abs(values), -kernels.abs(node))
    if _domain(function) == "complex":
        scale = kernels.maximum(scale, 1)
    close = kernels.abs(gap) <= roundoff(1, values.dtype) ** 0.5 * scale
    close = kernels.where(kernels.isfinite(slope), close, False)
    return kernels.where(nonzero & kernels.eq(close, False), quotient, slope)


def _normal_action(varied, vector, parts):
    base, basis, stages = parts
    variable, _ = derivatives._function_chain(varied)
    return derivatives.projected_variation(
        base, variable, basis, stages, vector, _divided_difference
    )


def _hermite(a, values, mapped, labels):
    """A polynomial matching f and its required derivatives on two copies of the spectrum."""
    n = int(values.shape[0])
    if not n:
        return values, []
    doubled = kernels.concatenate((values[:, None], values[:, None]), axis=1)
    values = kernels.reshape(doubled, shape=(2 * n,))
    pairs = kernels.concatenate((labels[:, None], labels[:, None]), axis=1)
    labels = kernels.reshape(pairs, shape=values.shape)
    doubled = kernels.concatenate((mapped[:, None], mapped[:, None]), axis=1)
    row = kernels.reshape(doubled, shape=values.shape)
    coefficients = [row[0]]
    for k, inside in enumerate(_taylor_table(a.function, values, labels), start=1):
        separated = kernels.ne(labels[k:], labels[:-k])
        gap = kernels.where(separated, values[k:] - values[:-k], 1)
        outside = (row[1:] - row[:-1]) / gap
        row = kernels.where(separated, outside, inside)
        coefficients.append(row[0])
    return values, coefficients


def _polynomial_action(a, vector, nodes, coefficients):
    """Newton evaluation on an operator. Its variation is the upper-right block on [A,E;0,A]."""
    if not coefficients:
        return vector * 0
    # Real results can use complex coefficients internally for conjugate pairs.
    result = coefficients[-1] * vector
    for k in range(len(coefficients) - 2, -1, -1):
        result = ask(apply(a, result), columns=True) - nodes[k] * result + coefficients[k] * vector
    return guard(result, check(kernels.all(kernels.isfinite(result))))


def _frechet_data(a, held):
    if "nodes" in held:
        return "schur", _hermite(a, held["nodes"], held["values"], held["labels"])
    parts = _function_basis(a)
    if parts is not None:
        return "normal", parts
    if shapes.schur.parts(a.operand) is None:
        raise Unsupported("a matrix-function derivative needs its saved eigen or Schur form")
    core, _, _ = _schur_parts(a.operand)
    values, _ = _spectrum(a, kernels.diagonal(core), schur=True)
    if int(values.shape[0]):
        core, _, labels = _reorder(core, _cluster_labels(a.function, values))
        values, mapped = _spectrum(a, kernels.diagonal(core), schur=True)
    else:
        mapped = values
        labels = kernels.arange(n=0)
    return "schur", _hermite(a, values, mapped, labels)


def _linearization(a, b, varied, rhs, mode, data):
    if mode == "schur":
        return _polynomial_action(varied.operand, rhs, *data)
    return _fixed_action(a, rhs, mode, data) + _normal_action(varied, b, data)


@tangent(
    Apply,
    where=_apply_where,
    proof="Structax.Derivatives.function",
    reference=FRECHET,
)
def matrix_function_tangent(query: Apply, value: Array, d: Any, *, held) -> Array:
    """Apply the Fréchet derivative, with the spectral data held fixed."""
    if query.method is not None:
        raise Unsupported("matrix-function action derivatives need the exact method")
    a, b = query.operator, query.vector
    mode, data = _frechet_data(a, held)

    def action(q):
        return as_original(_linearization(a, b, q.operator, q.vector, mode, data), value.dtype)

    return d(action)


@derivative(
    Apply,
    where=_apply_where,
    proof="Structax.Derivatives.function",
    reference=FRECHET,
)
def matrix_function_pullback(query: Apply, value: Array, cotangent: Array, *, held) -> Pullback:
    """Transpose the Fréchet action with the spectral data held fixed."""
    if query.method is not None:
        raise Unsupported("matrix-function action derivatives need the exact method")
    a, b = query.operator, query.vector
    mode, data = _frechet_data(a, held)
    adjoint = _fixed_action(a, cotangent, mode, data, adjoint=True)

    def scalar(operator):
        action = _linearization(a, b, operator, b, mode, data)
        action = as_original(action, value.dtype)
        return kernels.real(kernels.sum(kernels.conj(cotangent) * action))

    return Pullback({"vector": as_original(adjoint, b.dtype)}, scalar)


def _fixed_action(a, vector, mode, data, *, adjoint=False):
    if mode == "normal":
        _, basis, stages = data
        mapped = stages[-1][2]
        weights = kernels.conj(mapped) if adjoint else mapped
        coordinates = _on_basis(basis.H, vector)
        return _on_basis(basis, diag(weights).matvec(coordinates))
    nodes, coefficients = data
    coefficient = a.operand
    if adjoint:
        coefficient = coefficient.H
        nodes = kernels.conj(nodes)
        coefficients = [kernels.conj(c) for c in coefficients]
    return _polynomial_action(coefficient, vector, nodes, coefficients)


def _function_diagonal(query, varied, mode, data):
    a = query.operator
    n = int(a.shape[0])
    row, col, length = query.span() if isinstance(query, Diag) else (0, 0, n)
    if not int(length):
        return kernels.zeros((0,), dtype=diagonal(a).result(frozenset())[1])

    def entry(i):
        column = kernels.one_hot(i + col, n=n, dtype=diagonal(a).result(frozenset())[1])
        if mode == "normal":
            image = _normal_action(varied, column, data)
        else:
            image = _polynomial_action(varied.operand, column, *data)
        return kernels.gather(image, i + row)

    return kernels.map(entry, kernels.arange(n=length), count=length)


def _entry_function_tangent(query, value, d, *, held):
    """Take the requested entry contraction of the Fréchet derivative."""
    if isinstance(query, Diag) and not int(value.shape[0]):
        return kernels.zeros(value.shape, dtype=value.dtype, like=value)
    a = query.operator
    mode, data = _frechet_data(a, held)

    def variation(q):
        if isinstance(query, Quad):
            b = query.vector
            image = _linearization(a, b, q.operator, q.vector, mode, data)
            result = kernels.sum(kernels.conj(b) * image, axis=0)
            result += kernels.sum(kernels.conj(q.vector) * _fixed_action(a, b, mode, data), axis=0)
        else:
            result = _function_diagonal(query, q.operator, mode, data)
            if isinstance(query, Trace):
                result = kernels.sum(result)
        return as_original(result, value.dtype)

    return d(variation)


def _entry_function_pullback(query, value, cotangent, *, held):
    """Transpose the requested entry contraction of the Fréchet derivative."""
    if isinstance(query, Diag) and not int(value.shape[0]):
        return Pullback({}, lambda _: kernels.real(kernels.sum(cotangent)))
    a = query.operator
    mode, data = _frechet_data(a, held)
    arguments = {}
    if isinstance(query, Quad):
        b = query.vector
        image = _fixed_action(a, b, mode, data)
        adjoint = _fixed_action(a, b, mode, data, adjoint=True)
        response = kernels.conj(cotangent) * image + cotangent * adjoint
        arguments["vector"] = as_original(response, b.dtype)

    def scalar(operator):
        if isinstance(query, Quad):
            image = _linearization(a, b, operator, b, mode, data)
            result = kernels.sum(kernels.conj(b) * image, axis=0)
        else:
            result = _function_diagonal(query, operator, mode, data)
            if isinstance(query, Trace):
                result = kernels.sum(result)
        result = as_original(result, value.dtype)
        return kernels.real(kernels.sum(kernels.conj(cotangent) * result))

    return Pullback(arguments, scalar)


def _query_differentials():
    for query, forward, reverse in _ordinary_differentials:
        for rule, decorator, body in (
            (forward, tangent, _entry_function_tangent),
            (reverse, derivative, _entry_function_pullback),
        ):
            exact = decorator(
                query,
                specializes=rule,
                where=_exact_function_query,
                proof="Structax.Functions.frechet_block",
                reference=FRECHET,
            )(body)
            yield replace(exact, name="matrix_function_" + rule.name)


_lanczos_domain = Property("Hermitian operand on the scalar function's spectral domain")


@fact(
    _lanczos_domain,
    when=hermitian,
    where=lambda a: _domain(a.function) not in ("positive", "nonnegative", "nonzero"),
    proof="Structax.Functions.lanczos_hermitian_domain",
)
def lanczos_hermitian_domain(a: Applied):
    """Lanczos builds a Hermitian compression of its operand."""
    return (a.operand,)


@fact(
    _lanczos_domain,
    when=positive_definite,
    where=lambda a: _domain(a.function) == "positive",
    proof="Structax.Functions.lanczos_positive_domain",
)
def lanczos_positive_domain(a: Applied):
    """A compression of a positive definite operand has positive eigenvalues."""
    return (a.operand,)


@fact(
    _lanczos_domain,
    when=positive_semidefinite,
    where=lambda a: _domain(a.function) == "nonnegative",
    proof="Structax.Functions.lanczos_nonnegative_domain",
)
def lanczos_nonnegative_domain(a: Applied):
    """A compression of a positive semidefinite operand has nonnegative eigenvalues."""
    return (a.operand,)


@fact(
    _lanczos_domain,
    when=(hermitian, invertible),
    where=lambda a: _domain(a.function) == "nonzero",
    proof="Structax.Functions.lanczos_nonzero_domain",
)
def lanczos_nonzero_domain(a: Applied):
    """The spectrum of a Hermitian invertible operand is real and nonzero."""
    return (a.operand,)


@reduction(
    Trace,
    when=_lanczos_domain,
    method=SLQ,
    proof="Structax.Functions.slq_trace",
    reference=QUADRATURE,
)
def trace_function_slq(a: Applied, method: SLQ, key: Array) -> Array:
    """Estimate tr f(A) by Gauss quadrature of independent sign probes."""
    if method.solve is not None or method.derivative != "quadrature":
        raise Unsupported(
            'SLQ for a matrix-function trace needs solve=None and derivative="quadrature"'
        )
    probes = sign_probes(a.operand, key, method.probes)
    n = int(a.shape[0])
    if n == 0:
        samples = kernels.sum(probes, axis=0)
    else:
        tri = kernels.lanczos_tridiagonal(
            lambda z: ask(apply(a.operand, z)), probes, steps=min(n, method.steps)
        )
        nodes, weights = kernels.gauss_quadrature(tri.diagonal, tri.offdiagonal)
        _, mapped = _spectrum(a, nodes, ritz=True)
        samples = n * kernels.sum(weights * mapped, axis=0)
    return as_original(_mean(samples), Trace(operator=a).result(frozenset())[1])


@dataclass(frozen=True)
class LanczosFunction(Method):
    """Hermitian Krylov action with full reorthogonalization.

    Compare successive projections against a relative tolerance `rtol`. An invariant
    Krylov space gives the exact action up to rounding.
    """

    steps: int = static(default=30)
    rtol: float | None = static(default=None)

    def __post_init__(self):
        self._count("steps")
        if self.rtol is not None:
            self._real("rtol")


def _projection(a, diagonal, offdiagonal, active):
    m = len(diagonal)
    eye = kernels.eye(n=m, dtype=diagonal[0].dtype)
    jacobi = eye * kernels.concatenate(tuple(d[None] for d in diagonal))
    if m > 1:
        off = kernels.concatenate(tuple(d[None] for d in offdiagonal))
        upper = kernels.pad(eye[:-1, :-1] * off, after=1)
        upper = kernels.pad(upper.T, before=1).T
        jacobi += upper + upper.T
    nodes, vectors = kernels.eigh(jacobi)
    _, mapped, allowed, finite = _map_nodes(a, nodes)
    valid = kernels.all(kernels.where(active & kernels.ne(vectors[0], 0), allowed & finite, True))
    return vectors @ (mapped * vectors[0]), valid


def _lanczos_column(a, vector, steps, rtol):
    n = int(vector.shape[0])
    magnitude = _length(vector)
    active = magnitude > 0
    direction = vector / kernels.where(active, magnitude, 1)
    scale = roundoff(n, vector.dtype)
    basis, alpha, beta = [], [], []
    iterations = kernels.constant(value=0, dtype="index")
    for _ in range(steps):
        basis.append(direction[:, None])
        q = kernels.concatenate(tuple(basis), axis=1)
        image = ask(apply(a.operand, direction), columns=True)
        diagonal = kernels.real(kernels.sum(kernels.conj(direction) * image))
        alpha.append(kernels.where(active, diagonal, alpha[0] if alpha else 1))
        residual = image - q @ (q.conj().T @ image)
        residual -= q @ (q.conj().T @ residual)
        norm = _length(residual)
        resolved = active & (norm > scale * _length(image))
        beta.append(kernels.where(resolved, norm, 0))
        direction = kernels.where(resolved, residual / kernels.where(resolved, norm, 1), 0)
        iterations += kernels.astype(active, dtype=iterations.dtype)
        active = resolved

    any_nodes = magnitude > 0
    coordinates, valid = _projection(a, alpha, beta[:-1], any_nodes)
    image = q @ coordinates
    error = kernels.constant(value=float("inf"), dtype=coordinates.dtype)
    if steps > 1:
        previous, valid_previous = _projection(a, alpha[:-1], beta[:-2], any_nodes)
        error = _length(coordinates - kernels.pad(previous, after=1))
        valid &= kernels.where(active & (steps < n), valid_previous, True)
    # At breakdown the Krylov space is invariant. An n-dimensional basis is complete.
    error = kernels.where(active & (steps < n), error, 0)
    converged = error <= rtol * _length(image)
    value = kernels.where(any_nodes, magnitude * image, 0)
    valid &= kernels.isfinite(magnitude) & kernels.all(kernels.isfinite(value))
    return value, iterations, converged, valid, error


@reduction(
    Apply,
    when=_lanczos_domain,
    method=LanczosFunction,
    proof="Structax.Functions.lanczos_action",
    reference=KRYLOV,
)
def apply_function_lanczos(a: Applied, vector: Array, method: LanczosFunction) -> Array:
    """Use a Lanczos projection of f(A) with an indicator from successive projections."""
    dtype = working_precision(a, vector)
    n = int(a.shape[0])
    columns = _columns(kernels.astype(vector, dtype=dtype))
    count = int(columns.shape[1])
    if not n or not count:
        return kernels.zeros(vector.shape, dtype=dtype, like=vector)
    steps = min(n, method.steps)
    rtol = tolerance(method, columns.dtype)
    values, iterations, passed, valid, error = kernels.map(
        lambda b: _lanczos_column(a, b, steps, rtol), columns.T, count=count
    )
    if vector.ndim == 1:
        values, iterations, passed, valid, error = (
            values[0],
            iterations[0],
            passed[0],
            valid[0],
            error[0],
        )
    else:
        values = values.T
    measure("iterations", iterations)
    # The plan exposes this measurement. Diagnostics has no dedicated error field yet.
    measure("error_indicator", error)
    each = vector.ndim == 2
    return guard(
        as_original(values, dtype),
        check(passed, Status.NOT_CONVERGED, per_column=each),
        check(valid, per_column=each),
    )


@dataclass(frozen=True, repr=False, kw_only=True)
class _ChebyshevSeries(Query):
    """A polynomial action in a family of Chebyshev series on the same vector."""

    vector: Array
    coefficients: tuple[tuple[complex, ...], ...] = static()
    interval: tuple[float, float] = static()


@dataclass(frozen=True, repr=False, kw_only=True)
class ChebyshevPolynomial(_ChebyshevSeries):
    """One explicit Chebyshev polynomial action."""

    index: int = static()

    def result(self, properties):
        return self.vector.shape, _cheb_dtype(self.operator, self.vector, self.coefficients)


@dataclass(frozen=True, repr=False, kw_only=True)
class _ChebyshevBatch(_ChebyshevSeries):
    def result(self, properties):
        return (len(self.coefficients), *self.vector.shape), _cheb_dtype(
            self.operator, self.vector, self.coefficients
        )


def _cheb_dtype(a, vector, coefficients):
    dtype = working_precision(a, vector)
    if any(isinstance(c, complex) for row in coefficients for c in row):
        return working_dtype(dtype, "complex")
    return dtype


def chebyshev_polys(a: Operator, b: Array, coefficients, *, interval):
    """Build queries for several Chebyshev series, sharing one recurrence in a joint plan.

    Each coefficient sequence starts at degree zero. The endpoints map to −1 and
    +1 and specify the polynomial's argument, even outside the interval.
    """
    _square(a)
    _vector_shape(a, b)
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
        ChebyshevPolynomial(
            operator=a, vector=b, coefficients=rows, interval=(float(left), float(right)), index=i
        )
        for i in range(len(rows))
    )


def chebyshev_poly(a: Operator, b: Array, coefficients, *, interval):
    """Apply the explicitly specified Chebyshev polynomial to b."""
    return chebyshev_polys(a, b, (coefficients,), interval=interval)[0]


def _cheb_scaled_action(a, interval):
    left, right = interval
    halfwidth = right / 2 - left / 2
    center = left / 2 + right / 2
    if halfwidth == 0:
        # A subnormal interval can have a representable width but no half-width.
        halfwidth, center = right - left, left

        def scaled(v):
            return 2 * ((ask(apply(a, v), columns=True) - center * v) / halfwidth) - v
    else:

        def scaled(v):
            return (ask(apply(a, v), columns=True) - center * v) / halfwidth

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


@reduction(_ChebyshevBatch, proof="Structax.SpectralExtra.chebyshev")
def shared_chebyshev(a: Operator, vector: Array, coefficients, interval):
    """Stream all series through one Chebyshev three-term recurrence."""
    dtype = _cheb_dtype(a, vector, coefficients)
    vector = as_original(vector, dtype)
    width = max(map(len, coefficients))
    _register_krylov_kernel(chebyshev_stream)
    weights = tuple(
        tuple(row[j] if j < len(row) else 0 for row in coefficients) for j in range(width)
    )
    return chebyshev_stream(_cheb_scaled_action(a, interval), vector, coefficients=weights)


@reduction(ChebyshevPolynomial, proof="Structax.SpectralExtra.chebyshev")
def read_chebyshev(a: Operator, vector: Array, coefficients, interval, index):
    """Read this polynomial from the shared Chebyshev recurrence."""
    if len(coefficients[index]) == 1:
        dtype = _cheb_dtype(a, vector, coefficients)
        value = coefficients[index][0] * as_original(vector, dtype)
    else:
        batch = ask(
            _ChebyshevBatch(operator=a, vector=vector, coefficients=coefficients, interval=interval)
        )
        value = batch[index]
    return guard(value, check(kernels.all(kernels.isfinite(value))))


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


@tangent(ChebyshevPolynomial, proof="Structax.SpectralExtra.chebyshev")
def chebyshev_tangent(query, value, d):
    """Differentiate the fixed Chebyshev polynomial action."""
    return d(lambda q: _cheb_value(q, q.operator, q.vector))


@derivative(ChebyshevPolynomial, proof="Structax.SpectralExtra.chebyshev")
def chebyshev_pullback(query, value, cotangent):
    """Transpose the variation of the fixed Chebyshev polynomial action."""
    coefficients = tuple(c.conjugate() for c in query.coefficients[query.index])
    vector = ask(chebyshev_poly(query.operator.H, cotangent, coefficients, interval=query.interval))

    def scalar(a):
        action = _cheb_value(query, a, query.vector)
        return kernels.sum(kernels.real(kernels.conj(cotangent) * action))

    return Pullback({"vector": vector}, scalar)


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
        _vector_shape(a, part)
        if part.shape != rhs[0].shape:
            raise ValueError("all right-hand sides must have the same shape")
    dtype = working_precision(a, *rhs)
    packed = kernels.concatenate(tuple(as_original(_columns(part), dtype)[None] for part in rhs))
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
    _register_krylov_kernel(taylor_exp_action)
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


@reduction(
    Apply, method=TaylorExp, proof="Structax.SpectralExtra.exp_action", reference=_AL_MOHY_HIGHAM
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


@reduction(
    PhiAction, method=TaylorExp, proof="Structax.SpectralExtra.phi_power", reference=_AL_MOHY_HIGHAM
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


_ordinary_differentials = (
    (Trace, tangents.trace_tangent, derivatives.trace_pullback),
    (Diag, tangents.diagonal_tangent, derivatives.diagonal_pullback),
    (Quad, tangents.quad_tangent, derivatives.quad_pullback),
)

rules = (
    shared_chebyshev,
    read_chebyshev,
    chebyshev_tangent,
    chebyshev_pullback,
    apply_taylor_exp,
    augmented_phi_action,
    scalar_function_of_eigen,
    matrix_function_eigen,
    normal_schur_eigen,
    matrix_function_schur,
    matrix_function_pullback,
    matrix_function_tangent,
    *_query_differentials(),
    lanczos_hermitian_domain,
    lanczos_positive_domain,
    lanczos_nonnegative_domain,
    lanczos_nonzero_domain,
    trace_function_slq,
    apply_function_lanczos,
)

register_kinds()
