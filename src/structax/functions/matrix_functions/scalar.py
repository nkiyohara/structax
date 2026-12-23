"""Scalar matrix-function descriptors and analytic scalar callbacks."""

from collections.abc import Callable
from dataclasses import KW_ONLY, dataclass
from math import factorial
from math import log as scalar_log
from types import MappingProxyType

from ... import kernels
from ...checks import pivot_tolerance, structure_tolerance
from ...operators import Dense, MatrixFunction, Operator
from ...properties import require_operator

_DOMAINS = ("complex", "positive", "nonnegative", "nonzero", "unit_disk")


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
        if self.name in ("sqrtm", "expm", "logm", "fractional_matrix_power"):
            raise ValueError(f"{self.name!r} is already a built-in matrix function")
        if not callable(self.fn):
            raise TypeError("fn must be callable")
        if any(f is not None and not callable(f) for f in (self.derivative, self.taylor)):
            raise TypeError("derivative and taylor must be callable")
        if not callable(self.declared_domain) and self.declared_domain not in _DOMAINS:
            raise ValueError(f"unknown scalar function domain {self.declared_domain!r}")
        object.__setattr__(self, "__name__", self.name)
        object.__setattr__(self, "__doc__", f"Construct {self.name}(A) for a square operator A.")
        # The expression stores this descriptor as static pytree data.
        hash(self)

    def __repr__(self):
        return f"<matrix function {self.__name__}>"

    def __call__(self, a: Operator) -> Operator:
        require_operator(self.__name__, a)
        return super().__call__(a)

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


SCALAR_DESCRIPTOR = _ScalarFunction


def matrix_function(name, fn, *, derivative=None, domain="all", reference=None, taylor=None):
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


sinm = matrix_function(
    "sinm",
    _sin,
    derivative=kernels.cos,
    taylor=lambda x, k: (
        (_sin if k % 2 == 0 else kernels.cos)(x) * ((-1) ** (k // 2) * _factorial_inverse(k))
    ),
)
"""The matrix sine of a square operator."""


cosm = matrix_function(
    "cosm",
    kernels.cos,
    derivative=lambda x: -_sin(x),
    taylor=lambda x, k: (
        (kernels.cos if k % 2 == 0 else _sin)(x) * ((-1) ** ((k + 1) // 2) * _factorial_inverse(k))
    ),
)
"""The matrix cosine of a square operator."""


sinhm = matrix_function(
    "sinhm",
    _sinh,
    derivative=_cosh,
    taylor=lambda x, k: (_cosh if k % 2 else _sinh)(x) * _factorial_inverse(k),
)
"""The hyperbolic matrix sine of a square operator."""


coshm = matrix_function(
    "coshm",
    _cosh,
    derivative=_sinh,
    taylor=lambda x, k: (_sinh if k % 2 else _cosh)(x) * _factorial_inverse(k),
)
"""The hyperbolic matrix cosine of a square operator."""


tanhm = matrix_function(
    "tanhm",
    _tanh,
    derivative=lambda x: 1 - _tanh(x) * _tanh(x),
    taylor=_tanh_coefficient,
    domain=lambda x: kernels.abs(_cosh(x)) > pivot_tolerance(1, x.dtype),
)
"""The hyperbolic matrix tangent of a square operator. Every eigenvalue must keep
cosh away from zero."""


inv_sqrtm = matrix_function(
    "inv_sqrtm",
    lambda x: 1 / kernels.sqrt(x),
    derivative=lambda x: -0.5 / (x * kernels.sqrt(x)),
    domain="positive",
)
"""The inverse principal square root A⁻¹ᐟ² of an operator with positive real spectrum."""


for _function, _name, _description in (
    (sinm, "sinm", "The matrix sine of a square operator."),
    (cosm, "cosm", "The matrix cosine of a square operator."),
    (sinhm, "sinhm", "The hyperbolic matrix sine of a square operator."),
    (coshm, "coshm", "The hyperbolic matrix cosine of a square operator."),
    (tanhm, "tanhm", "The hyperbolic matrix tangent of a square operator."),
    (inv_sqrtm, "inv_sqrtm", "The inverse square root of an operator with positive real spectrum."),
):
    object.__setattr__(_function, "__name__", _name)
    object.__setattr__(_function, "__doc__", _description)


BUILTIN_SCALAR_FUNCTIONS = MappingProxyType(
    {f.name: f for f in (sinm, cosm, sinhm, coshm, tanhm, inv_sqrtm)}
)


def _domain(function):
    if (
        function.name == "fractional_matrix_power"
        and function.exponent < 0
        and function.domain == "complex"
    ):
        return "nonzero"
    return function.domain


def psd_eigenvalue_floor(nodes):
    """Lower bound for a numerical zero from a Hermitian eigendecomposition."""
    return -pivot_tolerance(nodes.shape[0], nodes.dtype) * kernels.max(kernels.abs(nodes), axis=0)


def _map_nodes(a, nodes, *, schur=False):
    domain = _domain(a.function)
    finite = kernels.isfinite(nodes)
    real = kernels.real(nodes)
    if domain in ("positive", "nonnegative"):
        imaginary = kernels.abs(kernels.imag(nodes))
        # A complex Schur factor may round a real root off the real axis.
        threshold = (
            structure_tolerance(a.shape[0], nodes.dtype) * kernels.abs(nodes) if schur else 0
        )
        if (
            domain == "nonnegative"
            and a.function.name in ("sqrtm", "fractional_matrix_power")
            and not schur
            and isinstance(a.operand, Dense)
            and nodes.dtype.kind != "c"
            and int(nodes.shape[0])
        ):
            allowed = real >= psd_eigenvalue_floor(nodes)
            real = kernels.maximum(real, 0)
        else:
            allowed = real > 0 if domain == "positive" else real >= 0
        allowed = (imaginary <= threshold) & allowed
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
    if a.function.name == "sqrtm":
        # Sample differentiates this factor. Fixed zero modes contribute zero.
        nonzero = kernels.ne(safe, 0)
        mapped = kernels.where(nonzero, a.function.scalar(kernels.where(nonzero, safe, 1)), 0)
    else:
        mapped = a.function.scalar(safe)
    return safe, mapped, kernels.where(finite, allowed, True), finite & kernels.isfinite(mapped)


def sqrtm(a: Operator) -> Operator:
    """The principal square root of a square operator with nonnegative real eigenvalues.

    Normal inputs can evaluate in a unitary eigenbasis; general square inputs use an
    admissible Schur route.

    Examples:
        >>> A = stx.dense(np.array([[5.0, 4.0], [4.0, 5.0]]), stx.positive_definite)
        >>> print(np.round(stx.to_dense(stx.linalg.sqrtm(A)), 4))
        [[2. 1.]
         [1. 2.]]
    """
    require_operator("sqrtm", a)
    return MatrixFunction("sqrtm")(a)


def expm(a: Operator) -> Operator:
    """The exponential of a square operator.

    Normal inputs can evaluate in a unitary eigenbasis; general square inputs use an
    admissible Schur route.

    Examples:
        A Hermitian input is evaluated in its eigenbasis. The action on an eigenvector
        scales it by the exponential of its eigenvalue:

        >>> A = stx.dense(np.array([[0.0, 1.0], [1.0, 0.0]]), stx.hermitian)
        >>> print(np.round(np.asarray(stx.to_dense(stx.expm(A))), 4))
        [[1.5431 1.1752]
         [1.1752 1.5431]]
        >>> print(np.round(np.asarray(stx.compute(stx.expm(A) @ np.array([1.0, -1.0]))), 4))
        [ 0.3679 -0.3679]
    """
    require_operator("expm", a)
    return MatrixFunction("expm")(a)


def logm(a: Operator) -> Operator:
    """The principal logarithm of a square operator with positive real eigenvalues.

    Normal inputs can evaluate in a unitary eigenbasis; general square inputs use an
    admissible Schur route.
    """
    require_operator("logm", a)
    return MatrixFunction("logm")(a)


def fractional_matrix_power(a: Operator, p: float) -> Operator:
    """`aᵖ` for a square operator.

    Any integer `p` is allowed, excluding zero eigenvalues when `p < 0`. A
    non-integer `p` needs nonnegative real eigenvalues, and positive real eigenvalues
    when `p < 0`.

    Normal inputs can evaluate in a unitary eigenbasis; general square inputs use an
    admissible Schur route.
    """
    require_operator("fractional_matrix_power", a)
    return MatrixFunction("fractional_matrix_power", p)(a)
