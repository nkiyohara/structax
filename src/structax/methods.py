"""Explicit algorithms for queries.

By default Structax answers a query exactly, up to rounding. A method from this module
is used only when you attach it to a query: an iteration, as in
`stx.solve(K, b, method=stx.methods.CG())`, answers to a tolerance you give; an estimator, as in
`stx.trace(K, method=stx.methods.Hutchinson(100), key=key)`, answers from random probes drawn from
your key. Inspect the result's diagnostics for sampling uncertainty. Randomized XTrace
and XDiag report sample spread and leave the standard error unknown (NaN).

An iteration's `rtol` defaults to max(10⁻⁸, 100 ε) for the precision it works in, so
the default is 10⁻⁸ in double precision and attainable in single precision too.
"""

from collections.abc import Callable
from dataclasses import dataclass, fields, replace
from dataclasses import field as dataclass_field
from decimal import ROUND_CEILING, Context, Decimal, localcontext
from inspect import isroutine
from math import isfinite
from numbers import Complex, Integral, Number, Real
from operator import index
from typing import Any, ClassVar, Literal

import numpy as np

from . import kernels
from .backends import array_dtype, canonical_dtype
from .backends import register_kinds as _register_kinds
from .errors import Unsupported
from .fields import STATIC_METADATA, PyTreeNode, array_leaves, key_field, static
from .operators import base
from .properties import Property, invertible, positive_definite


@dataclass(frozen=True, kw_only=True)
class Method(PyTreeNode):
    """A named algorithm, usually approximate unless its class declares ``exact``."""

    _public_namespace: ClassVar[str] = "methods"
    exact: ClassVar[bool] = False
    # Extra query arguments needed to try this method when explaining a refusal.
    probe_arguments: ClassVar[tuple[str, ...]] = ()
    _solves_system: ClassVar[bool] = False
    _supports_preconditioner: ClassVar[bool] = False

    preconditioner_requirement: ClassVar[Property] = invertible

    @property
    def required_dtypes(self) -> tuple[str, ...]:
        """Extra internal precisions required even if the query inputs are narrower."""
        return ()

    def _count(self, name, minimum=1):
        value = getattr(self, name)
        if isinstance(value, bool) or not isinstance(value, Integral) or value < minimum:
            requirement = {0: "a nonnegative integer", 1: "a positive integer"}.get(
                minimum, f"an integer >= {minimum}"
            )
            raise ValueError(f"{type(self).__name__} {name} must be {requirement}")
        object.__setattr__(self, name, int(value))

    def _real(self, name, *, positive=False):
        value = getattr(self, name)
        sign = "positive" if positive else "nonnegative"
        message = f"{type(self).__name__} {name} must be finite and {sign}"
        if isinstance(value, bool) or not isinstance(value, Real) or value < 0:
            raise ValueError(message)
        try:
            number = float(value)
        except OverflowError:
            raise ValueError(message) from None
        if not isfinite(number) or (positive and number == 0):
            raise ValueError(message)
        object.__setattr__(self, name, number)

    def _derivative_semantics(self, columns: int, limits: Any) -> tuple[str, str] | None:
        """What the differential rules for this method compute, as `(kind, note)`.

        `columns` is the operator's column count and `limits` the plan's limits. The
        kinds are those of `structax.rules.core.derivative`. None defers to the
        selected rule's declaration, which must not be `"exact"` for a method
        without `exact`.
        """
        return None

    @classmethod
    def _constructor_name(cls) -> str:
        if cls.__module__ == __name__:
            return f"stx.{cls._public_namespace}.{cls.__name__}"
        return cls.__name__

    def describe(self) -> str:
        """This method as code you can paste, the way `explain` and failures print it:
        Structax's own methods as `stx.methods.CG(...)`, nested methods alike, and only the
        settings that differ from their defaults."""
        settings = []
        for field in fields(self):
            value = getattr(self, field.name)
            if isinstance(value, base.Operator):
                settings.append(f"{field.name}=<operator>")
            elif isinstance(value, Method):
                settings.append(f"{field.name}={value.describe()}")
            elif field.metadata.get("key") and value is not None:
                settings.append(f"{field.name}=...")
            elif callable(value):
                name = getattr(value, "__qualname__", None) if isroutine(value) else None
                settings.append(f"{field.name}={name or '<factory>'}")
            elif hasattr(value, "shape"):
                settings.append(f"{field.name}=<array>")
            elif isinstance(value, tuple) and array_leaves(value):
                settings.append(f"{field.name}=<array tuple>")
            elif value != field.default:
                settings.append(f"{field.name}={value!r}")
        return f"{self._constructor_name()}({', '.join(settings)})"


@dataclass(frozen=True, kw_only=True)
class IterativeRefinement(Method):
    """Refine a real dense positive-definite solve with one retained Cholesky factor.

    The factor and its substitutions use exactly `factor_dtype`. Corrections
    and residual checks use the widest of `residual_dtype`, the input precision
    and `Limits.working_dtype`. Neither setting changes the public solve dtype.
    Each RHS must converge independently. A low-precision factor alone gives
    no error bound. Both requested dtypes must be float32 or float64."""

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
            value = getattr(self, key)
            if value is None:
                raise ValueError("Refinement requires float32 or float64")
            try:
                dtype = np.dtype(value)
            except TypeError:
                raise ValueError("Refinement requires float32 or float64") from None
            if dtype.name not in ("float32", "float64"):
                raise ValueError("Refinement requires float32 or float64")
            object.__setattr__(self, key, dtype.name)
        if np.dtype(self.factor_dtype).itemsize > np.dtype(self.residual_dtype).itemsize:
            raise ValueError("Residual precision cannot be narrower than factor precision")


def resolve_derivative_method(
    default: Method | None, requested: Method | str | None
) -> Method | None:
    """Resolve an implicit solve without mutating the forward or caller's method."""
    selected = default if requested is None else requested
    if isinstance(selected, str):
        if selected != "direct":
            raise ValueError('derivative_method must be a linear method, "direct", or None')
        selected = None
    if selected is not None and not isinstance(selected, Method):
        raise TypeError("derivative_method must be a Method, direct, or None")
    return selected


@dataclass(frozen=True, kw_only=True)
class _LowRankPreconditioner(Method):
    rank: int = dataclass_field(metadata=STATIC_METADATA, kw_only=False)
    shift: float | None = static(default=None)

    def __post_init__(self):
        self._count("rank")
        if self.shift is not None:
            self._real("shift", positive=True)


@dataclass(frozen=True, kw_only=True)
class Nystrom(_LowRankPreconditioner):
    """A randomized low-rank preconditioner for CG or LOBPCG.

    Draw a sketch of a positive semidefinite coefficient from `key`. The sketch
    rank must be smaller than the operator's order. `shift` regularizes the
    preconditioner, with a floor set by the rounding scale of the sketch.
    """

    key: Any = key_field(default=None)


@dataclass(frozen=True, kw_only=True)
class PivotedCholesky(_LowRankPreconditioner):
    """A shifted low-rank Cholesky preconditioner for CG or LOBPCG.

    Read the diagonal and up to `rank` columns of a positive semidefinite
    coefficient, with rank smaller than its order. The default shift bounds the
    remaining Schur complement diagonal and has a precision-dependent floor.
    """


Preconditioner = base.Operator | Callable[[base.Operator], base.Operator] | Literal["auto"] | None
"""An operator close to the coefficient and easy to invert, a function that builds one,
`"auto"` to let the planner choose, or `None`."""


def _check_preconditioner(method, *extra):
    setting = method.preconditioner
    if setting is None or isinstance(setting, str) and setting == "auto":
        return
    if not isinstance(setting, (base.Operator, *extra)):
        choices = ", ".join(kind.__name__ for kind in (base.Operator, *extra))
        raise ValueError(
            f'{type(method).__name__} preconditioner must be {choices}, "auto", or None'
        )


class _Iteration(Method):
    _minimum_iterations: ClassVar[int] = 0
    _optional_rtol: ClassVar[bool] = True

    def __post_init__(self):
        if not self._optional_rtol or getattr(self, "rtol", None) is not None:
            self._real("rtol")
        if getattr(self, "max_iterations", None) is not None:
            self._count("max_iterations", self._minimum_iterations)
        if hasattr(self, "atol"):
            self._real("atol")


@dataclass(frozen=True, kw_only=True)
class Auto(_Iteration):
    """Allow the planner to choose an exact rule or a suitable approximate method.

    If a log determinant uses SLQ, `num_steps` sets its quadrature width.
    Its derivative estimates Jacobi's trace on the same probes, using this
    policy for the solves. For partial eigenvalues, the Lanczos iteration
    uses `max_iterations`, defaulting to the operator dimension.
    """

    _minimum_iterations: ClassVar[int] = 1
    _optional_rtol: ClassVar[bool] = False

    rtol: float = static(default=1e-6)
    atol: float = static(default=0.0)
    max_iterations: int | None = static(default=None)
    num_probes: int = static(default=32)
    num_steps: int = static(default=30)
    preconditioner: base.Operator | Literal["auto"] | None = "auto"
    restart: int = static(default=30)

    def __post_init__(self):
        super().__post_init__()
        for name in ("num_probes", "num_steps", "restart"):
            self._count(name)
        _check_preconditioner(self)


def iteration_tolerance(method, dtype):
    """The relative tolerance an iteration is held to in `dtype`: the method's `rtol`, or
    max(10⁻⁸, 100 ε) when it gives none. The default leaves headroom for
    roundoff in the working precision. Each method supplies its residual
    or indicator scale and any absolute allowance."""
    if method.rtol is not None:
        return method.rtol
    return max(1e-8, 100 * float(np.finfo(canonical_dtype(dtype)).eps))


tolerance = iteration_tolerance  # Compatibility for existing method callers.


def _cg_spectral_steps(n, lower, upper, rtol):
    if rtol >= 1 or n == 0:
        return 0
    if lower == upper:
        return 1
    if rtol == 0:
        return n

    # Evaluate the sufficient bound outwards: rounding it down at a threshold
    # could certify one step too few. Use a local context independent of callers.
    lo_num, lo_den = (int(lower), 1) if isinstance(lower, Integral) else lower.as_integer_ratio()
    hi_num, hi_den = (int(upper), 1) if isinstance(upper, Integral) else upper.as_integer_ratio()
    with localcontext(Context(prec=40, rounding=ROUND_CEILING)):
        kappa = Decimal(hi_num * lo_den) / Decimal(lo_num * hi_den)
        sqrt_kappa = kappa.sqrt().next_plus()
        ratio = (sqrt_kappa - 1) / (sqrt_kappa + 1).next_minus()
        if ratio >= 1:
            return n
        target = Decimal.from_float(float(rtol))
        low, high = 1, n
        while low < high:
            k = (low + high) // 2
            if 2 * sqrt_kappa * (ratio**k).next_plus() <= target:
                high = k
            else:
                low = k + 1
        return low


@dataclass(frozen=True, kw_only=True)
class _Krylov(_Iteration):
    _solves_system: ClassVar[bool] = True
    _supports_preconditioner: ClassVar[bool] = True
    rtol: float | None = static(default=None)
    atol: float = static(default=0.0)
    max_iterations: int | None = static(default=None)
    x0: Any = dataclass_field(default=None, kw_only=True)
    preconditioner: Preconditioner | Nystrom | PivotedCholesky = "auto"

    def __post_init__(self):
        super().__post_init__()
        _check_preconditioner(self, Callable, Nystrom, PivotedCholesky)


@dataclass(frozen=True, kw_only=True)
class CG(_Krylov):
    """Conjugate gradients for `inv(K) @ b` with positive definite K.

    Stops when the residual is at most `rtol · ‖b‖ + atol`, per column.
    `x0` is an optional runtime array with the solution shape.
    `preconditioner` is ``"auto"`` by default, so the planner may propose one; pass
    an operator close to K, or a function that builds one from K, to fix it, or
    `None` to use none.

    Examples:
        >>> A = stx.toeplitz(np.array([2.0, -1.0, 0.0, 0.0]), stx.positive_definite)
        >>> answer = stx.results(stx.solve(A, np.ones(4), method=stx.methods.CG(rtol=1e-6)))
        >>> print(answer.status_name, np.round(answer.value, 4))
        OK [2. 3. 3. 2.]

        A Jacobi preconditioner given as an operator, and an iteration cap that is
        too small:

        >>> jacobi = stx.methods.CG(rtol=1e-6, preconditioner=stx.diag(np.full(4, 2.0)))
        >>> print(stx.results(stx.solve(A, np.ones(4), method=jacobi)).status_name)
        OK
        >>> short = stx.methods.CG(rtol=1e-6, max_iterations=1)
        >>> print(stx.results(stx.solve(A, np.ones(4), method=short)).status_name)
        NOT_CONVERGED
    """

    preconditioner_requirement: ClassVar[Property] = positive_definite

    @classmethod
    def from_spectrum(
        cls,
        operator: base.Operator,
        interval: tuple[float, float],
        *,
        rtol: float,
        max_iterations: int | None = None,
    ) -> "CG":
        """Set a plain CG budget for a Hermitian positive-definite operator with spectrum in [a, b].

        Supply the spectral interval as a promise. With zero initial guess and κ = b/a,
        the exact-arithmetic relative residual
        is bounded by 2√κ ((√κ−1)/(√κ+1))ᵏ after k steps, and vanishes by step n.
        This follows from the CG energy-norm bound (Y. Saad, Iterative Methods for
        Sparse Linear Systems, 2nd ed., §6.11.3). The actual solve checks its residual
        in working precision. A cap below the sufficient budget raises ValueError.
        """
        n, columns = operator.shape
        if n != columns:
            raise ValueError("CG needs a square operator")
        lower, upper = interval
        if (
            any(
                isinstance(x, bool) or not isinstance(x, Real) or not isfinite(x) or x <= 0
                for x in (lower, upper)
            )
            or lower > upper
        ):
            raise ValueError("CG needs a finite positive spectral interval with lower <= upper")
        method = cls(rtol=rtol, max_iterations=max_iterations, preconditioner=None)
        if method.rtol is None:
            raise ValueError("CG rtol must be finite and nonnegative")
        steps = _cg_spectral_steps(n, lower, upper, method.rtol)
        if max_iterations is not None and steps > max_iterations:
            raise ValueError(
                f"CG's a priori residual bound needs {steps} iterations for this interval "
                f"and rtol, exceeding max_iterations={max_iterations}"
            )
        return replace(method, max_iterations=steps)


@dataclass(frozen=True, kw_only=True)
class MINRES(_Krylov):
    """Minimum residual iteration for Hermitian, possibly indefinite systems.

    The preconditioner must be positive definite. Stops at `rtol · ‖b‖ + atol`.
    C. C. Paige and M. A. Saunders, SIAM J. Numer. Anal. 12(4), 617–629 (1975).
    """

    preconditioner_requirement: ClassVar[Property] = positive_definite


@dataclass(frozen=True, kw_only=True)
class GMRES(_Krylov):
    """Restarted GMRES for `inv(K) @ b` with invertible K, preconditioned on the right.

    Stops when the residual is at most `rtol · ‖b‖ + atol`, per column.
    `x0` is an optional runtime array with the solution shape.
    Y. Saad and M. H. Schultz, SIAM J. Sci. Stat. Comput. 7 (1986).

    Examples:
        >>> A = stx.dense(np.array([[3.0, 1.0], [0.0, 2.0]]))
        >>> gmres = stx.methods.GMRES(rtol=1e-6)
        >>> answer = stx.results(stx.solve(A, np.array([4.0, 2.0]), method=gmres))
        >>> print(answer.status_name, np.round(answer.value, 4))
        OK [1. 1.]
    """

    restart: int = static(default=30)

    def __post_init__(self):
        super().__post_init__()
        self._count("restart")


@dataclass(frozen=True, kw_only=True)
class LSMR(_Iteration):
    """LSMR for least squares, from products with A and Aᴴ.

    With no initial guess or preconditioner, returns the minimum-norm solution.
    `x0` starts from its residual; a right `preconditioner` solves in transformed
    coordinates. For a rank-deficient operator these choices can select a different
    least-squares minimizer: a warm start retains its null-space component.

    Stops when, per column, ‖r‖ ≤ atol + rtol (‖b‖ + ‖A‖ ‖x‖), as for a compatible system,
    or ‖Aᴴ r‖ ≤ atol + rtol ‖A‖ ‖r‖; both are recomputed from the actions at the end, with
    ‖A‖ estimated from below.
    D. C.-L. Fong and M. Saunders, SIAM J. Sci. Comput. 33 (2011).
    """

    rtol: float | None = static(default=None)
    atol: float = static(default=0.0)
    max_iterations: int | None = static(default=None)
    x0: Any = dataclass_field(default=None, kw_only=True)

    preconditioner: Preconditioner = None

    def __post_init__(self):
        super().__post_init__()
        _check_preconditioner(self, Callable)


@dataclass(frozen=True, kw_only=True)
class BiCGSTAB(_Krylov):
    """Stabilized biconjugate gradients with right preconditioning.

    Van der Vorst, SIAM J. Sci. Stat. Comput. 13 (1992).
    Breakdown is reported as UNRESOLVED.
    """


@dataclass(frozen=True, kw_only=True)
class Chebyshev(_Krylov):
    """Chebyshev semi-iteration with a spectral interval for the preconditioned operator.

    The interval is checked at execution: 0 < interval[0] <= interval[1]. The polynomial recurrence
    uses no inner products; true residual norms still govern stopping.
    """

    preconditioner_requirement: ClassVar[Property] = positive_definite

    interval: tuple[Any, Any] = (1.0, 1.0)

    def __post_init__(self):
        super().__post_init__()
        if not isinstance(self.interval, tuple) or len(self.interval) != 2:
            raise ValueError("Chebyshev interval must be a (lower, upper) pair")


@dataclass(frozen=True, kw_only=True)
class FlexibleCG(_Krylov):
    """Flexible conjugate directions with a rolling A-orthogonalization window."""

    preconditioner_requirement: ClassVar[Property] = positive_definite

    history_size: int = static(default=30)

    def __post_init__(self):
        super().__post_init__()
        self._count("history_size")


@dataclass(frozen=True, kw_only=True)
class FlexibleGMRES(_Krylov):
    """Flexible right-preconditioned GMRES storing each preconditioned direction."""

    restart: int = static(default=30)

    def __post_init__(self):
        super().__post_init__()
        self._count("restart")


@dataclass(frozen=True, kw_only=True)
class BlockCG(_Krylov):
    """Block conjugate gradients using the shared multi-column Krylov space."""

    preconditioner_requirement: ClassVar[Property] = positive_definite


@dataclass(frozen=True, kw_only=True)
class BlockGMRES(_Krylov):
    """Restarted block GMRES with rank-revealing deflation."""

    restart: int = static(default=30)

    def __post_init__(self):
        super().__post_init__()
        self._count("restart")


@dataclass(frozen=True, kw_only=True)
class Lanczos(_Iteration):
    """Lanczos iteration with full reorthogonalization, for a few extreme eigenvalues of
    a Hermitian operator, or singular values through Aᴴ A.

    It runs min(n, num_steps) steps, then accepts the pairs whose residuals pass.
    By default, num_steps is n.

    A single start vector cannot reveal an eigenvalue whose eigenvectors it is orthogonal to;
    a multiple eigenvalue may be reported fewer times than its multiplicity.

    When the dimension permits, the method computes one pair beyond k, to tell whether the
    k-th is separated from the next. An eigenvalue is accepted when its residual
    ‖A v − θ v‖ is at most `rtol · max |θ|`. C. Lanczos, J. Res. NBS 45 (1950).
    """

    probe_arguments: ClassVar[tuple[str, ...]] = ("key", "k")
    rtol: float | None = static(default=None)
    num_steps: int | None = static(default=None)

    def __post_init__(self):
        super().__post_init__()
        if self.num_steps is not None:
            self._count("num_steps")


@dataclass(frozen=True, kw_only=True)
class RandomizedSVD(Method):
    """The largest singular values from a Gaussian range sketch and subspace iteration.

    Pass `key` and a partial count `k` to `svdvals`. The sketch uses at most
    `k + oversampling` columns, fewer than the shorter dimension of the operator.
    """

    probe_arguments: ClassVar[tuple[str, ...]] = ("key", "k")
    oversampling: int = static(default=8)
    power_iterations: int = static(default=2)

    def __post_init__(self):
        for name in ("oversampling", "power_iterations"):
            self._count(name, 0)


@dataclass(frozen=True, kw_only=True)
class LOBPCG(_Iteration):
    """LOBPCG for a few extreme eigenvalues of a Hermitian operator.

    When the dimension permits, the method computes one pair beyond k, to tell whether the
    k-th is separated from the next. Accepts an eigenvalue as Lanczos does.
    A. V. Knyazev, SIAM J. Sci. Comput. 23 (2001).
    """

    probe_arguments: ClassVar[tuple[str, ...]] = ("key", "k")
    preconditioner_requirement: ClassVar[Property] = positive_definite
    rtol: float | None = static(default=None)
    max_iterations: int | None = static(default=None)
    _supports_preconditioner: ClassVar[bool] = True
    preconditioner: Preconditioner | Nystrom | PivotedCholesky = None

    def __post_init__(self):
        super().__post_init__()
        _check_preconditioner(self, Callable, Nystrom, PivotedCholesky)


def _check_solver(method):
    setting = method.inner_method
    if setting is None or isinstance(setting, Method):
        return
    raise ValueError(f"{type(method).__name__} inner_method must be a method or None")


def _exact_inner(method):
    return method.inner_method is None or type(method.inner_method).exact


INNER_SURROGATE = (
    "a surrogate gradient: the target up to inner solver tolerance, with inverse actions "
    "solved by inner_method and any inner trace sampled on the same probes"
)
FIXED_KEY = "the derivative of the returned estimate, with the key and probes fixed"
HELD_SKETCH = (
    "an unbiased stochastic estimate of the target's derivative: with the sketch basis Q "
    "held, tr(Qᴴ dA Q) + E[gᴴ P dA P g] = tr dA for P = I − Q Qᴴ, not the derivative of "
    "the returned estimate"
)
HELD_DIAGONAL = (
    "an unbiased stochastic estimate of the target's derivative: with each leave-one-out "
    "basis Q held, diag(Q Qᴴ dA) + E[z̄ ⊙ (I − Q Qᴴ) dA z] = diag dA, not the derivative "
    "of the returned estimate"
)
SAMPLED_JACOBI = (
    "a surrogate gradient: Jacobi's trace tr(A⁻¹ dA) sampled on the same probes, with "
    "the solves of inner_method, an estimate of the target up to inner solver tolerance"
)


def complete_sweep(method, columns, limits):
    """Whether an exchangeable sketch visits every coordinate deterministically: its
    budget covers each of `columns` coordinates and `limits` allow a column loop."""
    return method.num_probes // 2 >= columns and (
        not columns or limits is None or limits.max_column_loops != 0
    )


@dataclass(frozen=True, kw_only=True)
class Hutchinson(Method):
    """Hutchinson's estimator of a trace or a diagonal, from `num_probes` products with
    vectors of random signs drawn from the query's key. The answer reports its standard
    error. M. F. Hutchinson, Commun. Stat. Simul. Comput. 18 (1989); for a diagonal,
    C. Bekas, E. Kokiopoulou and Y. Saad, Appl. Numer. Math. 57 (2007).

    With `inner_method`, a product with an inverse is a solve by that method, as in
    `stx.trace(stx.inv(K) @ dK, method=stx.methods.Hutchinson(32,
    inner_method=stx.methods.CG()), key=key)`;
    without it, such a solve is exact.

    The derivative is that of the returned estimate on the same probes, an
    `"approximation"` in `Plan.derivative_semantics`. With an iterative `inner_method` it
    is a `"surrogate"`, exact only up to the inner tolerance. Second derivatives are
    refused.
    """

    probe_arguments: ClassVar[tuple[str, ...]] = ("key",)
    num_probes: int = dataclass_field(metadata=STATIC_METADATA, kw_only=False)
    inner_method: Method | None = None

    def __post_init__(self):
        self._count("num_probes")
        _check_solver(self)

    def _derivative_semantics(self, columns, limits):
        if _exact_inner(self):
            return "approximation", FIXED_KEY
        return "surrogate", INNER_SURROGATE


@dataclass(frozen=True, kw_only=True)
class HutchPP(Method):
    """Hutch++ for a trace: with `k = num_probes // 3`, uses `k` products to build a range
    basis, `k` to evaluate its projected trace, and `k` to estimate the residual trace.
    Requires `num_probes >= 3`. R. A. Meyer, C. Musco, C. Musco and D. P. Woodruff,
    SOSA (2021). `inner_method` is as for `Hutchinson`.

    The derivative holds the sketch basis Q fixed and estimates tr(dA) without bias,
    since tr(Qᴴ dA Q) + E[gᴴ P dA P g] = tr(dA) for P = I − Q Qᴴ. It is the derivative of
    the target, not of the returned estimate: a `"target"`, or a `"surrogate"` with an
    iterative `inner_method`. Second derivatives are refused.
    """

    probe_arguments: ClassVar[tuple[str, ...]] = ("key",)
    num_probes: int = dataclass_field(metadata=STATIC_METADATA, kw_only=False)
    inner_method: Method | None = None

    def __post_init__(self):
        self._count("num_probes", 3)
        _check_solver(self)

    def _derivative_semantics(self, columns, limits):
        if _exact_inner(self):
            return "target", HELD_SKETCH
        return "surrogate", INNER_SURROGATE


@dataclass(frozen=True, kw_only=True)
class XTrace(Method):
    """Exchangeable trace estimation with `num_probes // 2` sign probes (`num_probes >= 4`).

    A complete coordinate sweep has zero sampling error when the budget
    covers every coordinate and column loops are allowed. Otherwise the
    sketch uses at most max(1, n - 1) columns. Its correlated samples have
    no independent standard error estimate, so the diagnostic is NaN.
    Each leave-one-out range basis is formed from the QR factor of `A Ω`, using
    normalized columns of `R⁻ᴴ` when the sketch is full rank and a small SVD when
    rank-deficient. Epperly, Tropp and Webber, SIMAX 45(1), 1–23 (2024).
    The derivative holds the sketch bases fixed. `inner_method` is as for `Hutchinson`.
    It is an unbiased estimate of the target's derivative rather than the derivative of
    the returned estimate: a `"target"`, `"exact"` for a complete coordinate sweep and a
    `"surrogate"` with an iterative `inner_method`. Second derivatives are refused.
    """

    probe_arguments: ClassVar[tuple[str, ...]] = ("key",)
    num_probes: int = dataclass_field(metadata=STATIC_METADATA, kw_only=False)
    inner_method: Method | None = None

    def __post_init__(self):
        self._count("num_probes", minimum=4)
        _check_solver(self)

    def _derivative_semantics(self, columns, limits):
        if not _exact_inner(self):
            return "surrogate", INNER_SURROGATE
        if complete_sweep(self, columns, limits):
            return "exact", "a complete coordinate sweep, with no sampling error"
        return "target", HELD_SKETCH


@dataclass(frozen=True, kw_only=True)
class XDiag(Method):
    """Exchangeable main-diagonal estimation with `num_probes // 2` sign probes (`num_probes >= 4`).

    A complete coordinate sweep has zero sampling error when the budget
    covers every coordinate and column loops are allowed. Otherwise the
    sketch uses at most max(1, n - 1) columns. Its correlated samples have
    no independent standard error estimate, so the diagnostic is NaN.
    Each leave-one-out range basis is formed from the QR factor of `A Ω`, using
    normalized columns of `R⁻ᴴ` when the sketch is full rank and a small SVD when
    rank-deficient. Epperly, Tropp and Webber, SIMAX 45(1), 1–23 (2024).
    The derivative holds each leave-one-out basis Q fixed, and since
    diag(Q Qᴴ dA) + E[z̄ ⊙ (I − Q Qᴴ) dA z] = diag(dA) for sign probes z, it is an
    unbiased estimate of the target's derivative rather than the derivative of the
    returned estimate: a `"target"`, `"exact"` for a complete coordinate sweep and a
    `"surrogate"` with an iterative `inner_method`. `inner_method` is as for
    `Hutchinson`. Second derivatives are refused.
    """

    probe_arguments: ClassVar[tuple[str, ...]] = ("key",)
    num_probes: int = dataclass_field(metadata=STATIC_METADATA, kw_only=False)
    inner_method: Method | None = None

    def __post_init__(self):
        self._count("num_probes", minimum=4)
        _check_solver(self)

    def _derivative_semantics(self, columns, limits):
        if not _exact_inner(self):
            return "surrogate", INNER_SURROGATE
        if complete_sweep(self, columns, limits):
            return "exact", "a complete coordinate sweep, with no sampling error"
        return "target", HELD_DIAGONAL


@dataclass(frozen=True, kw_only=True)
class SLQ(Method):
    """Stochastic Lanczos quadrature for the log determinant of a positive definite
    operator: Hutchinson's estimator of tr log A, each probe's term computed by Gauss
    quadrature after `num_steps` Lanczos steps. S. Ubaru, J. Chen and Y. Saad, SIAM J.
    Matrix Anal. Appl. 38 (2017).

    `derivative="quadrature"` differentiates the finite quadrature for the same
    probes and step count. `derivative="logdet"` uses Jacobi's trace tr(A⁻¹ dA):
    exactly with `inner_method=None`, or estimated on the same probes with `inner_method=method`.

    Independently, `inner_method` evaluates inverse terms in the primal action, as in
    `logdet(inv(K))`. It has no effect on products without inverse terms and never
    selects the derivative. Without a solve method, inverse actions are exact.

    `Plan.derivative_semantics` reports the fixed-key quadrature derivative as an
    `"approximation"` of the returned estimate and exact Jacobi with `inner_method=None`
    as the deterministic `"target"`. Jacobi's trace sampled with any `inner_method`, and
    the quadrature with an iterative one, are reported as a `"surrogate"`. A target
    or surrogate derivative of a nonlinear function of the estimate, such as
    `0.5 * logdet**2`, multiplies the target's derivative by the estimate and can be a
    nonconservative field; use `derivative="quadrature"` there. Second derivatives
    are refused.
    """

    probe_arguments: ClassVar[tuple[str, ...]] = ("key",)
    num_probes: int = dataclass_field(metadata=STATIC_METADATA, kw_only=False)
    num_steps: int = static(default=30)
    inner_method: Method | None = None
    derivative: Literal["quadrature", "logdet"] = static(default="quadrature", kw_only=True)

    def __post_init__(self):
        self._count("num_probes")
        self._count("num_steps")
        _check_solver(self)
        if not isinstance(self.derivative, str) or self.derivative not in ("quadrature", "logdet"):
            raise ValueError('SLQ derivative must be "quadrature" or "logdet"')

    def _derivative_semantics(self, columns, limits):
        if self.derivative == "logdet" and self.inner_method is not None:
            # Any inner method, exact or not, samples Jacobi's trace on the probes.
            return "surrogate", SAMPLED_JACOBI
        if not _exact_inner(self):
            return "surrogate", INNER_SURROGATE
        if self.derivative == "quadrature":
            return "approximation", FIXED_KEY
        return "target", (
            "the deterministic exact target: Jacobi's formula tr(A⁻¹ dA), the derivative of "
            "log det A rather than of the returned estimate"
        )


@dataclass(frozen=True, kw_only=True)
class QRCholesky(Method):
    """Factor a diagonal plus a positive low-rank update by QR of stacked roots.

    This exact method avoids forming the Gram matrix before factorization.
    """

    exact: ClassVar[bool] = True


@dataclass(frozen=True, kw_only=True)
class HagerHigham(Method):
    """Deterministic lower estimate of the induced 1-norm condition number.

    Five Hager iterations with Higham's alternating-vector safeguard. This is an
    estimate, not an exact condition number or a certified forward-error bound.
    """


def shift_sequence_length(values):
    if hasattr(values, "shape"):
        return int(values.shape[0]) if len(values.shape) == 1 else None
    return len(values) if isinstance(values, tuple) else None


def _shift_sequence(values):
    if hasattr(values, "shape"):
        if len(values.shape) > 1 or array_dtype(values).kind not in "iufc":
            raise ValueError("ADI shift arrays must be numeric scalars or one-dimensional")
        return values
    if isinstance(values, (tuple, list)):
        values = tuple(_shift_sequence(x) for x in values)
        if any(not isinstance(x, (int, float, complex)) for x in values):
            raise ValueError("ADI shifts must be scalars or one-dimensional sequences")
        return values
    if isinstance(values, Number) and np.isfinite(values):
        return values.item() if isinstance(values, np.generic) else values
    raise ValueError("ADI shifts must be finite real or complex numbers")


def _interval(interval):
    lo, hi = interval
    if not all(isinstance(x, Real) and isfinite(x) for x in (lo, hi)) or lo > hi:
        raise ValueError("ADI bounds must be finite, ordered real intervals")
    return float(lo), float(hi)


@dataclass(frozen=True, kw_only=True)
class ADI(_Iteration):
    """Solve a weighted Kronecker sum by alternating direction implicit iteration.

    Give (p, q) shifts for AX + XBᵀ = C, or bounds on the spectra of the
    two weighted axes A and B. The intervals for A and -B must be disjoint.
    Scalar shifts repeat up to max_iterations. Arrays supply one shift per step.
    """

    _minimum_iterations: ClassVar[int] = 1

    shifts: Any = None
    bounds: tuple[tuple[float, float], tuple[float, float]] | None = static(default=None)
    rtol: float | None = static(default=None)
    atol: float = static(default=0.0)
    max_iterations: int | None = static(default=None)

    def __post_init__(self):
        super().__post_init__()
        if self.shifts is not None and self.bounds is not None:
            raise ValueError("ADI shifts and bounds are mutually exclusive")
        if self.bounds is not None:
            left, right = map(_interval, self.bounds)
            if left[1] >= -right[1] and left[0] <= -right[0]:
                raise ValueError("ADI needs disjoint intervals for the spectra of A and -B")
            object.__setattr__(self, "bounds", (left, right))
        elif self.shifts is not None:
            p, q = map(_shift_sequence, self.shifts)
            lengths = {shift_sequence_length(x) for x in (p, q)} - {None}
            if 0 in lengths or len(lengths) > 1:
                raise ValueError("ADI shift arrays must be nonempty and have equal lengths")
            object.__setattr__(self, "shifts", (p, q))

    def _adjoint(self):
        def conjugate(values):
            if isinstance(values, tuple):
                return tuple(x.conjugate() for x in values)
            if hasattr(values, "shape"):
                return kernels.conj(values)
            return values.conjugate()

        if self.shifts is None:
            return self
        return replace(self, shifts=tuple(map(conjugate, self.shifts)))


@dataclass(frozen=True, kw_only=True)
class Arnoldi(_Iteration):
    """Keyed Arnoldi, with thick restarts when more than one cycle is requested.

    The subspace dimension defaults to min(n, max(20, 2k + 1)). Each cycle keeps a leading
    Schur block of at least k directions for the next. The residual tolerance is relative to
    the largest magnitude in the projected spectrum. Selection is by magnitude.
    """

    num_steps: int | None = static(default=None)
    num_cycles: int = static(default=1)
    rtol: float | None = static(default=None)

    def __post_init__(self):
        super().__post_init__()
        self._count("num_cycles")
        if self.num_steps is not None:
            self._count("num_steps")


@dataclass(frozen=True, kw_only=True)
class ArnoldiFunction(_Iteration):
    """Arnoldi approximation of f(A) b for an analytic f and a general square A.

    Builds an unrestarted, twice-orthogonalized Krylov basis Q for each
    right-hand side and returns Q f(Qᴴ A Q) Qᴴ b. Use it with a matrix function
    of a non-Hermitian operator, as in ``stx.apply(stx.expm(A), b,
    method=stx.methods.ArnoldiFunction())``; `stx.methods.LanczosFunction` is the Hermitian
    counterpart.

    Derivatives hold each basis Q fixed and differentiate Q f(Qᴴ A Q) Qᴴ b. In exact
    arithmetic this is the full Fréchet derivative for a complete basis. At partial
    dimension it is the derivative of the projected model, including at breakdown.

    In floating point the accuracy of this derivative depends on the spectrum and
    conditioning of Qᴴ A Q. It can be lost as `num_steps` grows, for complete and
    partial bases alike, and earlier in single precision or for nonnormal operators.
    Except in `exp_action` and `stx.linalg.phi_actions`, whose derivatives go through
    the matrix exponential, each derivative comes from Newton interpolation at the
    eigenvalues of Qᴴ A Q and is checked per right-hand side. A second evaluation
    perturbs the eigenvalues by ε‖Qᴴ A Q‖ and every divided difference by its possible
    rounding and underflow. The derivative is NaN if the change, together with the
    cancellation in the sum, exceeds √ε relative to the derivative itself. An error
    below ε min|f′| ‖E‖ ‖b‖ for a direction E is also accepted, since rounding E alone
    has that effect. If f and f′ are both below the smallest normal number at an
    eigenvalue, an error up to that number divided by ε is accepted as well. A
    derivative near or below these levels can therefore be finite without relative
    accuracy. The check estimates the conditioning from one perturbation and is not an
    error bound. It can reject an accurate derivative. It leaves the value and its
    `Status` unchanged, so `Status.OK` alone does not promise a finite derivative. If
    the derivative is NaN, take fewer steps or use double precision, or for the
    exponential use `exp_action`.

    Args:
        num_steps: The largest number of basis vectors per right-hand side.
        rtol: The stopping tolerance on the indicator, which compares successive
            projections and the projection defect. It estimates convergence
            without bounding forward error for nonnormal operators.
    """

    num_steps: int = static(default=30)
    rtol: float | None = static(default=None)

    def __post_init__(self):
        super().__post_init__()
        self._count("num_steps")


@dataclass(frozen=True, kw_only=True)
class LanczosFunction(_Iteration):
    """Hermitian Krylov action with full reorthogonalization.

    Compare successive projections against a relative tolerance `rtol`. An invariant
    Krylov space gives the exact action up to rounding.
    """

    num_steps: int = static(default=30)
    rtol: float | None = static(default=None)

    def __post_init__(self):
        super().__post_init__()
        self._count("num_steps")


def fixed_numbers(values, name):
    """Read finite static scalars as Python numbers, with real values as floats.

    A traced value or an array of a differentiable framework could carry a
    derivative that the static field would drop, so it is refused.
    """
    result = []
    for value in tuple(values):
        if isinstance(value, (bool, np.bool_)) or not isinstance(value, Complex):
            if hasattr(value, "dtype") or hasattr(value, "shape"):
                raise Unsupported(
                    f"{name} are fixed static numbers. Structax does not differentiate an "
                    "adaptive choice of them. Convert a concrete value with float() or "
                    "complex() to hold it fixed"
                )
            raise TypeError(f"{name} must be real or complex numbers")
        number = complex(value)
        if not (isfinite(number.real) and isfinite(number.imag)):
            raise ValueError(f"{name} must be finite")
        result.append(number if number.imag else number.real)
    return tuple(result)


@dataclass(frozen=True, kw_only=True)
class RationalKrylov(_Iteration):
    """Project every pole of a `stx.linalg.PartialFraction` onto one rational Krylov space.

    The basis of each right-hand side starts with b and continues with direct
    solves of (A − ξI) w = v, cycling through `poles`. One factorization per distinct
    ξ serves all of its steps. Each shifted system is then solved by Galerkin
    projection and its residual is checked on A against `rtol · ‖b‖ + atol`.

    Args:
        poles: The fixed shifts ξ. By default each pole of the fraction is used once,
            which spans the exact answer. A few shared shifts with more `num_steps` save
            factorizations when the fraction has many poles.
        num_steps: The number of solves per right-hand side, by default the number of
            distinct pole solves of the fraction.

    Examples:
        >>> a = stx.diag(np.array([1., 3.]))
        >>> r = stx.linalg.PartialFraction(poles=(-1., 0.), weights=(1., 1.))
        >>> method = stx.methods.RationalKrylov(poles=(-1.,), num_steps=1)
        >>> with stx.use_backend("numpy"):
        ...     x = stx.compute(stx.linalg.rational_action(a, np.ones(2), r, method=method))
        >>> np.testing.assert_allclose(x, [1.5, 7 / 12])
    """

    poles: tuple[complex, ...] = static(default=())
    num_steps: int | None = static(default=None)
    rtol: float | None = static(default=None)
    atol: float = static(default=0.0)

    def __post_init__(self):
        super().__post_init__()
        object.__setattr__(self, "poles", fixed_numbers(self.poles, "RationalKrylov poles"))
        if self.num_steps is not None:
            self._count("num_steps")


@dataclass(frozen=True, kw_only=True)
class TaylorExp(_Iteration):
    """Scaled Taylor action with at most max_terms terms at each of num_substeps substeps.

    With a structural norm bound the geometric tail controls each substep.
    Otherwise two consecutive Taylor terms provide the stopping estimate.
    """

    rtol: float | None = static(default=None)
    max_terms: int = static(default=40)
    num_substeps: int = static(default=1)

    def __post_init__(self):
        super().__post_init__()
        for name in ("max_terms", "num_substeps"):
            self._count(name)


@dataclass(frozen=True, kw_only=True)
class CyclicReduction(_Iteration):
    """Solve a block tridiagonal system in logarithmically many stages."""

    rtol: float | None = static(default=None)
    atol: float = static(default=0.0)

    def __post_init__(self):
        super().__post_init__()


@dataclass(frozen=True, kw_only=True)
class CirculantEmbedding(Method):
    """Verify an embedding of order ``2*size``. The default size is the Toeplitz order.

    Larger sizes zero-pad the unknown lags; they do not extend a covariance
    function. No size is guaranteed to have a positive embedding for every PD
    Toeplitz matrix. Use default sampling for an exact innovations root instead.
    """

    exact: ClassVar[bool] = True
    size: int | None = static(default=None)

    def __post_init__(self):
        if self.size is not None:
            self._count("size")


@dataclass(frozen=True, kw_only=True)
class GraphProbing(Method):
    """Use static sparsity to probe a main diagonal with one product per color.

    Exact for a direct operator under the supplied sparsity promise. For
    inv(A), supply A's graph for a Tang–Saad approximation. Use distance=2
    to separate vertices within two steps, and inner_method= for the probe solves.
    """

    rows: tuple[int, ...] = dataclass_field(metadata=STATIC_METADATA, kw_only=False)
    cols: tuple[int, ...] = dataclass_field(metadata=STATIC_METADATA, kw_only=False)
    distance: int = static(default=2)
    inner_method: Method | None = None

    def __post_init__(self):
        rows, cols = tuple(map(index, self.rows)), tuple(map(index, self.cols))
        if len(rows) != len(cols):
            raise ValueError("rows and cols must have the same length")
        if self.distance not in (1, 2):
            raise ValueError("distance must be 1 or 2")
        object.__setattr__(self, "rows", rows)
        object.__setattr__(self, "cols", cols)

    def describe(self):
        if len(self.rows) <= 12:
            return super().describe()
        solve = (
            f", inner_method={self.inner_method.describe()}"
            if self.inner_method is not None
            else ""
        )
        return f"stx.methods.GraphProbing(rows=..., cols=..., distance={self.distance}{solve})"


@dataclass(frozen=True, kw_only=True)
class BFGS(Method):
    """BFGS forward iterations with implicit derivatives of the exact final Hessian.

    ``inverse_scale`` is the positive initial inverse-Hessian scale.
    The full history is retained, bounded by ``max_iterations``.
    """

    inverse_scale: float = static(default=1.0)

    def __post_init__(self):
        self._real("inverse_scale", positive=True)


@dataclass(frozen=True, kw_only=True)
class LBFGS(BFGS):
    """BFGS with only the most recent ``history_size`` curvature pairs."""

    history_size: int = static(default=10)

    def __post_init__(self):
        super().__post_init__()
        self._count("history_size")


__all__ = [
    "CyclicReduction",
    "GraphProbing",
    "Nystrom",
    "PivotedCholesky",
    "BFGS",
    "LBFGS",
    "Method",
    "Auto",
    "CG",
    "MINRES",
    "GMRES",
    "BiCGSTAB",
    "LSMR",
    "Chebyshev",
    "FlexibleCG",
    "FlexibleGMRES",
    "BlockCG",
    "BlockGMRES",
    "ADI",
    "CirculantEmbedding",
    "QRCholesky",
    "IterativeRefinement",
    "Lanczos",
    "LOBPCG",
    "Arnoldi",
    "RandomizedSVD",
    "LanczosFunction",
    "ArnoldiFunction",
    "RationalKrylov",
    "TaylorExp",
    "Hutchinson",
    "HutchPP",
    "XTrace",
    "XDiag",
    "SLQ",
    "HagerHigham",
]

_register_kinds(Method)

PLAN_TYPES = (
    BFGS,
    LBFGS,
    Method,
    IterativeRefinement,
    Nystrom,
    PivotedCholesky,
    Auto,
    CG,
    MINRES,
    GMRES,
    LSMR,
    BiCGSTAB,
    Chebyshev,
    FlexibleCG,
    FlexibleGMRES,
    BlockCG,
    BlockGMRES,
    Lanczos,
    RandomizedSVD,
    LOBPCG,
    Hutchinson,
    HutchPP,
    XTrace,
    XDiag,
    SLQ,
    QRCholesky,
    HagerHigham,
    ADI,
    Arnoldi,
    ArnoldiFunction,
    LanczosFunction,
    RationalKrylov,
    TaylorExp,
    CyclicReduction,
    CirculantEmbedding,
    GraphProbing,
)
