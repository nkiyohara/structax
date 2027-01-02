"""What a backend provides."""

from collections.abc import Callable, Mapping
from contextlib import nullcontext
from dataclasses import dataclass
from sys import modules
from typing import Any, Protocol

import numpy as np
from array_api_compat import array_namespace as compat_namespace

from ..errors import Unsupported
from ..fields import PyTreeNode, static
from .array_api import any_subnormal as any_subnormal
from .array_api import complex_parts as complex_parts
from .array_api import component_abs as component_abs
from .array_api import inexact_routine as inexact_routine
from .array_api import is_zero as is_zero
from .array_api import sum_squares as sum_squares
from .array_api import working_dtype as working_dtype
from .table import Capability

Array = Any


def fft_scale(m: int, *, inverse: bool = False) -> float:
    """Divisor of the unnormalized DFT in exact mode, or √m for the unitary fallback."""
    if m <= 1:
        return 1.0
    if m & (m - 1):
        return m**0.5
    # Round √m up to a power of two to leave headroom in the forward spectrum.
    p = 2.0 ** (m.bit_length() // 2)
    return m / p if inverse else p


def fft_normalization(a, axis, inverse, exact):
    """Scale before the inverse sum to avoid overflow, after the forward to retain tiny lags."""
    if not exact:
        return a, "ortho", None
    m = int(a.shape[axis])
    if m > 1 and (m & (m - 1)) == 0:
        scale = 1 / fft_scale(m, inverse=inverse)
        if inverse:
            return a * scale, "forward", None
        return a, "backward", scale
    return a, "ortho", None


def is_torch_array(value):
    """Recognize tensor subclasses without importing an optional backend or tracing a cache."""
    torch = modules.get("torch")
    return torch is not None and isinstance(value, getattr(torch, "Tensor", ()))


def array_namespace(*arrays):
    """Use the Torch namespace directly when Dynamo traces a tensor computation."""
    if arrays and all(is_torch_array(a) for a in arrays):
        from array_api_compat import torch as xp

        return xp
    return compat_namespace(*arrays)


@dataclass(frozen=True)
class CachedFactors(PyTreeNode):
    """Opaque per-call state for implicit rules. Keep aliases across transforms.

    A solver can save a native tree with `capture` and recover it with
    `restore`. A flat SSA boundary already has unique, ordered registers.
    Only arrays are dynamic. No plan, callback or array goes into metadata.
    """

    arrays: tuple[Array, ...]
    structure: Any = static(default=None)
    indices: tuple[int, ...] = static(default=())

    @classmethod
    def capture(cls, backend, tree):
        leaves, structure = backend.tree_flatten(tree)
        positions = {}
        unique = []
        indices = []
        for leaf in leaves:
            if id(leaf) not in positions:
                positions[id(leaf)] = len(unique)
                unique.append(leaf)
            indices.append(positions[id(leaf)])
        return cls(tuple(unique), structure, tuple(indices))

    def restore(self):
        if self.structure is None:
            return self.arrays
        return self.structure.unflatten([self.arrays[i] for i in self.indices])


class Backend(Protocol):
    """Numerical routines for the kernels, and how to define a derivative."""

    name: str
    key_shape: tuple[int, ...] = ()
    key_dtype: type[np.integer] = np.int64
    shared_input_hint: str = ""

    @staticmethod
    def trace_inputs(build, inputs):
        """Run a pure query builder and report its storage dependencies."""
        from .provenance import direct_inputs

        return direct_inputs(build, inputs)

    @staticmethod
    def plan_static(plan, *args):
        return plan(*args)

    @staticmethod
    def prepare_binding(tree, count, call):
        """Bind a static layout at trace time when required by the compiler."""
        return None, call

    @staticmethod
    def checkpointed_repeat(step, initial, steps, *, group_size, groups):
        """Apply a state transition with a bounded recomputation schedule under AD."""
        for _ in range(int(steps)):
            initial = step(initial)
        return initial

    @staticmethod
    def map_slices(function, *arrays, count):
        """Evaluate independent slices, retaining every result field."""
        xp = array_namespace(arrays[0])
        rows = [function(*row) for row in zip(*arrays, strict=True)]
        return tuple(xp.stack(column) for column in zip(*rows, strict=True))

    @staticmethod
    def index_bounds(indices):
        return int(indices.min()), int(indices.max())

    @staticmethod
    def sum_dtype(dtype):
        return np.dtype("uint64" if dtype.kind == "u" else "int64")

    @staticmethod
    def mean_dtype(dtype):
        return np.dtype("float64" if dtype.itemsize >= 8 else "float32")

    @staticmethod
    def literal_source(value):
        return value.dtype

    execution: Capability

    @staticmethod
    def native_capability(name: str) -> Capability:
        """Modes and devices verified by the owner of a native routine."""
        raise NotImplementedError

    # The backend can attach custom derivatives to a converged solution.
    # Individual kernel and transform capabilities are checked separately.
    supports_implicit_ad: bool = False
    # The sparse kernels take a level schedule and run independent columns together.
    batches_elimination_levels: bool = False
    compiler: Callable | None = None

    @staticmethod
    def bind_host_input(value, dtype):
        """Bind host storage even when an identity fold leaves no kernel to do so."""
        return value

    @staticmethod
    def require_storage_dtype(dtype):
        """Reject a cast if the runtime would silently choose a different dtype."""
        return None

    @staticmethod
    def put_on_device(value, device):
        """Place a stored array or a host value on the target device."""
        raise NotImplementedError

    @staticmethod
    def synchronize(value):
        """Wait for the computation producing this value, if asynchronous."""
        return None

    @staticmethod
    def no_grad():
        """Suspend reverse recording for iterations with an implicit derivative."""
        return nullcontext()

    @property
    def default_dtype(self) -> Any:
        """The default real floating dtype of this backend."""

    @staticmethod
    def stop_gradient(x: Array, /) -> Array:
        """Return the same value with zero derivative through this operation."""
        return x

    @staticmethod
    def random_gamma(key: Array, concentration: Array, shape: tuple[int, ...], dtype: Any) -> Array:
        """Draw unit-scale gamma variates with the given concentration and output shape."""

    @staticmethod
    def is_compiling() -> bool:
        """Whether the backend is currently recording operations with its compiler."""
        return False

    @staticmethod
    def device_of(x: Array) -> Any:
        """The array's device, when known without reading array data."""
        return getattr(x, "device", None)

    @staticmethod
    def asarray(x: Any, *, like: Array = None, dtype: Any = None) -> Array:
        """Convert to a native array, using the reference placement where available."""

    def sample_key(self, key: Any, *, like: Array) -> Array:
        """Normalize a seed or native generator into a key for the supplied array."""
        return self.asarray(key, like=like)

    def accumulation_dtype(self, dtype, *, like: Array):
        """Use double precision for cancellation-sensitive sums when available."""
        return working_dtype(dtype, np.float64)

    @staticmethod
    def grid_coordinate(indices, dtype, stride, width):
        """Decode one digit of an unsigned or signed mixed-radix index."""
        coordinate = indices // dtype.type(stride)
        return coordinate if width is None else coordinate % dtype.type(width)

    def selection_indices(self, indices, largest, *, like):
        return self.place_indices(indices, like=like)

    def place_indices(self, indices: Array, *, like: Array) -> Array:
        """Keep host coordinates intact until bounds are checked on input binding."""
        return indices

    @staticmethod
    def polygamma(order: int, x: Array, /) -> Array:
        """Return an integer-order derivative of the digamma function."""

    @staticmethod
    def gammaln(x: Array, /) -> Array:
        """Return the log of the absolute value of gamma, elementwise."""

    @staticmethod
    def while_loop(predicate: Callable, body: Callable, state: Any, /) -> Any:
        """Apply `body` while `predicate(state)` holds."""
        while predicate(state):
            state = body(state)
        return state

    @staticmethod
    def cond(predicate: Array, yes: Callable, no: Callable, /) -> Any:
        """Evaluate one branch of a conditional on an array scalar."""
        return yes() if predicate else no()

    @staticmethod
    def is_differentiated(value: Any) -> bool:
        """Whether capturing a value would lose a derivative at a custom AD boundary."""
        return False

    @staticmethod
    def tree_flatten(tree: Any):
        """Return native leaves and a structure with an unflatten method."""
        raise Unsupported("This backend has no native tree registry")

    @staticmethod
    def tree_map(function: Callable, tree: Any, /, *rest: Any):
        """Transform corresponding leaves in the native registry's order."""
        raise Unsupported("This backend has no native tree map")

    @staticmethod
    def state_array(value: Any):
        """Accept one state leaf without converting arrays from a different backend."""
        raise Unsupported("This backend cannot transform state leaves")

    def map_leading(self, function, arguments, axes, *, count, like):
        """Map independent calls over specified leading axes, preserving shared arguments."""
        raise Unsupported(f"No native mapping on {self.name}")

    def split_args(self, tree: Any) -> tuple[Callable, tuple[Any, ...]]:
        """Return a restorer and the dynamic leaves of an argument tree."""
        raise Unsupported(f"Cannot split differentiable arguments on {self.name}")

    def cotangent_fill(self, tree: Any, fill: float) -> Any:
        """Fill inexact cotangents and supply the native zeros for exact leaves."""
        raise Unsupported(f"Cannot build cotangents on {self.name}")

    @staticmethod
    def associative_scan(combine: Callable, elements: tuple[Array, ...], /) -> tuple[Array, ...]:
        """Inclusive prefixes along the leading axis, with a balanced reduction tree."""
        xp = array_namespace(elements[0])

        def prefixes(arrays):
            n = arrays[0].shape[0]
            if n < 2:
                return arrays
            pairs = combine(tuple(a[: n - 1 : 2] for a in arrays), tuple(a[1::2] for a in arrays))
            odd = prefixes(pairs)
            even_tail = combine(
                tuple(a[: (n - 1) // 2] for a in odd), tuple(a[2::2] for a in arrays)
            )
            out = []
            for original, odd_part, even_part in zip(arrays, odd, even_tail, strict=True):
                even = xp.concat((original[:1], even_part), axis=0)
                interleaved = xp.stack((even[: n // 2], odd_part), axis=1).reshape(
                    (-1, *original.shape[1:])
                )
                out.append(xp.concat((interleaved, even[-1:]), axis=0) if n % 2 else interleaved)
            return tuple(out)

        return prefixes(elements)

    @staticmethod
    def precision_requirement(dtypes):
        """Return an explicit reason and remedy for unavailable working precision."""
        return None

    outlines: bool = False

    @staticmethod
    def outline(function):
        """Create a separate call target for one specialization."""
        return function

    @staticmethod
    def fori_loop(lower, upper, body, state):
        for i in range(lower, upper):
            state = body(i, state)
        return state

    @staticmethod
    def set_at(array, index, value):
        result = array.copy()
        result[index] = value
        return result

    @staticmethod
    def linear_solve(matvec, rhs, solve, transpose_solve, *, symmetric):
        return solve(matvec, rhs)

    kernels: Mapping[str, Callable[..., Any]]
    """The routine for each kernel, by the kernel's name. A kernel that takes regions
    receives them as functions. A missing name makes plans that need it fail at
    planning time, with the name in the message."""

    def kernel_requirement(self, name: str, dtypes: tuple[Any, ...]) -> str | None:
        """A static capability refusal, or None when this kernel accepts its dtypes."""
        lapack = {
            "cholesky",
            "lu",
            "solve_triangular",
            "eigh",
            "qr",
            "svd",
            "schur",
            "hessenberg",
            "sylvester_triangular",
        }
        if self.name in ("numpy", "torch") and name in lapack:
            # These adapters promote their floating operands together before LAPACK.
            # A half-precision factor with a float32 RHS is therefore supported.
            dtype = working_dtype(*dtypes)
            if isinstance(dtype, np.dtype) and dtype.name in ("float16", "bfloat16"):
                return (
                    f"{name} on the {self.name} backend requires float32 or higher precision; "
                    'use float32 inputs or Limits(working_dtype="float32")'
                )
        return None

    def batch_kernel(self, name, arrays, shapes, options, count):
        """Optional native leading-axis dispatch, with unbatched input shapes.

        Return NotImplemented to request scalar slices. NumPy uses this hook;
        transform backends map whole programs using their native vmap.
        """
        return NotImplemented

    def promote_inexact(self, *arrays: Array) -> tuple[Array, ...]:
        """Cast the operands of a composite to its declared inexact result type."""
        dtype = working_dtype(*(x.dtype for x in arrays))
        if dtype == "real":
            dtype = self.default_dtype
        return tuple(self.kernels["astype"](x, dtype=dtype) for x in arrays)

    def apply_jvp(self, value: Callable, tangent: Callable, *inputs: Array) -> tuple[Array, ...]:
        """Apply an array kernel with a differentiable linearization.

        Inputs are inexact arrays. The tangent takes (inputs, directions, outputs)
        and returns one direction per output, with None for exact outputs. AD
        backends transpose this linear map for reverse mode.
        """
        return value(*inputs)

    def mixed_guard(self, value, direction, invalid, *, directional_status):
        """Mask a scalar query's mixed gradient, retaining its source direction
        for backends that also transpose the mixed map.
        """
        return self.kernels["where"](invalid, float("nan"), value)

    def cache_factors(self, prepare: Callable, *arrays: Array) -> CachedFactors:
        """Hoist a flat array-producing routine outside equation-based AD.

        Neither tangents nor cotangents flow through this cache. Consumers
        supply the dependence on the original operands in their implicit rule.
        No factor or status is shared between calls.
        """
        fixed = self.implicit(
            prepare,
            vjp=lambda args, *_: (None,) * len(args),
            jvp=lambda args, directions, result: (None,) * len(result),
        )(*(self.stop_gradient(a) for a in arrays))
        return CachedFactors(tuple(fixed))

    def implicit(
        self,
        value: Callable,
        *,
        vjp: Callable,
        jvp: Callable | None = None,
        second: Callable | None = None,
    ) -> Callable:
        """A function computed by `value` whose derivatives are given, not traced.

        `vjp(arguments, result, cotangent)` returns the cotangents of `arguments`.
        An unseeded real or complex output may receive `None` as its cotangent.
        `second(arguments, result, cotangent, directions)` gives the directional
        change of the pullback at fixed cotangent, including all dependence on
        source arrays represented by saved factors. It is optional.
        `jvp(arguments, tangents, result)` returns the tangent of the result, shaped like
        the result, where a `None` leaf is a zero tangent; a backend without forward mode
        refuses it when it is used, not when it is given. This is
        the one place a derivative is defined, so no backend differentiates through a
        factorization or an iteration.
        Cotangents passed to `vjp` and returned by it are in the pairing Re⟨ȳ, dy⟩;
        the backend converts to and from its own convention.
        """

    def vjp(self, function: Callable, x: Any, cotangent: Any, *, has_aux: bool = False) -> Any:
        """The cotangent of `x` pulled back through `function`, by the backend's own
        reverse mode. Its input and result are cotangents in the pairing Re⟨ȳ, dy⟩.
        With `has_aux`, `function` returns (value, aux) and the result is (cotangents, aux)."""

    def jvp(self, function: Callable, x: Any, tangent: Any, *, like: Any = None) -> Any:
        """The derivative of `function` at `x` along `tangent`, by the backend's own
        forward mode. `like` provides the result structure for a zero derivative."""

    @staticmethod
    def grad(function: Callable, /) -> Callable:
        """Return a function differentiating a scalar result with respect to argument zero."""

    def output_spec(
        self, function: Callable, *arrays: Array, abstract_only: bool = False
    ) -> tuple[tuple[int, ...], np.dtype] | None:
        """The result shape and dtype of `function(*arrays)`.

        When `abstract_only` is true, return None if the backend needs an eager evaluation.
        """

    @staticmethod
    def certification_issue(value: Any) -> str | None:
        """Return a reason unless full precision arithmetic is available."""
        return "Unverified floating-point backend"

    @staticmethod
    def certification_matmul(a: np.ndarray, b: np.ndarray, like: Any) -> np.ndarray:
        """Multiply binary64 host operands on the device of like at full precision."""
        raise NotImplementedError

    @staticmethod
    def is_concrete(value: Any) -> bool:
        """Whether `value` holds numbers that can be read now, rather than being traced
        under a transformation. Decided from its type and storage alone, so asking never
        reads a traced value; printing a result asks before it shows a status."""

    @classmethod
    def check_traced_status(cls, status: Any, fail: Callable) -> None:
        """Call `fail` with the worst nonzero status when the traced computation runs."""
        raise TypeError(
            f"Cannot unwrap a traced result on {cls.name}. Return .value and .status instead."
        )

    @staticmethod
    def assert_status(status: Any, message: str, fail: Callable) -> None:
        """Assert that every status is zero, with the backend's runtime assertion."""
        ok = status == 0
        # An assert statement would disappear under python -O.
        if not (ok if isinstance(ok, bool) else ok.all()):
            raise AssertionError(message)

    def register(self, kind: type, data: tuple[str, ...], static: tuple[str, ...]) -> None:
        """Make instances of `kind` containers of arrays for the backend's
        transformations, with `data` fields as arrays and `static` fields as structure."""


def host_rounding_issue() -> str | None:
    """Probe tie breaking in both directions and gradual underflow on this thread."""
    with np.errstate(all="ignore"):
        for dtype, word in ((np.float32, np.uint32), (np.float64, np.uint64)):
            least: np.ndarray = np.array([1], dtype=word).view(dtype)
            if (least + least).view(word)[0] != 2:
                return "Unverified floating-point profile: subnormal flushing"
            one: np.ndarray = np.array([1, -1], dtype=dtype)
            half = np.finfo(dtype).eps * dtype(0.5)
            if not np.array_equal(one + one * half, one) or not np.array_equal(
                one + one * (3 * half), one + one * (4 * half)
            ):
                return "Unverified floating-point profile: expected round to nearest, ties to even"
    return None
