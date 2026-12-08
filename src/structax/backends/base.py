"""What a backend provides."""

from collections.abc import Callable, Mapping
from functools import wraps
from typing import Any, Protocol

import numpy as np

Array = Any


def working_dtype(*types):
    """The dtype a computation on values of these dtypes works in. Integers alone work
    in float64 when any is 64 bits wide, else in the backend's default real dtype; an
    integer meeting an inexact dtype takes the inexact one; inexact dtypes promote as
    usual, complex kept. With no sized input, the "real" or "complex" token."""
    sized = []
    complex_result = False
    for source in types:
        if source is None or isinstance(source, str) and source in ("real", "complex"):
            complex_result |= source == "complex"
        elif type(source) in (bool, int, float, complex):
            complex_result |= type(source) is complex
        else:
            sized.append(np.dtype(source))
    floating = [dtype for dtype in sized if dtype.kind in "fc"]
    if floating:
        dtype = np.result_type(*floating)
    elif any(dtype.kind in "iu" and dtype.itemsize >= 8 for dtype in sized):
        dtype = np.dtype(np.float64)
    else:
        return "complex" if complex_result else "real"
    return np.promote_types(dtype, np.complex64) if complex_result else dtype


def inexact_routine(function, *, dtype_of, cast, default, positions=None):
    @wraps(function)
    def run(*args, **options):
        positions_to_cast = range(len(args)) if positions is None else positions
        data = [args[i] for i in positions_to_cast]
        types = [dtype_of(x.dtype) if hasattr(x, "dtype") else x for x in data]
        dtype = working_dtype(*types)
        if isinstance(dtype, str):
            dtype = np.promote_types(default(), np.complex64) if dtype == "complex" else default()
        like = next((x for x in data if hasattr(x, "dtype")), None)
        converted = list(args)
        for i, source in zip(positions_to_cast, types, strict=True):
            if not isinstance(source, np.dtype) or source != dtype:
                converted[i] = cast(args[i], dtype, like)
        return function(*converted, **options)

    return run


def component_abs(xp, x):
    real = xp.abs(x.real)
    if xp.isdtype(x.dtype, "complex floating"):
        return xp.maximum(real, xp.abs(x.imag))
    return real


def sum_squares(xp, x):
    def dot(v):
        return xp.einsum("i...,i...->...", v, v)

    if xp.isdtype(x.dtype, "complex floating"):
        return dot(x.real) + dot(x.imag)
    return dot(x)


class Backend(Protocol):
    """Numerical routines for the kernels, and how to define a derivative."""

    name: str

    @property
    def default_dtype(self) -> Any:
        """The default real floating dtype of this backend."""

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

    def implicit(self, value: Callable, *, vjp: Callable, jvp: Callable | None = None) -> Callable:
        """A function computed by `value` whose derivatives are given, not traced.

        `vjp(arguments, result, cotangent)` returns the cotangents of `arguments`.
        An unseeded real or complex output may receive `None` as its cotangent.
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

    def jvp(self, function: Callable, x: Any, tangent: Any) -> Any:
        """The derivative of `function` at `x` along `tangent`, by the backend's own
        forward mode: the action of the Jacobian of a user's function."""

    def output_spec(self, function: Callable, *arrays: Array) -> tuple[tuple[int, ...], np.dtype]:
        """The shape and dtype of `function(*arrays)`, learned without computing it where
        the backend can trace abstractly (JAX); PyTorch learns them by one evaluation."""

    def is_concrete(self, value: Any) -> bool:
        """Whether `value` holds numbers that can be read now, rather than being traced
        under a transformation. Decided from its type and storage alone, so asking never
        reads a traced value; printing a result asks before it shows a status."""

    def check_traced_status(self, status: Any, fail: Callable) -> None:
        """Call `fail` with the worst nonzero status when the traced computation runs."""
        raise TypeError(
            f"Cannot unwrap a traced result on {self.name}. Return .value and .status instead."
        )

    def register(self, kind: type, data: tuple[str, ...], static: tuple[str, ...]) -> None:
        """Make instances of `kind` containers of arrays for the backend's
        transformations, with `data` fields as arrays and `static` fields as structure."""
