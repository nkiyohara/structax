"""Rectangular polar factors and scalar functions of singular values."""

from collections.abc import Callable
from functools import partial

import numpy as np

from .. import kernels
from ..operators import MatrixFunction, Operator, SingularValueFunction
from .matrix_functions import (
    coshm,
    cosm,
    expm,
    fractional_matrix_power,
    logm,
    matrix_function,
    sinhm,
    sinm,
    sqrtm,
    tanhm,
)
from .matrix_functions.scalar import _map_nodes


def singular_value_function(a: Operator, fn: MatrixFunction | Callable) -> Operator:
    """The operator U diag(f(s)) Vᴴ, from the thin SVD A = U diag(s) Vᴴ.

    This applies f to the singular values and keeps the singular vectors. A
    rectangular or singular input requires f(0) = 0, so that the result does not
    depend on the choice of basis for the null spaces. `polar` is the case f = 1
    on the retained singular values.

    Args:
        a: Any operator, square or rectangular.
        fn: The scalar map f, real on real arguments. Pass a `stx.linalg.matrix_function`
            descriptor, a built-in matrix function such as `stx.linalg.sqrtm` or `stx.linalg.tanhm`,
            `stx.linalg.fractional_matrix_power` with exponent
            bound as ``partial(stx.linalg.fractional_matrix_power, p=2)``,
            or an elementwise callback written with Structax kernels.

    Returns:
        A lazy operator of the shape of `a`.

    Raises:
        TypeError: If `fn` is noncallable or `stx.linalg.fractional_matrix_power`
            without an exponent.
    """
    if fn in (sqrtm, expm, logm, kernels.sqrt, kernels.exp, kernels.log, np.sqrt, np.exp, np.log):
        fn = MatrixFunction(fn.__name__.removesuffix("m") + "m")
    elif isinstance(fn, np.ufunc) and fn in (np.cos, np.cosh, np.sin, np.sinh, np.tanh):
        fn = {np.cos: cosm, np.cosh: coshm, np.sin: sinm, np.sinh: sinhm, np.tanh: tanhm}[fn]
    elif isinstance(fn, partial) and fn.func is fractional_matrix_power and not fn.args:
        fn = MatrixFunction("fractional_matrix_power", fn.keywords.get("p"))
    elif fn is fractional_matrix_power:
        raise TypeError(
            "bind the power exponent with functools.partial(fractional_matrix_power, p=...)"
        )
    elif not isinstance(fn, MatrixFunction):
        if not callable(fn):
            raise TypeError("expected a scalar function")
        fn = matrix_function(getattr(fn, "__name__", "scalar"), fn)
    return SingularValueFunction(a, function=fn)


def singular_nodes(a, nodes):
    """Domain-checked real scalar images in singular coordinates."""
    _, mapped, allowed, finite = _map_nodes(a, nodes)
    mapped = mapped + 0 * nodes
    return kernels.real(mapped), allowed & kernels.eq(kernels.imag(mapped), 0), finite


__all__ = ["singular_value_function"]
