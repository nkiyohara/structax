"""Triangular tensor equations without a full Kronecker matrix."""

from math import prod

from .declare import inexact, kernel
from .library import Kernels


def _result(rhs, shift, *axes, product=False):
    if rhs.shape[0] != prod(t.shape[0] for t in axes):
        raise ValueError("Tensor axes must match the right-hand side")
    return (rhs.shape, inexact(rhs, shift, *axes)), (rhs.shape[1:], bool)


def _work(rhs, shift, *axes, product=False):
    n = prod(t.shape[0] for t in axes)
    columns = prod(rhs.shape[1:])
    if product:
        return n**2 * (len(axes) + 2 * columns) + 8 * n
    return 2 * n * sum(t.shape[0] for t in axes) * columns + 8 * n


@kernel(
    result=_result,
    flops=_work,
    memory=lambda rhs, shift, *axes, **_: 3 * prod(rhs.shape) + (len(axes) + 8) * rhs.shape[0],
)
def kron_multi_triangular(rhs, shift, *axes, product=False):
    """Solve a shifted sum or product of upper triangular tensor factors.

    Weights are absorbed into the factors. Return the solution and a finite,
    separated-pivot predicate per RHS column. Storage is linear in the RHS.
    """


@kernel(result=lambda a: (a.shape, inexact(a)), flops=lambda a: 30 * a.shape[0] ** 3)
def kron_axis_exponential(a):
    """Evaluate an axis exponential directly for an independent residual action."""


KERNELS = Kernels(
    kron_multi_triangular,
    kron_axis_exponential,
)
