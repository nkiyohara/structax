"""Structured matrix constructors with a tensor boundary."""

from collections.abc import Sequence
from operator import index

from ..operators.helpers import array_input, static_size
from .network import TensorNetwork
from .nodes import Wire
from .space import Axis, Signature, TensorSpace


def axis_permutation(shape: Sequence[int], axes: Sequence[int]) -> TensorNetwork:
    """Permute tensor axes after reshaping a vector to ``shape`` in row-major order.

    The result is a square orthogonal operator of order ``prod(shape)``. Applying
    it uses only reshape and transpose, including for multiple right-hand sides.
    For example, ``axis_permutation((4, 4), (1, 0))`` is the commutation matrix.

    Args:
        shape: The static tensor shape of the input vector.
        axes: Every axis of `shape` exactly once, in the output order, as for
            ``transpose``. Negative axes count from the end.

    Returns:
        The operator taking ``x`` to ``x.reshape(shape).transpose(axes).ravel()``.

    Raises:
        ValueError: If `axes` is not a permutation of the tensor axes.
    """
    shape = tuple(static_size(d, "tensor dimension") for d in shape)
    axes = tuple(index(axis) for axis in axes)
    rank = len(shape)
    if len(axes) != rank or any(axis < -rank or axis >= rank for axis in axes):
        raise ValueError("axes must be a permutation of the tensor axes")
    axes = tuple(axis % rank for axis in axes)
    if len(set(axes)) != rank:
        raise ValueError("axes must be a permutation of the tensor axes")
    return TensorNetwork((), tuple(Wire(Axis(n)) for n in shape), axes, tuple(range(rank)))


def rowwise_kron(left, right) -> TensorNetwork:
    """Return the matrix whose ith row is the Kronecker product of the two ith rows."""

    def matrix(value):
        value = array_input(value, 2)
        m, n = value.shape
        return TensorNetwork.from_array(
            value,
            signature=Signature(inputs=TensorSpace((Axis(n),)), outputs=TensorSpace((Axis(m),))),
        )

    return matrix(left).rowwise_kron(matrix(right))
