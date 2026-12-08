"""Row-wise tensor products, represented by their two stored factors."""

from dataclasses import dataclass

from .. import kernels as k
from ..backends import canonical_dtype, working_dtype
from .base import Leaf
from .helpers import Array, array_input, promote_dtypes


@dataclass(frozen=True, repr=False, eq=False)
class RowwiseKron(Leaf):
    """The matrix with row i equal to ``left[i] ⊗ right[i]``.

    Actions contract the reshaped argument against each factor. Neither the
    forward nor the adjoint action constructs the row-wise tensor product.
    """

    left: Array
    right: Array
    serializable = True

    @property
    def shape(self):
        return self._size((self.left.shape[0], self.left.shape[1] * self.right.shape[1]))

    @property
    def dtype(self):
        return promote_dtypes(canonical_dtype(self.left), canonical_dtype(self.right))

    def norm_bound(self):
        dtype = working_dtype(self.dtype)
        left, right = k.astype(self.left, dtype=dtype), k.astype(self.right, dtype=dtype)
        rows = k.sum(k.real(k.conj(left) * left), axis=1) * k.sum(
            k.real(k.conj(right) * right), axis=1
        )
        return k.sqrt(k.sum(rows))

    def matvec(self, x):
        left, right = self.left, self.right
        if self.orientation in ("adjoint", "conjugate"):
            left, right = k.conj(left), k.conj(right)
        n, d1, d2 = left.shape[0], left.shape[1], right.shape[1]
        columns = x.shape[1] if x.ndim == 2 else 1
        if self.orientation in ("transpose", "adjoint"):
            weighted = right[:, :, None] * k.reshape(x, shape=(n, 1, columns))
            result = k.matmul(k.transpose(left), k.reshape(weighted, shape=(n, d2 * columns)))
            return k.reshape(result, shape=(d1 * d2, *x.shape[1:]))
        intermediate = k.matmul(left, k.reshape(x, shape=(d1, d2 * columns)))
        result = k.sum(k.reshape(intermediate, shape=(n, d2, columns)) * right[:, :, None], axis=1)
        return k.reshape(result, shape=(n, *x.shape[1:]))


def rowwise_kron(left: Array, right: Array) -> RowwiseKron:
    """Row-wise tensor product of two matrices with the same number of rows.

    The result has shape ``(N, d1 * d2)`` and stores only the two input arrays.
    The right factor's column is the fastest varying output coordinate.
    """
    left, right = array_input(left, 2), array_input(right, 2)
    if left.shape[0] != right.shape[0]:
        raise ValueError("rowwise_kron factors must have the same number of rows")
    return RowwiseKron(left, right)
