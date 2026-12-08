"""Row-wise tensor products, represented by their two stored factors."""

from dataclasses import dataclass

from .. import kernels as k
from ..backends import canonical_dtype, working_dtype
from .base import Leaf
from .expressions import column_norm_product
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
        rows = column_norm_product((k.transpose(left), k.transpose(right)))
        return column_norm_product((rows,))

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
    """The row-wise Kronecker (face-splitting) product of two matrices.

    Row i of the result is ``left[i] ⊗ right[i]``, so the right factor's column is
    the fastest varying output coordinate. The operator stores only the two input
    arrays; neither its action nor its adjoint forms the product.

    Args:
        left: An N × d1 array.
        right: An N × d2 array with the same number of rows.

    Returns:
        A `RowwiseKron` operator of shape ``(N, d1 * d2)``.

    Raises:
        ValueError: If the factors have different numbers of rows.
    """
    left, right = array_input(left, 2), array_input(right, 2)
    if left.shape[0] != right.shape[0]:
        raise ValueError("rowwise_kron factors must have the same number of rows")
    return RowwiseKron(left, right)
