"""Fixed-seed CountSketch and sparse Johnson–Lindenstrauss operators."""

from dataclasses import dataclass
from math import sqrt
from typing import ClassVar

import numpy as np

from ... import kernels
from ...backends import (
    arithmetic_dtype,
    backend_of,
    canonical_dtype,
    is_device_array,
    query_key,
    register_kinds,
)
from ...backends.arrays import concrete_seed, place_sketch
from ...fields import static
from ...kernels import streams
from ...operators import Array, DType, Leaf, Operator
from ...operators.helpers import action_input, static_size


@dataclass(frozen=True, repr=False, eq=False)
class SparseSketch(Leaf):
    """Independent signed row buckets stored by column.

    ``Structax.WaveletSketch.sparse_sketch_adjoint`` proves the scatter/gather identity.
    """

    _serializable: ClassVar[bool] = True

    buckets: Array
    signs: Array
    size: tuple[int, int] = static()
    scalar_type: DType = static(default="real", kw_only=True)

    @property
    def shape(self):
        return self._size(self.size)

    @property
    def dtype(self):
        return self.scalar_type

    @property
    def num_nonzeros_per_column(self):
        return self.buckets.shape[1]

    def norm_bound(self):
        # Each column has unit norm, so the Frobenius norm bounds the action.
        return kernels.constant(value=sqrt(self.size[1]), dtype="real")

    def matvec(self, x):
        x = action_input(self, x)
        rows, cols = self.size
        weights = kernels.astype(self.signs, dtype=canonical_dtype(x))
        if self.num_nonzeros_per_column != 1:
            weights = weights * (1 / sqrt(self.num_nonzeros_per_column))
        if len(x.shape) == 2:
            weights = weights[:, :, None]
        if self.orientation in ("transpose", "adjoint"):
            return kernels.sum(weights * kernels.gather(x, self.buckets), axis=1)
        values = kernels.reshape(
            weights * x[:, None], shape=(cols * self.num_nonzeros_per_column, *x.shape[1:])
        )
        buckets = kernels.reshape(self.buckets, shape=(cols * self.num_nonzeros_per_column,))
        return kernels.scatter_add(values, buckets, n=rows)


def sparse_sketch(
    shape: tuple[int, int],
    *,
    key: int | Array,
    num_nonzeros_per_column: int = 1,
    dtype: DType | None = None,
) -> Operator:
    """A sparse random sign embedding with ``num_nonzeros_per_column`` nonzeros per column.

    Each column picks ``num_nonzeros_per_column`` distinct rows uniformly and gives them
    independent signs of magnitude ``1 / sqrt(num_nonzeros_per_column)``. A single entry per
    column yields CountSketch. The draw happens once, at construction, so the same
    operator can be reused inside transformations.

    Args:
        shape: The static pair ``(rows, cols)``: the sketch maps 𝔽^cols to 𝔽^rows.
        key: A concrete integer seed or backend random key. The stored arrays
            follow the key's backend, or the selected backend for an integer seed.
        num_nonzeros_per_column: Nonzeros per column, between 1 and ``rows``.
        dtype: A floating or complex dtype. By default the sketch takes its dtype
            from what it meets.

    Raises:
        ValueError: If `num_nonzeros_per_column` is out of range.
        TypeError: If `key` is neither an integer seed nor a single backend key.
    """
    rows, cols = shape
    rows = static_size(rows, "sketch rows")
    cols = static_size(cols, "sketch columns")
    num_nonzeros_per_column = static_size(num_nonzeros_per_column, "sketch num_nonzeros_per_column")
    if not 1 <= num_nonzeros_per_column <= rows:
        raise ValueError("sketch num_nonzeros_per_column must be between 1 and the number of rows")
    scalar_type = "real" if dtype is None else arithmetic_dtype(dtype)
    if scalar_type != "real" and scalar_type.kind not in "fc":
        raise TypeError("sketch dtype must be floating or complex")

    if not isinstance(key, (int, np.integer)):
        key = query_key(key, None)
    seed = concrete_seed(key)
    backend = backend_of(key) if is_device_array(key) else backend_of()
    sequence = np.random.SeedSequence(seed, spawn_key=(streams.SPARSE_SKETCH,))
    bucket_seed, sign_seed = sequence.spawn(2)
    bucket_rng = np.random.default_rng(bucket_seed)
    index_type = np.int32 if rows - 1 <= np.iinfo(np.int32).max else np.int64
    if num_nonzeros_per_column == 1:
        buckets = bucket_rng.integers(rows, size=(cols, 1), dtype=index_type)
    else:
        buckets = np.empty((cols, num_nonzeros_per_column), dtype=index_type)
        for column in buckets:
            column[:] = bucket_rng.choice(rows, size=num_nonzeros_per_column, replace=False)
    signs = 2 * np.random.default_rng(sign_seed).integers(2, size=buckets.shape, dtype=np.int8) - 1

    buckets, signs = place_sketch(backend, key, buckets, signs)
    return SparseSketch(buckets, signs, (rows, cols), scalar_type=scalar_type)


register_kinds(SparseSketch)
