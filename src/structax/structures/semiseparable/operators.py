"""Semiseparable operator storage, constructors, and orientation helpers."""

from dataclasses import dataclass, replace
from typing import ClassVar

import numpy as np

from ... import kernels as k
from ...backends import canonical_dtype, register_kinds, snapshot, working_dtype
from ...fields import static
from ...ir import guard
from ...kernels.scans import length
from ...operators import Array, Leaf, Operator
from ...operators.helpers import array_input, promote_dtypes, static_size
from ...properties import Property, assume
from .algorithms import _apply, _cast, _diagonal_steps, _side_bound, _transpose, _transposed


@dataclass(frozen=True, repr=False, eq=False)
class Semiseparable(Leaf):
    """A diagonal and two strict triangles stored in generator form."""

    serializable: ClassVar[bool] = True
    supports_principal_slice: ClassVar[bool] = True

    diagonal: Array
    u: Array
    v: Array
    transitions: Array | None = None
    upper_u: Array | None = None
    upper_v: Array | None = None
    upper_transitions: Array | None = None
    chunk_size: int | None = static(default=None)

    def __post_init__(self):
        _validate(self.diagonal, self.u, self.v, self.transitions, self.chunk_size)
        if self.upper_u is not None and self.upper_v is not None:
            _validate(self.diagonal, self.upper_u, self.upper_v, self.upper_transitions, None)
        elif any(x is not None for x in (self.upper_u, self.upper_v, self.upper_transitions)):
            raise ValueError("supply both upper generators to specify the upper triangle")

    @property
    def shape(self):
        return (self.diagonal.shape[0],) * 2

    @property
    def dtype(self):
        return _dtype(self.diagonal, *self._lower(), *self._upper_storage())

    def _lower(self):
        return self.u, self.v, self.transitions

    def _upper_storage(self):
        return self.upper_u, self.upper_v, self.upper_transitions

    def _sides(self):
        lower = self._lower()
        upper = _orient(lower, "adjoint") if self.upper_u is None else self._upper_storage()
        return _orient(lower, self.orientation), _orient(upper, self.orientation)

    def _directions(self):
        return (reverse ^ _transposed(self) for reverse in (False, True))

    def matvec(self, x):
        return _apply(self, x)

    def has_specialized_apply(self) -> bool:
        return _diagonal_steps(self.transitions) or (
            self.upper_u is not None and _diagonal_steps(self.upper_transitions)
        )

    def norm_bound(self):
        dtype = working_dtype(self.dtype)
        lower = _side_bound(self._lower(), False, dtype)
        upper = lower if self.upper_u is None else _side_bound(self._upper_storage(), True, dtype)
        return length(_cast(self.diagonal, dtype)) + lower + upper

    def slice_principal(self, start: int, stop: int, valid):
        def sliced(x, lo=start, hi=stop):
            return None if x is None else guard(x[lo:hi], valid)

        return replace(
            self,
            diagonal=sliced(self.diagonal),
            u=sliced(self.u),
            v=sliced(self.v),
            transitions=sliced(self.transitions, start, max(start, stop - 1)),
            upper_u=sliced(self.upper_u),
            upper_v=sliced(self.upper_v),
            upper_transitions=sliced(self.upper_transitions, start, max(start, stop - 1)),
        )


@dataclass(frozen=True, repr=False, eq=False)
class SemiseparableTriangular(Leaf):
    """A triangular matrix stored as a diagonal and a strict-triangle recurrence."""

    serializable: ClassVar[bool] = True

    diagonal: Array
    u: Array
    v: Array
    transitions: Array | None = None
    lower: bool = static(default=True)
    chunk_size: int | None = static(default=None)

    directly_solvable: ClassVar[bool] = True

    def is_scalar_triangular(self) -> bool:
        return True

    def __post_init__(self):
        if not isinstance(self.lower, (bool, np.bool_)):
            raise TypeError("lower must be a static Boolean")
        _validate(self.diagonal, self.u, self.v, self.transitions, self.chunk_size)

    @property
    def shape(self):
        return (self.diagonal.shape[0],) * 2

    @property
    def dtype(self):
        return _dtype(self.diagonal, self.u, self.v, self.transitions)

    def _stored(self):
        return self.u, self.v, self.transitions

    def _sides(self):
        return (_orient(self._stored(), self.orientation),)

    def _directions(self):
        return (reverse ^ _transposed(self) for reverse in (not self.lower,))

    def matvec(self, x):
        return _apply(self, x)

    def has_specialized_apply(self) -> bool:
        return _diagonal_steps(self.transitions)

    def norm_bound(self):
        dtype = working_dtype(self.dtype)
        return length(_cast(self.diagonal, dtype)) + _side_bound(
            self._stored(), not self.lower, dtype
        )


def semiseparable(
    diagonal,
    u,
    v,
    transitions=None,
    *properties: Property,
    upper_u=None,
    upper_v=None,
    upper_transitions=None,
    chunk_size=None,
) -> Semiseparable:
    """Build a semiseparable matrix with generators of shape `(n, r)`.

    Below the diagonal, row i and column j give u[i]ᵀ A[i-1] … A[j] v[j].
    Above it, the optional upper generators use the same row and column indexing
    with the transitions in reverse traversal order. By default the upper triangle
    is the adjoint of the lower. Omitted transitions are identities.

    Long diagonal sweeps use a parallel scan on JAX accelerators. A `chunk_size`
    strictly between one and n batches the local work into blocks.
    """
    lower = _inputs(u, v, transitions)
    upper = _inputs(upper_u, upper_v, upper_transitions)
    result = Semiseparable(array_input(diagonal, 1), *lower, *upper, chunk_size=chunk_size)
    return assume(result, *properties) if properties else result


def semiseparable_triangular(
    diagonal, u, v, transitions=None, *, lower=True, chunk_size=None
) -> SemiseparableTriangular:
    """Build a triangular matrix using the corresponding side of `semiseparable`."""
    return SemiseparableTriangular(
        array_input(diagonal, 1), *_inputs(u, v, transitions), lower=lower, chunk_size=chunk_size
    )


def causal_ssm(
    a, b, c, d=None, *, chunk_size=None
) -> "SemiseparableTriangular | BlockSemiseparable":
    """Build the causal state-space map with input b, output c and direct term d.

    The state starts at zero. The transition can include the unused step into
    the first row, or start with the step from row zero to row one.
    Matrix generators B:(T,r,p) and C:(T,q,r) select the pre-update
    vector recurrence documented by `BlockSemiseparable`, with D as the
    entire diagonal block. Scalar generators retain their updated-state convention.
    """
    if len(np.shape(b)) == 3:
        return block_causal_ssm(a, b, c, d)
    c, b, a = _inputs(c, b, a)
    n = b.shape[0]
    if a is not None and a.shape[0] == n:
        a = a[1:]
    dtype = _dtype(b, c)
    diagonal = k.sum(_cast(c, dtype) * _cast(b, dtype), axis=1)
    if d is not None:
        shape = np.shape(d)
        if shape not in ((), (n,)):
            raise ValueError("the direct term must be scalar or have one entry per step")
        direct = d if type(d) in (int, float, complex) else array_input(d, len(shape))
        diagonal = k.add(diagonal, direct)
    return SemiseparableTriangular(diagonal, c, b, a, chunk_size=chunk_size)


def _inputs(u, v, transitions):
    if transitions is not None:
        transitions = array_input(transitions, len(np.shape(transitions)))
    return tuple(array_input(x, 2) if x is not None else None for x in (u, v)) + (transitions,)


def _validate(diagonal, u, v, transitions, chunk_size):
    if len(diagonal.shape) != 1 or u is None or v is None or len(u.shape) != 2:
        raise ValueError("expected a vector diagonal and two matrix generators")
    n, rank = map(int, u.shape)
    if v.shape != u.shape or diagonal.shape != (n,):
        raise ValueError("the generators must have matching shape (n, rank)")
    if transitions is not None and transitions.shape not in (
        (max(0, n - 1), rank),
        (max(0, n - 1), rank, rank),
    ):
        raise ValueError("transitions must have shape (n - 1, rank) or (n - 1, rank, rank)")
    if chunk_size is not None and not static_size(chunk_size, "chunk_size"):
        raise ValueError("chunk_size must be positive")


def _dtype(*arrays):
    return promote_dtypes(*(canonical_dtype(x) for x in arrays if x is not None))


def _orient(generators, orientation):
    u, v, transitions = generators
    if orientation in ("transpose", "adjoint"):
        u, v = v, u
        if transitions is not None and len(transitions.shape) == 3:
            transitions = _transpose(transitions)
    if orientation in ("conjugate", "adjoint"):
        return tuple(k.conj(x) if x is not None else None for x in (u, v, transitions))
    return u, v, transitions


@dataclass(frozen=True, repr=False, eq=False)
class BlockSemiseparable(Leaf):
    """Causal block map y[t] = C[t] s[t] + D[t] x[t].

    s[0] = 0 and s[t+1] = A[t] s[t] + B[t] x[t]. Coordinates are
    time-major: reshape (T*p, k) to (T, p, k), including for a single RHS.
    Unlike the historical scalar constructor, D is the entire diagonal block.
    """

    transitions: Array
    b: Array
    c: Array
    d: Array
    serializable: ClassVar[bool] = True

    def __post_init__(self):
        if any(len(x.shape) != 3 for x in (self.transitions, self.b, self.c, self.d)):
            raise ValueError("block state parameters must have a leading time dimension")
        n, r, p = self.b.shape
        q = self.c.shape[1]
        if (
            self.transitions.shape != (n, r, r)
            or self.c.shape != (n, q, r)
            or self.d.shape != (n, q, p)
        ):
            raise ValueError("expected A:(T,r,r), B:(T,r,p), C:(T,q,r), D:(T,q,p)")

    @property
    def shape(self):
        n, _, p = self.b.shape
        q = self.c.shape[1]
        return (n * p, n * q) if _transposed(self) else (n * q, n * p)

    @property
    def dtype(self):
        return _dtype(self.transitions, self.b, self.c, self.d)

    def is_directly_solvable(self):
        return self.b.shape[2] == self.c.shape[1]

    def matvec(self, x):
        from .algorithms import block_action

        return block_action(self, x)

    def norm_bound(self):
        # Absolute action on ones bounds every row sum; the row-sum vector's
        # Euclidean norm bounds the Frobenius and hence spectral norm.
        dtype = working_dtype(self.dtype)
        absolute = replace(
            self,
            transitions=k.abs(self.transitions),
            b=k.abs(self.b),
            c=k.abs(self.c),
            d=k.abs(self.d),
        )
        ones = k.ones((self.shape[1],), dtype=dtype, like=self.b)
        return length(absolute.matvec(ones))


def block_causal_ssm(a, b, c, d=None) -> BlockSemiseparable:
    """Build the pre-update vector state recurrence with time-major coordinates.

    A has T transitions (the final outgoing transition is unused by outputs).
    A may also have T-1 transitions, in which case the final step is zero.
    Missing D means zero; a scalar D means a scaled rectangular identity.
    """
    b, c = array_input(b, 3), array_input(c, 3)
    n, r, p = b.shape
    q = c.shape[1]
    dtype = _dtype(b, c)
    if a is None:
        unit = k.one_hot(k.arange(b, n=r), n=r, dtype=dtype)
        a = k.broadcast_to(unit, shape=(n, r, r))
    else:
        a = array_input(a, len(np.shape(a)))
        dtype = _dtype(a, b, c)
        if len(a.shape) == 2:
            unit = k.one_hot(k.arange(b, n=r), n=r, dtype=dtype)
            a = a[:, :, None] * unit
        if a.shape[0] == max(0, n - 1) and n:
            a = k.pad(a, after=1)
    if isinstance(d, Operator):
        unit = k.one_hot(k.arange(b, n=p), n=p, dtype=working_dtype(d.dtype, dtype))
        d = d.matvec(unit)
    if d is not None and type(d) not in (int, float, complex) and len(np.shape(d)) == 0:
        scalar = array_input(d, 0)
        dtype = _dtype(b, c, a, scalar)
        unit = k.one_hot(k.arange(b, n=q), n=p, dtype=dtype)
        d = unit * scalar
    if d is None or type(d) in (int, float, complex):
        if type(d) is complex:
            dtype = promote_dtypes(dtype, np.dtype("complex128"))
        unit = k.one_hot(k.arange(b, n=q), n=p, dtype=dtype)
        d = k.broadcast_to(unit * (0 if d is None else d), shape=(n, q, p))
    else:
        d = array_input(d, len(np.shape(d)))
        if len(d.shape) == 2:
            d = k.broadcast_to(d, shape=(n, q, p))
    return BlockSemiseparable(*(snapshot(x) for x in (a, b, c, d)))


@dataclass(frozen=True, repr=False, eq=False)
class SemiseparableQR(Leaf):
    """Orthogonal band factors and the source used for independent residual checks."""

    source: Semiseparable
    upper: Array
    cosine: Array
    sine: Array
    stride: int = static()
    directly_solvable: ClassVar[bool] = True
    serializable: ClassVar[bool] = True

    @property
    def shape(self):
        return self.source.shape

    @property
    def dtype(self):
        return canonical_dtype(self.upper)

    def matvec(self, x):
        return self.in_orientation(self.source).matvec(x)

    def norm_bound(self):
        return self.source.norm_bound()


register_kinds()
