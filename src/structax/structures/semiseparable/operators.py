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
from ...queries import Query, apply, working_precision
from .algorithms import (
    DiagonalLowRank,
    _apply,
    _cast,
    _diagonal_steps,
    _side_bound,
    _transpose,
    _transposed,
    transition_map,
)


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
        return (
            isinstance(self.transitions, DiagonalLowRank)
            or _diagonal_steps(self.transitions)
            or (self.upper_u is not None and _diagonal_steps(self.upper_transitions))
        )

    def norm_bound(self):
        dtype = working_dtype(self.dtype)
        lower = _side_bound(self._lower(), False, dtype)
        upper = lower if self.upper_u is None else _side_bound(self._upper_storage(), True, dtype)
        return length(_cast(self.diagonal, dtype)) + lower + upper

    def slice_principal(self, start: int, stop: int, valid):
        def sliced(x, lo=start, hi=stop):
            return transition_map(lambda a: guard(a[lo:hi], valid), x)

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
    initial_transition: Array | None = None

    directly_solvable: ClassVar[bool] = True

    def is_scalar_triangular(self) -> bool:
        return True

    def __post_init__(self):
        if not isinstance(self.lower, (bool, np.bool_)):
            raise TypeError("lower must be a static Boolean")
        _validate(self.diagonal, self.u, self.v, self.transitions, self.chunk_size)
        rank = self.u.shape[1]
        if self.initial_transition is not None and self.initial_transition.shape not in (
            (1, rank),
            (1, rank, rank),
        ):
            raise ValueError("initial_transition must store one transition of the state dimension")

    @property
    def shape(self):
        return (self.diagonal.shape[0],) * 2

    @property
    def dtype(self):
        return _dtype(self.diagonal, self.u, self.v, self.transitions, self.initial_transition)

    def _stored(self):
        return self.u, self.v, self.transitions

    def _sides(self):
        return (_orient(self._stored(), self.orientation),)

    def _directions(self):
        return (reverse ^ _transposed(self) for reverse in (not self.lower,))

    def matvec(self, x):
        return _apply(self, x)

    def has_specialized_apply(self) -> bool:
        return isinstance(self.transitions, DiagonalLowRank) or _diagonal_steps(self.transitions)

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

    Ordinary application starts at zero. The transition can include the step into
    the first row, or start with the step from row zero to row one.
    Matrix generators B:(T,r,p) and C:(T,q,r) select the pre-update
    vector recurrence documented by `BlockSemiseparable`, with D as the
    entire diagonal block. Scalar generators retain their updated-state convention.
    """
    if len(np.shape(b)) == 3:
        return block_causal_ssm(a, b, c, d)
    c, b, a = _inputs(c, b, a)
    n = b.shape[0]
    first = None
    if a is not None and a.shape[0] == n and n:
        first = transition_map(lambda x: x[:1], a)
        a = transition_map(lambda x: x[1:], a)
    dtype = _dtype(b, c)
    diagonal = k.sum(_cast(c, dtype) * _cast(b, dtype), axis=1)
    if d is not None:
        shape = np.shape(d)
        if shape not in ((), (n,)):
            raise ValueError("the direct term must be scalar or have one entry per step")
        direct = d if type(d) in (int, float, complex) else array_input(d, len(shape))
        diagonal = k.add(diagonal, direct)
    return SemiseparableTriangular(
        diagonal, c, b, a, chunk_size=chunk_size, initial_transition=first
    )


def diagonal_low_rank(diagonal, left, right) -> DiagonalLowRank:
    """Store A[t] = diag(diagonal[t]) − left[t] right[t]ᴴ without dense expansion.

    Rank-one factors may have shape (steps, state); higher ranks have shape
    (steps, state, rank). No invertibility or sign assumption is made.
    """
    diagonal = array_input(diagonal, 2)
    left, right = (array_input(x, len(np.shape(x))) for x in (left, right))
    left = left[:, :, None] if len(left.shape) == 2 else left
    right = right[:, :, None] if len(right.shape) == 2 else right
    if left.shape != right.shape or left.shape[:2] != diagonal.shape or len(left.shape) != 3:
        raise ValueError("expected diagonal:(steps,state), factors:(steps,state,rank)")
    return DiagonalLowRank(diagonal, left, right)


def compact_wy_transitions(y, t, scale=None) -> DiagonalLowRank:
    """Store scale · (I − Y T Yᴴ), with compact WY panels Y and small factors T.

    Y has shape (steps,state,rank), T has shape (steps,rank,rank).
    Scale may be scalar or have shape (steps,) or (steps,state).
    """
    y, t = array_input(y, 3), array_input(t, 3)
    n, state, rank = y.shape
    if t.shape != (n, rank, rank):
        raise ValueError("the compact WY triangular factor must match the panel rank")
    w = k.ones((n, state), dtype=_dtype(y, t), like=y)
    if scale is not None:
        if type(scale) not in (int, float, complex):
            scale = array_input(scale, len(np.shape(scale)))
            if len(scale.shape) == 1:
                scale = scale[:, None]
        w = w * scale
    return diagonal_low_rank(w, w[:, :, None] * k.matmul(y, t), y)


def householder_transitions(y, beta, scale=None) -> DiagonalLowRank:
    """Store scale · ∏ⱼ(I − beta[j] y[j] y[j]ᴴ), in left-to-right order.

    The compact upper unit-triangular solve is the representation used by
    rules.polar_wy.apply_compact_wy: T = (I + strictUpper(Vᴴ U))⁻¹.
    Zero beta and negative eigenvalues are allowed, without division by beta.
    """
    y, beta = array_input(y, 3), array_input(beta, 2)
    n, _, rank = y.shape
    if beta.shape != (n, rank):
        raise ValueError("beta must have shape (steps,rank)")
    u = y * beta[:, None, :]
    cross = k.matmul(k.conj(_transpose(y)), u)
    unit = k.one_hot(k.arange(y, n=rank), n=rank, dtype=_dtype(y, beta))
    triangular = k.map(
        lambda a: k.solve_triangular(a, unit, lower=False, unit=True), cross, count=n
    )
    return compact_wy_transitions(y, beta[:, :, None] * triangular, scale)


def _inputs(u, v, transitions):
    if transitions is not None:
        transitions = transition_map(lambda x: array_input(x, len(np.shape(x))), transitions)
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
            if isinstance(transitions, DiagonalLowRank):
                w, left, right = transitions
                transitions = DiagonalLowRank(w, k.conj(right), k.conj(left))
            else:
                transitions = _transpose(transitions)
    if orientation in ("conjugate", "adjoint"):
        return tuple(transition_map(k.conj, x) for x in (u, v, transitions))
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
        if any(len(x.shape) != 3 for x in (self.b, self.c, self.d)):
            raise ValueError("block state parameters must have a leading time dimension")
        n, r, p = self.b.shape
        q = self.c.shape[1]
        if (
            self.transitions.shape not in ((n, r), (n, r, r))
            or self.c.shape != (n, q, r)
            or self.d.shape != (n, q, p)
        ):
            raise ValueError("expected A:(T,r) or (T,r,r), B:(T,r,p), C:(T,q,r), D:(T,q,p)")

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
        a = k.ones((n, r), dtype=dtype, like=b)
    else:
        a = array_input(a, len(np.shape(a)))
        dtype = _dtype(a, b, c)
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


def recurrence_layout(a):
    """Read a causal recurrence's storage protocol without depending on sibling families."""
    if getattr(a, "orientation", "plain") != "plain":
        raise ValueError("state_response requires a recurrence in its original orientation")
    if isinstance(a, SemiseparableTriangular) and a.lower:
        return "scalar", a.v.shape[0], a.v.shape[1], 1, 1
    if isinstance(a, BlockSemiseparable):
        n, r, p = a.b.shape
        return "block", n, r, p, a.c.shape[1]
    # Time-invariant state storage: one operator transition, input/output vectors,
    # and a static length. This also accepts third-party recurrences with that protocol.
    if (
        isinstance(getattr(a, "transition", None), Operator)
        and hasattr(a, "length")
        and hasattr(a, "b")
        and hasattr(a, "c")
        and a.b.ndim == a.c.ndim == 1
        and not getattr(a, "truncated", False)
    ):
        return "lti", a.length, a.b.shape[0], 1, 1
    raise TypeError("state_response needs a causal scalar, block, or finite LTI recurrence")


@dataclass(frozen=True, repr=False, kw_only=True)
class StateResponse(Query):
    """Joint output sequence and terminal state of a causal recurrence."""

    vector: Array
    initial_state: Array

    def result(self, properties):
        dtype = working_precision(self.operator, self.vector, self.initial_state)
        return ((self.operator.shape[0], *self.vector.shape[1:]), dtype), (
            self.initial_state.shape,
            dtype,
        )


def state_response(a: Operator, vector, *, initial_state=None) -> StateResponse:
    """Query ``(outputs, terminal_state)`` together, sharing exactly one state scan.

    Scalar causal_ssm and finite scalar lti_ssm update h = A h + b u before
    reading y = c h + d u. Block/MIMO recurrences read y = C h + D u before
    updating h = A h + B u. Both return the state after the last update.

    Inputs/outputs are time-major, as in apply. For k RHS columns the boundary
    has shape (state, k); for a vector it has shape (state,). Omission means zero.
    Supply all T transitions when streaming: scalar T-1 storage implies an
    identity first transition, while block T-1 storage implies a zero last step.
    Empty sequences return the initial state. Transposed maps and c_tilde LTI
    resolvents do not specify this causal boundary problem.
    """
    _, _, state, _, _ = recurrence_layout(a)
    vector = apply(a, vector).vector
    shape = (state, *vector.shape[1:])
    if initial_state is None:
        initial_state = k.zeros(shape, dtype=working_precision(a, vector), like=vector)
    else:
        initial_state = array_input(initial_state, len(shape))
        if initial_state.shape != shape:
            raise ValueError(f"initial_state must have shape {shape}")
    return StateResponse(operator=a, vector=vector, initial_state=initial_state)


register_kinds()
