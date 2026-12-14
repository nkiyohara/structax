"""Finite simplicial chains over an oriented triangular mesh."""

from collections import Counter
from dataclasses import dataclass
from math import sqrt
from typing import ClassVar

from ... import kernels as k
from ...backends import register_kinds
from ...fields import static
from ...operators import Leaf
from ...rules.codecs import Codecs


@dataclass(frozen=True, eq=False, repr=False)
class Boundary(Leaf):
    """Signed incidence lists. Column j stores the oriented faces of simplex j."""

    _serializable: ClassVar[bool] = True
    rows: int = static()
    columns: tuple[tuple[tuple[int, int], ...], ...] = static()

    def __post_init__(self):
        if (
            type(self.rows) is not int
            or self.rows < 1
            or type(self.columns) is not tuple
            or not self.columns
            or any(
                type(column) is not tuple
                or not column
                or any(
                    type(pair) is not tuple
                    or len(pair) != 2
                    or type(pair[0]) is not int
                    or not 0 <= pair[0] < self.rows
                    or type(pair[1]) is not int
                    or pair[1] not in (-1, 1)
                    for pair in column
                )
                for column in self.columns
            )
        ):
            raise ValueError("Invalid oriented incidence list")

    @property
    def shape(self):
        return self._size((self.rows, len(self.columns)))

    @property
    def dtype(self):
        return None

    def norm_bound(self):
        """Bound the spectral norm by the geometric mean of row and column sums."""
        rows = Counter(index for column in self.columns for index, _ in column)
        return sqrt(max(rows.values()) * max(map(len, self.columns)))

    def matvec(self, x):
        transposed = self.orientation in ("adjoint", "transpose")
        terms = [[] for _ in range(self.shape[0])]
        for j, column in enumerate(self.columns):
            for i, sign in column:
                row, col = (j, i) if transposed else (i, j)
                terms[row].append(x[col] if sign == 1 else -x[col])
        return k.stack(
            tuple(
                sum(t[1:], t[0]) if t else k.zeros(x.shape[1:], dtype=x.dtype, like=x)
                for t in terms
            ),
            axis=0,
        )


@dataclass(frozen=True)
class ChainComplex:
    """The degree-one and degree-two boundaries, with exact incidence validation."""

    edges: Boundary
    faces: Boundary

    def __post_init__(self):
        if (
            self.edges.orientation != "plain"
            or self.faces.orientation != "plain"
            or self.edges.shape[1] != self.faces.rows
        ):
            raise ValueError("Incompatible consecutive boundaries")
        for column in self.faces.columns:
            counts = {}
            for edge, sign in column:
                for vertex, offset in self.edges.columns[edge]:
                    counts[vertex] = counts.get(vertex, 0) + sign * offset
            if any(counts.values()):
                raise ValueError("Consecutive boundaries must compose to zero")


def triangle():
    """The oriented simplex [0,1,2] in the edge basis [0,1], [0,2], [1,2]."""
    edges = Boundary(3, tuple(((a, -1), (b, 1)) for a, b in ((0, 1), (0, 2), (1, 2))))
    return ChainComplex(edges, Boundary(3, (((0, 1), (1, -1), (2, 1)),)))


register_kinds(Boundary)
RULES = ()
KERNELS = k.Kernels()
CODECS = Codecs(builtin=(Boundary,))
