"""Ordered tensor products of finite-dimensional, self-dual coordinate spaces."""

from __future__ import annotations

from dataclasses import dataclass
from math import prod
from operator import index


@dataclass(frozen=True)
class Axis:
    """One coordinate index with an optional symbolic name and direct-sum partition."""

    size: int
    name: str | None = None
    blocks: tuple[int, ...] | None = None

    def __post_init__(self):
        size = index(self.size)
        if size < 0:
            raise ValueError("axis size must be nonnegative")
        object.__setattr__(self, "size", size)
        if self.name is not None and not isinstance(self.name, str):
            raise TypeError("axis name must be a string")
        if self.blocks is not None:
            blocks = tuple(map(index, self.blocks))
            if any(b <= 0 for b in blocks) or sum(blocks) != size:
                raise ValueError("positive block sizes must partition the axis")
            object.__setattr__(self, "blocks", blocks)

    @property
    def key(self):
        # Tag optional fields to give wire colors a total ordering.
        return (
            self.size,
            self.name is not None,
            self.name or "",
            self.blocks is not None,
            self.blocks or (),
        )


@dataclass(frozen=True)
class Space:
    """An ordered tensor product. The empty product is the scalar space."""

    axes: tuple[Axis, ...] = ()

    def __post_init__(self):
        axes = tuple(self.axes)
        if not all(isinstance(a, Axis) for a in axes):
            raise TypeError("Space requires typed axes")
        object.__setattr__(self, "axes", axes)

    @property
    def shape(self):
        return tuple(a.size for a in self.axes)

    @property
    def size(self):
        return prod(self.shape)

    def __len__(self):
        return len(self.axes)

    def __getitem__(self, item):
        axes = self.axes[item]
        return Space(axes) if isinstance(item, slice) else axes

    def __mul__(self, other):
        return Space(self.axes + other.axes)

    def dual(self):
        """The coordinate dual uses the same ordered axis labels."""
        return self

    T = property(dual)
    H = T

    def split_cut(self, rows, cols):
        """Type an unfolding of this tensor, with positions in codomain-first order."""
        rows, cols = tuple(rows), tuple(cols)
        if sorted(rows + cols) != list(range(len(self))):
            raise ValueError("rows and cols must partition the axis positions")
        return Signature(Space(tuple(self[i] for i in cols)), Space(tuple(self[i] for i in rows)))


@dataclass(frozen=True)
class Signature:
    """Type of a linear map from dom to cod."""

    dom: Space = Space()
    cod: Space = Space()

    @property
    def axes(self):
        return self.cod.axes + self.dom.axes

    def transpose(self):
        return Signature(self.cod.dual(), self.dom.dual())

    T = property(transpose)
    H = T
