"""Ordered tensor products of finite-dimensional, self-dual coordinate spaces."""

from __future__ import annotations

from dataclasses import dataclass
from functools import cache
from json import dumps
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

    def __repr__(self):
        args = [str(self.size)]
        if self.name is not None:
            args.append(dumps(self.name, ensure_ascii=False))
        if self.blocks is not None:
            args.append(f"blocks={self.blocks}")
        return f"Axis({', '.join(args)})"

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
class TensorSpace:
    """An ordered tensor product. The empty product is the scalar space."""

    axes: tuple[Axis, ...] = ()

    def __post_init__(self):
        axes = tuple(self.axes)
        if not all(isinstance(a, Axis) for a in axes):
            raise TypeError("TensorSpace requires typed axes")
        object.__setattr__(self, "axes", axes)

    @property
    def shape(self):
        return tuple(a.size for a in self.axes)

    @property
    def size(self):
        return prod(self.shape)

    def _axes_text(self):
        return repr(tuple(a.size if a.name is None and a.blocks is None else a for a in self.axes))

    def __repr__(self):
        return f"TensorSpace({self._axes_text()})"

    def __len__(self):
        return len(self.axes)

    def __getitem__(self, item):
        axes = self.axes[item]
        return TensorSpace(axes) if isinstance(item, slice) else axes

    def __mul__(self, other):
        return TensorSpace(self.axes + other.axes)

    def dual(self):
        """The coordinate dual uses the same ordered axis labels."""
        return self

    T = property(dual)
    H = T

    def split(self, out_axes, in_axes):
        """Type an unfolding of this tensor, with positions in codomain-first order."""
        out_axes, in_axes = tuple(out_axes), tuple(in_axes)
        if sorted(out_axes + in_axes) != list(range(len(self))):
            raise ValueError("out_axes and in_axes must partition the axis positions")
        return Signature(
            inputs=TensorSpace(tuple(self[i] for i in in_axes)),
            outputs=TensorSpace(tuple(self[i] for i in out_axes)),
        )


@dataclass(frozen=True, kw_only=True)
class Signature:
    """Type of a linear map from inputs to outputs."""

    outputs: TensorSpace = TensorSpace()
    inputs: TensorSpace = TensorSpace()

    @property
    def shape(self):
        return self.outputs.size, self.inputs.size

    @property
    def axes(self):
        return self.outputs.axes + self.inputs.axes

    def __repr__(self):
        return f"Signature({self.outputs._axes_text()} ← {self.inputs._axes_text()})"

    def transpose(self):
        return Signature(inputs=self.outputs.dual(), outputs=self.inputs.dual())

    T = property(transpose)
    H = T


def reshape_axes(axes, shape):
    """Match contiguous blocks, allowing at most one side of each block to split."""
    try:
        shape = (index(shape),)
    except TypeError:
        shape = tuple(map(index, shape))
    old = tuple(a.size for a in axes)
    if shape.count(-1) > 1 or any(n < -1 for n in shape):
        raise ValueError(f"invalid reshape dimensions {shape}")
    if -1 in shape:
        known = -prod(shape)
        if not known or prod(old) % known:
            raise ValueError(f"cannot infer reshape from {old} to {shape}")
        shape = tuple(prod(old) // known if n == -1 else n for n in shape)

    @cache
    def match(i, j):
        if i == len(old):
            return tuple(Axis(1) for _ in shape[j:]) if all(n == 1 for n in shape[j:]) else None
        if j == len(shape):
            return () if all(n == 1 for n in old[i:]) else None
        if old[i] == shape[j] and (tail := match(i + 1, j + 1)) is not None:
            return (axes[i], *tail)
        if old[i] == 1 and (tail := match(i + 1, j)) is not None:
            return tail
        if shape[j] == 1 and (tail := match(i, j + 1)) is not None:
            return (Axis(1), *tail)
        for k in range(i + 2, len(old) + 1):
            if prod(old[i:k]) == shape[j] and (tail := match(k, j + 1)) is not None:
                return (Axis(shape[j]), *tail)
        for k in range(j + 2, len(shape) + 1):
            if old[i] == prod(shape[j:k]) and (tail := match(i + 1, k)) is not None:
                return (*map(Axis, shape[j:k]), *tail)
        return None

    result = match(0, 0)
    if result is None:
        raise ValueError(f"reshape {old} -> {shape} crosses factor boundaries or changes size")
    return result


def normalize_axis_positions(axes, rank):
    if axes is None:
        return tuple(range(rank))
    try:
        items = (index(axes),)
    except TypeError:
        items = axes
    try:
        return tuple(range(rank)[index(i)] for i in items)
    except (TypeError, IndexError) as e:
        raise ValueError(f"expected axis positions within rank {rank}, got {axes!r}") from e
