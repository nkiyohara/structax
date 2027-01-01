"""Render scalar expressions at tensor coordinates for the SSA decoder."""

from dataclasses import dataclass
from functools import cache, reduce
from itertools import product
from math import isfinite, prod
from numbers import Complex
from typing import Callable

import numpy as np

from ...errors import Unsupported
from ._matrix import _rational


@dataclass(frozen=True, slots=True)
class _Scalar:
    text: str


def _binary(op, a, b):
    x, y = a.text, b.text
    if op == "add":
        return b if x == "0" else a if y == "0" else _Scalar(f"({x} + {y})")
    if op == "sub":
        return _binary("add", a, _unary("neg", b))
    if op == "mul":
        if "0" in (x, y):
            return _Scalar("0")
        return b if x == "1" else a if y == "1" else _Scalar(f"({x} * {y})")
    if op == "div":
        return _Scalar(f"({x} / {y})")
    raise Unsupported(f"no exact scalar operation {op}")


def _unary(op, a):
    x = a.text
    if x == "0":
        return a
    if op == "real":
        return _Scalar(f"(({x} + star {x}) / 2)")
    if op == "conj":
        return _Scalar(f"(star {x})")
    if op == "neg":
        return _Scalar(f"(-{x})")
    raise Unsupported(f"no exact unary operation {op}")


def _number(x):
    if isinstance(x, np.generic):
        x = x.item()
    if not isinstance(x, Complex):
        raise Unsupported(f"no exact scalar interpretation for {type(x).__name__}")
    if not isfinite(x.real) or not isfinite(x.imag):
        raise Unsupported("nonfinite scalar in the value computation")
    if x in (0, 1):
        return _Scalar("1" if x == 1 else "0")
    real = _rational(x.real)
    if not x.imag:
        return _Scalar(real)
    imag = _rational(x.imag)
    return _Scalar(f"({real} + {imag} * (RCLike.I : 𝕜))")


def _fold(op, terms):
    return reduce(lambda a, b: _binary(op, a, b), terms, _Scalar("0" if op == "add" else "1"))


def _shape(value):
    return tuple(map(int, value.shape))


def _coordinates(shape):
    return product(*(range(n) for n in shape))


def _flat_index(index, shape):
    return reduce(lambda acc, pair: acc * pair[1] + pair[0], zip(index, shape, strict=True), 0)


def _unflatten(index, shape):
    coordinates = []
    for size in reversed(shape):
        index, digit = divmod(index, size)
        coordinates.append(digit)
    return tuple(reversed(coordinates))


def _broadcast(index, shape):
    return tuple(
        0 if size == 1 else i
        for i, size in zip(index[len(index) - len(shape) :], shape, strict=True)
    )


@dataclass(frozen=True)
class _Tensor:
    shape: tuple[int, ...]
    at: Callable[[tuple[int, ...]], _Scalar | bool | int]
    complex: bool = False

    def reshape(self, shape):
        if self.shape == shape:
            return self
        if prod(self.shape) != prod(shape):
            raise Unsupported("invalid exact reshape")
        return _Tensor(
            shape, lambda i: self.at(_unflatten(_flat_index(i, shape), self.shape)), self.complex
        )


def _einsum(operands, labels, output, shape):
    sizes: dict[str, int] = {}
    for operand, names in zip(operands, labels, strict=True):
        for name, size in zip(names, operand.shape, strict=True):
            if sizes.setdefault(name, size) != size:
                raise Unsupported("broadcast einsum is outside exact contraction semantics")
    inner = tuple(name for name in sizes if name not in output)
    domains = tuple(sizes[name] for name in inner)
    if prod(domains) > 4096:
        raise Unsupported("the contraction needs a symbolic summation certificate")

    @cache
    def entry(index):
        boundary: dict[str, int] = {}
        for name, i in zip(output, index, strict=True):
            if boundary.setdefault(name, i) != i:
                return _Scalar("0")
        terms = []
        for coordinate in _coordinates(domains):
            assignment = boundary | dict(zip(inner, coordinate, strict=True))
            terms.append(
                _fold(
                    "mul",
                    (
                        operand.at(tuple(assignment[name] for name in names))
                        for operand, names in zip(operands, labels, strict=True)
                    ),
                )
            )
        return _fold("add", terms)

    return _Tensor(shape, entry, any(a.complex for a in operands))


def _matmul(left, right):
    if len(left.shape) != 2 or len(right.shape) not in (1, 2):
        raise Unsupported("exact matmul needs a matrix and a matrix or vector")
    cols = "k" if len(right.shape) == 2 else ""
    return _einsum((left, right), ("ij", "j" + cols), "i" + cols, left.shape[:1] + right.shape[1:])


def _transpose(a, order):
    inverse = tuple(order.index(i) for i in range(len(order)))
    return _Tensor(
        tuple(a.shape[i] for i in order),
        lambda index: a.at(tuple(index[i] for i in inverse)),
        a.complex,
    )


def _pointwise(op, shape, a, b):
    return _Tensor(
        shape,
        lambda i: _binary(op, a.at(_broadcast(i, a.shape)), b.at(_broadcast(i, b.shape))),
        a.complex or b.complex,
    )


def _diagonal(a, offset):
    rows, cols = a.shape
    row, col = max(-offset, 0), max(offset, 0)
    return _Tensor(
        (max(0, min(rows - row, cols - col)),),
        lambda i: a.at((i[0] + row, i[0] + col)),
        a.complex,
    )


def _sum_tensor(a, axes, shape, positions):
    axes = tuple(sorted(axes))
    domains = tuple(a.shape[i] for i in axes)
    if prod(domains) > 4096:
        raise Unsupported("the reduction needs a symbolic summation certificate")

    @cache
    def entry(index):
        fixed = {i: index[j] for i, j in positions.items()}
        terms = []
        for inner in _coordinates(domains):
            coords = fixed | dict(zip(axes, inner, strict=True))
            terms.append(a.at(tuple(coords[i] for i in range(len(a.shape)))))
        return _fold("add", terms)

    return _Tensor(shape, entry, a.complex)
