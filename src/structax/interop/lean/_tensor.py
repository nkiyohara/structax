"""Interpret exact query semantics as scalar expressions at tensor coordinates."""

from dataclasses import dataclass
from functools import cache, reduce
from itertools import product
from math import isfinite, prod
from numbers import Complex
from typing import Callable

import numpy as np

from ...algebra import TensorNetwork
from ...backends import array_dtype
from ...errors import Unsupported
from ...ir import Value
from ...operators import (
    Dense,
    Diagonal,
    Factored,
    Guarded,
    Identity,
    Inverse,
    Kronecker,
    Product,
    Sum,
    Zero,
)
from ...operators.helpers import weight_dtype
from ...properties import hermitian, implied
from ...queries import (
    Apply,
    DenseEntries,
    DiagonalEntries,
    QuadraticForm,
    TensorEntries,
    Trace,
    action_shape,
)
from ._matrix import _rational


@dataclass(frozen=True, slots=True)
class _Term:
    """Keep the proof dependencies of a field expression through simplification."""

    text: str
    divisors: frozenset[str] = frozenset()
    has_star: bool = False

    def __str__(self):
        return self.text

    @classmethod
    def combine(cls, text: str, *children: "_Term") -> "_Term":
        divisors = frozenset(d for child in children for d in child.divisors)
        return cls(text, divisors, any(child.has_star for child in children))


_ZERO = _Term("0")
_ONE = _Term("1")


@dataclass(frozen=True, slots=True, init=False)
class _Scalar:
    value: _Term
    direction: _Term

    def __init__(self, value: str | _Term, direction: _Term = _ZERO):
        object.__setattr__(self, "value", _Term(value) if isinstance(value, str) else value)
        object.__setattr__(self, "direction", direction)

    @property
    def text(self) -> str:
        return self.value.text


def _binary(op, a, b):
    def add(x, y):
        return y if x == _ZERO else x if y == _ZERO else _Term.combine(f"({x} + {y})", x, y)

    def mul(x, y):
        if _ZERO in (x, y):
            return _ZERO
        return y if x == _ONE else x if y == _ONE else _Term.combine(f"({x} * {y})", x, y)

    x, dx, y, dy = a.value, a.direction, b.value, b.direction
    if op == "add":
        return _Scalar(add(x, y), add(dx, dy))
    if op == "sub":
        return _binary("add", a, _unary("neg", b))
    if op == "mul":
        return _Scalar(mul(x, y), add(mul(dx, y), mul(x, dy)))
    if op == "div":
        numerator = _binary("sub", _Scalar(mul(dx, y)), _Scalar(mul(x, dy))).value
        derivative = (
            _ZERO
            if numerator == _ZERO
            else _Term.combine(f"({numerator} / ({y} ^ 2))", numerator, y)
        )
        return _Scalar(_Term.combine(f"({x} / {y})", x, y), derivative)
    raise Unsupported(f"no exact scalar operation {op}")


def _unary(op, a):
    def apply(x):
        if x == _ZERO:
            return x
        if op == "real":
            # Embed the real projection in the scalar field for the pairing.
            return _Term(f"(({x} + star {x}) / 2)", x.divisors, True)
        if op == "conj":
            return _Term(f"(star {x})", x.divisors, True)
        if op == "neg":
            return _Term.combine(f"(-{x})", x)
        raise Unsupported(f"no exact unary operation {op}")

    return _Scalar(apply(a.value), apply(a.direction))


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


def _is_complex(dtype):
    return dtype == "complex" or (
        dtype is not None and dtype != "real" and array_dtype(dtype).kind == "c"
    )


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


def _dual(point, tangent):
    return _Tensor(
        point.shape, lambda i: _Scalar(point.at(i).value, tangent.at(i).value), point.complex
    )


def _direction(tensor):
    def entry(index):
        scalar = tensor.at(index)
        if not isinstance(scalar, _Scalar):
            raise Unsupported("directional results need scalar field entries")
        return _Scalar(scalar.direction)

    return _Tensor(tensor.shape, entry, tensor.complex)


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


def _conjugate(a):
    return _Tensor(a.shape, lambda i: _unary("conj", a.at(i)), a.complex) if a.complex else a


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


def _matrix_entries(operator, resolve, nonzero):
    shape = _shape(operator)
    if isinstance(operator, TensorNetwork):
        nrows = len(operator.output_ports)
        network = _network_entries(operator, resolve, nonzero)
        return _Tensor(
            shape,
            lambda i: network.at(
                _unflatten(i[0], network.shape[:nrows]) + _unflatten(i[1], network.shape[nrows:])
            ),
            network.complex,
        )
    if isinstance(operator, Guarded):
        return _matrix_entries(operator.operator, resolve, nonzero)
    if isinstance(operator, Factored):
        return _matrix_entries(operator.operator, resolve, nonzero)
    if isinstance(operator, Dense):
        a = resolve(operator.matrix)
        if operator.orientation in ("transpose", "adjoint"):
            a = _transpose(a, (1, 0))
        return _conjugate(a) if operator.orientation in ("adjoint", "conjugate") else a
    if isinstance(operator, (Diagonal, Identity, Zero)):
        if isinstance(operator, Diagonal):
            diag = resolve(operator.values)
            if operator.orientation in ("adjoint", "conjugate"):
                diag = _conjugate(diag)
        else:
            diag = _Tensor(
                shape[:1],
                lambda i: _Scalar("1" if isinstance(operator, Identity) else "0"),
                _is_complex(operator.dtype),
            )
        return _Tensor(
            shape, lambda i: diag.at(i[:1]) if i[0] == i[1] else _Scalar("0"), diag.complex
        )
    if isinstance(operator, Sum):
        terms = tuple(_matrix_entries(a, resolve, nonzero) for a in operator.terms)

        def weight(w):
            if isinstance(w, Value):
                return resolve(w)
            scalar = _number(w)
            return _Tensor((), lambda _: scalar, _is_complex(weight_dtype(w)))

        weights = tuple(map(weight, operator.weights))
        return reduce(
            lambda a, b: _pointwise("add", shape, a, b),
            (_pointwise("mul", shape, w, a) for w, a in zip(weights, terms, strict=True)),
        )
    if isinstance(operator, Product):
        return reduce(_matmul, (_matrix_entries(a, resolve, nonzero) for a in operator.factors))
    if isinstance(operator, Kronecker):
        factors = tuple(_matrix_entries(a, resolve, nonzero) for a in operator.factors)
        rows, cols = zip(*(a.shape for a in factors), strict=True)

        def entry(i):
            coordinates = zip(_unflatten(i[0], rows), _unflatten(i[1], cols), strict=True)
            return _fold("mul", (a.at(p) for a, p in zip(factors, coordinates, strict=True)))

        return _Tensor(shape, entry, any(a.complex for a in factors))
    if isinstance(operator, Inverse) and isinstance(operator.operand, Diagonal):
        entries = _matrix_entries(operator.operand, resolve, nonzero)
        # State premises on the stored entries. A conjugated solve and its
        # adjoint then rely on the same facts.
        diagonal = operator.operand
        stored = resolve(diagonal.values)
        real = stored.complex and hermitian in implied(diagonal.properties)
        for i in range(shape[0]):
            nonzero(stored.at((i,)), real=real)
        return _Tensor(
            shape,
            lambda i: _binary("div", _Scalar("1"), entries.at(i)) if i[0] == i[1] else _Scalar("0"),
            entries.complex,
        )
    raise Unsupported(f"no exact matrix semantics for {type(operator).__name__}")


def _network_entries(network, resolve, nonzero):
    output = network.output_ports + network.input_ports
    shape = tuple(network.wires[p].axis.size for p in output)
    coefficient = _number(network.coefficient)
    if coefficient.text == "0":
        return _Tensor(shape, lambda _: coefficient, _is_complex(network.dtype))
    operands, labels = [], []
    for generator in network.generators:
        value = generator.value
        if isinstance(value, Value):
            tensor = resolve(value)
        else:
            tensor = _matrix_entries(value, resolve, nonzero).reshape(
                tuple(a.size for a in generator.signature.axes)
            )
        operands.append(_conjugate(tensor) if generator.conjugated else tensor)
        labels.append(generator.ports)
    for w, wire in enumerate(network.wires):
        weight = wire.weight
        tensor = (
            _Tensor((wire.axis.size,), lambda _: _Scalar("1"))
            if weight is None
            else resolve(weight)
        )
        operands.append(_conjugate(tensor) if wire.conjugated else tensor)
        labels.append((w,))
    value = _einsum(operands, labels, output, shape)
    weight = _Tensor((), lambda _: coefficient, _is_complex(weight_dtype(network.coefficient)))
    return _pointwise("mul", shape, weight, value)


def _query_entries(query, resolve, nonzero):
    op = query.operator
    if isinstance(query, TensorEntries) and isinstance(op, TensorNetwork):
        return _network_entries(op, resolve, nonzero)
    matrix = _matrix_entries(op, resolve, nonzero)
    if isinstance(query, TensorEntries):
        return matrix.reshape(tuple(map(int, op.tensor_shape)))
    if isinstance(query, DenseEntries):
        return matrix
    if isinstance(query, DiagonalEntries):
        return _diagonal(matrix, query.offset)
    if isinstance(query, Trace):
        diagonal = _diagonal(matrix, 0)
        return _sum_tensor(diagonal, (0,), (), {})
    if isinstance(query, (Apply, QuadraticForm)):
        value = query.vector
        if isinstance(value, TensorNetwork):
            vector = _network_entries(value, resolve, nonzero)
        else:
            vector = resolve(value)
        rows, columns = action_shape(op, value)
        columns = tuple(map(int, columns))
        vector = vector.reshape((matrix.shape[1], *columns))
        action = _matmul(matrix, vector)
        if isinstance(query, Apply):
            return action.reshape(tuple(map(int, rows)) + columns)
        labels = "ic" if columns else "i"
        return _einsum((_conjugate(vector), action), (labels, labels), labels[1:], columns)
    raise Unsupported(f"no exact query semantics for {type(query).__name__}")
