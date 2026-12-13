"""Decode the SSA fragment shared by finite certificates and open equalities.

Only the representation of a term varies. The shared operations fix the live operands,
field, axis order and surviving coordinates before either renderer runs.
"""

from collections.abc import Callable
from math import prod
from typing import Protocol, TypeVar

import numpy as np

from ...errors import Unsupported
from ...ir import Instruction, Value
from ...kernels.declare import broadcast
from ._tensor import _number, _Scalar, _shape

T = TypeVar("T")
Shape = tuple[int, ...]


class Terms(Protocol[T]):
    """Render validated operations, retaining the recorded type of each result."""

    def literal(self, out: Value, scalar: _Scalar | bool | int) -> T: ...
    def identity(self, out: Value) -> T: ...
    def binary(self, out: Value, op: str, x: T, y: T, left: Shape, right: Shape) -> T: ...
    def unary(self, out: Value, op: str, x: T) -> T: ...
    def cast(self, out: Value, x: T) -> T: ...
    def product(self, out: Value, x: T, y: T, left: Shape, right: Shape) -> T: ...
    def diagonal(self, out: Value, x: T, dimensions: Shape, offset: int) -> T: ...
    def permute(self, out: Value, x: T, order: Shape) -> T: ...
    def expand(self, out: Value, x: T, dimensions: Shape) -> T: ...
    def reshape(self, out: Value, x: T, dimensions: Shape) -> T: ...
    def reduce(
        self, out: Value, x: T, dimensions: Shape, axes: Shape, positions: dict[int, int]
    ) -> T: ...
    def extension(
        self,
        ins: Instruction,
        out: Value,
        read: Callable[[Value], T],
        definitions: dict[Value, Instruction],
    ) -> T: ...


def _expect(out: Value, expected: Shape, op: str) -> None:
    if _shape(out) != expected:
        raise Unsupported(f"{op} shape disagrees with its operands")


def _axes(axes, rank: int) -> Shape:
    axes = (axes,) if isinstance(axes, int) else axes
    if any(not -rank <= i < rank for i in axes):
        raise Unsupported("axis outside the source rank")
    normalized = tuple(i % rank for i in axes)
    if len(set(normalized)) != len(normalized):
        raise Unsupported("repeated axis")
    return normalized


def _permutation(op, static, rank: int) -> Shape:
    if op == "transpose":
        return tuple(reversed(range(rank)))
    if op == "swapaxes":
        a, b = (_axes(static[key], rank)[0] for key in ("axis1", "axis2"))
        order = list(range(rank))
        order[a], order[b] = order[b], order[a]
    else:
        source = _axes(static["source"], rank)
        destination = _axes(static["destination"], rank)
        if len(source) != len(destination):
            raise Unsupported("axis lists differ in length")
        order = [i for i in range(rank) if i not in source]
        for i, axis in sorted(zip(destination, source, strict=True)):
            order.insert(i, axis)
    return tuple(order)


def _reduction(dims: Shape, static, shape: Shape) -> tuple[Shape, dict[int, int]]:
    axis = static.get("axis")
    reduced = tuple(range(len(dims))) if axis is None else tuple(sorted(_axes(axis, len(dims))))
    keep = static.get("keepdims", False)
    surviving = tuple(i for i in range(len(dims)) if i not in reduced)
    expected = (
        tuple(1 if i in reduced else n for i, n in enumerate(dims))
        if keep
        else tuple(dims[i] for i in surviving)
    )
    if shape != expected:
        raise Unsupported("reduction shape disagrees with the recorded axes")
    return reduced, {i: i if keep else j for j, i in enumerate(surviving)}


def _literal(out: Value, value) -> _Scalar | int | bool:
    # Interpret the stored constant, including rounding at its recorded dtype.
    if np.iscomplexobj(value) and out.dtype.kind != "c":
        raise Unsupported("a complex literal cannot be stored in a real field")
    try:
        with np.errstate(over="ignore", invalid="ignore"):
            scalar = np.asarray(value, dtype=out.dtype)
    except (OverflowError, TypeError, ValueError) as error:
        raise Unsupported("literal is not representable at its recorded dtype") from error
    if scalar.ndim:
        raise Unsupported("only scalar literals have exact SSA semantics")
    if out.dtype.kind in "biu":
        return scalar.item()
    return _number(scalar.item())


def _operands(ins: Instruction, count: int) -> tuple[Value, ...]:
    if len(ins.inputs) != count or not all(isinstance(v, Value) for v in ins.inputs):
        raise Unsupported(f"expected {count} value operands for {ins.op}")
    return ins.inputs


def _field(out: Value, *inputs: Value, projection: bool = False) -> None:
    if any(getattr(v.dtype, "kind", "") not in ("f", "c") for v in (out, *inputs)):
        raise Unsupported("field operations require real or complex values")
    complex_ = any(v.dtype.kind == "c" for v in inputs) and not projection
    if complex_ != (out.dtype.kind == "c"):
        raise Unsupported("result field disagrees with the operands")


def _check_reshape(op: str, static, dims: Shape, out: Value) -> None:
    if prod(dims) != prod(_shape(out)):
        raise Unsupported("invalid exact reshape")
    if op == "expand_dims":
        (position,) = _axes(static["axis"], len(dims) + 1)
        _expect(out, (*dims[:position], 1, *dims[position:]), op)
    elif op == "squeeze":
        axis = static.get("axis")
        axes = (
            _axes(axis, len(dims))
            if axis is not None
            else tuple(i for i, n in enumerate(dims) if n == 1)
        )
        if any(dims[i] != 1 for i in axes):
            raise Unsupported("squeeze requires singleton axes")
        _expect(out, tuple(n for i, n in enumerate(dims) if i not in axes), op)
    else:
        requested = tuple(map(int, static["shape"]))
        known = prod(n for n in requested if n != -1)
        if requested.count(-1) > 1 or (-1 in requested and known == 0):
            raise Unsupported("ambiguous inferred reshape dimension")
        _expect(out, tuple(prod(dims) // known if n == -1 else n for n in requested), op)


def _unary_operation(
    terms: Terms[T], ins: Instruction, out: Value, read: Callable[[Value], T]
) -> T:
    op, static, shape = ins.op, dict(ins.static), _shape(out)
    (source,) = _operands(ins, 1)
    dims = _shape(source)
    if op == "astype":
        _expect(out, dims, op)
        if source.dtype.kind not in "fc" or out.dtype.kind not in "fc":
            raise Unsupported("discrete casts have no exact field semantics")
        if source.dtype.kind == "c" and out.dtype.kind != "c":
            raise Unsupported("complex-to-real casts have no exact field semantics")
        return terms.cast(out, read(source))
    if op in ("sum", "neg", "conj", "real"):
        _field(out, source, projection=op == "real")
    elif out.dtype != source.dtype:
        raise Unsupported(f"{op} unexpectedly changes dtype")
    if op == "sum":
        axes, positions = _reduction(dims, static, shape)
        return terms.reduce(out, read(source), dims, axes, positions)
    if op == "diagonal":
        if len(dims) != 2:
            raise Unsupported("diagonal needs a matrix")
        offset = static.get("offset", 0)
        length = min(dims[0] + min(offset, 0), dims[1] - max(offset, 0))
        _expect(out, (max(0, length),), op)
        return terms.diagonal(out, read(source), dims, offset)
    if op in ("transpose", "moveaxis", "swapaxes"):
        order = _permutation(op, static, len(dims))
        _expect(out, tuple(dims[i] for i in order), op)
        return terms.permute(out, read(source), order)
    if op == "broadcast_to":
        _expect(out, tuple(map(int, static["shape"])), op)
        if len(shape) < len(dims) or any(
            n not in (1, m) for n, m in zip(reversed(dims), reversed(shape))
        ):
            raise Unsupported("invalid broadcast shape")
        return terms.expand(out, read(source), dims)
    if op in ("reshape", "expand_dims", "squeeze"):
        _check_reshape(op, static, dims, out)
        return read(source) if dims == shape else terms.reshape(out, read(source), dims)
    _expect(out, dims, op)
    if op in ("conj", "real") and source.dtype.kind != "c":
        return read(source)
    return terms.unary(out, op, read(source))


def interpret(
    terms: Terms[T],
    ins: Instruction,
    out: Value,
    read: Callable[[Value], T],
    definitions: dict[Value, Instruction],
) -> T:
    op, static = ins.op, dict(ins.static)
    if op in ("map", "directional"):
        return terms.extension(ins, out, read, definitions)
    if len(ins.outputs) != 1:
        raise Unsupported(f"no exact semantics for multi-output kernel {op}")
    if "dtype" in static and static["dtype"] != out.dtype:
        raise Unsupported("result differs from the declared dtype")
    # The optional 'like' operand selects device and dtype. Its entries are dead.
    if op in ("constant", "ones", "zeros", "eye"):
        if op == "eye":
            size = int(static["n"])
            _expect(out, (size, size), op)
            return terms.identity(out)
        if op == "constant":
            _expect(out, (), op)
            value = static["value"]
        else:
            _expect(out, tuple(map(int, static["shape"])), op)
            value = int(op == "ones")
        return terms.literal(out, _literal(out, value))
    if op in ("add", "sub", "mul", "div", "matmul", "dot"):
        a, b = _operands(ins, 2)
        _field(out, a, b)
        left, right = _shape(a), _shape(b)
        if op in ("matmul", "dot"):
            if (len(left), len(right)) not in ((1, 1), (2, 1), (2, 2)) or left[-1] != right[0]:
                raise Unsupported("incompatible exact matrix product")
            _expect(out, left[:-1] + right[1:], op)
            return terms.product(out, read(a), read(b), left, right)
        try:
            result = broadcast(left, right)
        except ValueError as error:
            raise Unsupported("incompatible pointwise operands") from error
        _expect(out, result, op)
        return terms.binary(out, op, read(a), read(b), left, right)
    if op in (
        "sum",
        "diagonal",
        "transpose",
        "moveaxis",
        "swapaxes",
        "reshape",
        "expand_dims",
        "squeeze",
        "broadcast_to",
        "astype",
        "neg",
        "conj",
        "real",
    ):
        return _unary_operation(terms, ins, out, read)
    return terms.extension(ins, out, read, definitions)
