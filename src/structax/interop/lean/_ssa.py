"""Interpret recorded SSA values as tensors and select their successful paths."""

from collections.abc import Callable, Mapping
from functools import cache, partial

import numpy as np

from ...errors import Unsupported
from ...ir import Value
from ._kernel import _nan, _static
from ._operations import T, Terms, interpret
from ._tensor import (
    _broadcast,
    _diagonal,
    _direction,
    _dual,
    _einsum,
    _matmul,
    _number,
    _pointwise,
    _Scalar,
    _shape,
    _sum_tensor,
    _Tensor,
    _Term,
    _transpose,
    _unary,
)


def _get_item(a, index, shape):
    coordinates: list[int | range | None] = []
    axis = 0
    for item in index:
        if item is None:
            coordinates.append(None)
            continue
        if axis == len(a.shape):
            raise Unsupported("too many indices for the exact tensor")
        if item == "ellipsis":
            raise Unsupported("ellipsis indexing needs an expanded index")
        if isinstance(item, tuple) and item[0] == "slice":
            coordinates.append(range(a.shape[axis])[slice(*item[1:])])
        elif type(item) is int:
            if not -a.shape[axis] <= item < a.shape[axis]:
                raise Unsupported("index is outside the exact tensor")
            coordinates.append(item % a.shape[axis])
        else:
            raise Unsupported("exact indexing needs static slices or indices")
        axis += 1
    coordinates.extend(range(n) for n in a.shape[axis:])

    def entry(i):
        out = iter(i)
        source = []
        for item in coordinates:
            if item is None:
                next(out)
            else:
                source.append(item if isinstance(item, int) else item[next(out)])
        return a.at(tuple(source))

    return _Tensor(shape, entry, a.complex)


def _protected_divisor(ins, instructions):
    """Recognize a finite, nonzero test of the exact same SSA divisor in either order.

    The fallback is the integer 1 in the divisor's dtype. The where and every
    literal carry exactly their recorded static arguments, so True never stands
    for 1 and an extra argument is not ignored.
    """
    if ins.op != "where" or not _static(ins, {}):
        return None
    predicate, x, fallback = ins.inputs
    unit = instructions.get(fallback)
    if unit is None or unit.op != "constant" or not _static(unit, {"dtype": x.dtype, "value": 1}):
        return None
    return x if _finite_nonzero(predicate, instructions) is x else None


def _finite_nonzero(predicate, instructions):
    """Return the input whose entries both conjuncts validate."""
    mask = instructions.get(predicate)
    if mask is None or mask.op != "logical_and" or not _static(mask, {}):
        return None
    finite, different = map(instructions.get, mask.inputs)
    if finite is not None and finite.op == "ne":
        finite, different = different, finite
    if finite is None or finite.op != "isfinite" or not _static(finite, {}):
        return None
    if different is None or different.op != "ne" or not _static(different, {}):
        return None
    (x,) = finite.inputs
    left, right = different.inputs
    if left is not x and right is not x:
        return None
    zero = instructions.get(right if left is x else left)
    if zero is None or zero.op != "constant" or not _static(zero, {"dtype": x.dtype, "value": 0}):
        return None
    return x


def _exact_divisor(tensor, nonzero):
    # Exact field elements are finite. Express the remaining test in Lean and
    # require its premise to have come independently from the query.
    def entry(index):
        value = tensor.at(index)
        if not isinstance(value, _Scalar) or value.text not in nonzero:
            raise Unsupported("the guarded divisor has no nonzero premise for this entry")
        # On the open nonzero domain the branch has the input's derivative.
        guarded = _Term(
            f"(if {value.text} ≠ (0 : 𝕜) then {value.text} else 1)",
            value.value.divisors | {value.text},
            value.value.has_star,
        )
        return _Scalar(guarded, value.direction)

    return _Tensor(tensor.shape, entry, tensor.complex)


def _ssa_reader(body, bindings, lower, fallback=None):
    """Read each definition once, preserving operand identity across every lowering."""
    instructions = {}
    for ins in body:
        for value in ins.outputs:
            if value in instructions or value in bindings:
                raise Unsupported("an SSA value has more than one definition")
            instructions[value] = ins

    @cache
    def resolve(value):
        if value in bindings:
            return bindings[value]()
        if value in instructions:
            ins = instructions[value]
            if ins.op == "guard":
                source = ins.inputs[0]
                if source.dtype != value.dtype or _shape(source) != _shape(value):
                    raise Unsupported("a guard cannot change the value type")
                if not _static(ins, {}):
                    raise Unsupported("a value guard has no static arguments")
                return resolve(source)
            return lower(ins, value, resolve, instructions)
        if value.source is not None:
            return resolve(value.source)
        if fallback is not None:
            return fallback(value)
        raise Unsupported("the exact expression uses an unbound program value")

    return resolve, instructions


def _term_reader(terms: Terms[T], body, bindings: Mapping[Value, Callable[[], T]], fallback=None):
    return _ssa_reader(body, bindings, partial(interpret, terms), fallback)


def _program_terms(body, bindings, fallback=None, *, nonzero=()):
    return _term_reader(_Coordinates(nonzero), body, bindings, fallback)


class _Coordinates:
    """Expand tensor entries and their directional coefficients lazily."""

    def __init__(self, nonzero):
        self.nonzero = nonzero

    def literal(self, out, scalar):
        return _Tensor(_shape(out), lambda _: scalar, out.dtype.kind == "c")

    def identity(self, out):
        complex_ = out.dtype.kind == "c"
        return _Tensor(_shape(out), lambda i: _indicator(i[0] == i[1], complex_), complex_)

    def binary(self, out, op, x, y, left, right):
        return _pointwise(op, _shape(out), _scalars(x), _scalars(y))

    def unary(self, out, op, x):
        a = _scalars(x)
        return _Tensor(a.shape, lambda i: _unary(op, a.at(i)), out.dtype.kind == "c")

    def cast(self, out, x):
        return _Tensor(_shape(out), x.at, out.dtype.kind == "c")

    def product(self, out, x, y, left, right):
        a, b = _scalars(x), _scalars(y)
        if len(left) == 1:
            return _einsum((a, b), ("i", "i"), "", ())
        return _matmul(a, b)

    def diagonal(self, out, x, dimensions, offset):
        return _diagonal(_scalars(x), offset)

    def permute(self, out, x, order):
        return _transpose(x, order)

    def expand(self, out, x, dimensions):
        return _Tensor(_shape(out), lambda i: x.at(_broadcast(i, dimensions)), x.complex)

    def reshape(self, out, x, dimensions):
        return x.reshape(_shape(out))

    def reduce(self, out, x, dimensions, axes, positions):
        return _sum_tensor(_scalars(x), axes, _shape(out), positions)

    def extension(self, ins, out, read, definitions):
        divisor = _protected_divisor(ins, definitions)
        if divisor is not None and divisor.dtype == out.dtype and _shape(divisor) == _shape(out):
            return _exact_divisor(read(divisor), self.nonzero)
        if ins.op in ("map", "directional"):
            return _region(ins, out, read, self.nonzero)
        return _indexed(ins, out, read)


def _region(ins, output, resolve, nonzero):
    op, shape = ins.op, _shape(output)
    if op == "map":
        region, *mapped = ins.inputs
        arrays = tuple(map(resolve, mapped))
        result = _region_value(ins, output, region)

        @cache
        def subarray(index):
            bindings = {
                v: lambda a=a: _Tensor(a.shape[1:], lambda i: a.at((index, *i)), a.complex)
                for v, a in zip(region.params, arrays, strict=True)
            }
            read, _ = _program_terms(region.body, bindings, resolve, nonzero=nonzero)
            return read(result)

        return _Tensor(shape, lambda i: subarray(i[0]).at(i[1:]), output.dtype.kind == "c")

    region, *arguments = ins.inputs
    count = len(region.params)
    points, tangents = arguments[:count], arguments[count:]
    bindings = {v: partial(resolve, v) for v in region.captures}

    def dual(point, tangent):
        return _dual(resolve(point), resolve(tangent))

    bindings.update(
        (v, partial(dual, p, d)) for v, p, d in zip(region.params, points, tangents, strict=True)
    )
    read, _ = _program_terms(region.body, bindings, nonzero=nonzero)
    value = read(_region_value(ins, output, region))

    return _direction(value)


def _indexed(ins, output, resolve):
    op, shape, static = ins.op, _shape(output), dict(ins.static)
    if any(not isinstance(value, Value) for value in ins.inputs):
        raise Unsupported(f"no exact region semantics for kernel {op}")
    args = tuple(map(resolve, ins.inputs))
    if op == "arange":
        return _Tensor(shape, lambda i: i[0])
    if op == "one_hot":
        (indices,) = args
        complex_ = output.dtype.kind == "c"
        return _Tensor(
            shape,
            lambda i: _indicator(_static_index(indices.at(i[:-1])) == i[-1], complex_),
            complex_,
        )
    if op == "gather":
        array, indices = args

        def entry(i):
            axis = len(indices.shape)
            selected = _static_index(indices.at(i[:axis]))
            if not -array.shape[0] <= selected < array.shape[0]:
                raise Unsupported("gather index is outside the array")
            return array.at((selected % array.shape[0], *i[axis:]))

        return _Tensor(shape, entry, array.complex)
    if op == "eq":
        a, b = args

        def equal(i):
            x, y = a.at(_broadcast(i, a.shape)), b.at(_broadcast(i, b.shape))
            if not isinstance(x, (bool, int)) or not isinstance(y, (bool, int)):
                raise Unsupported("a data-dependent branch has no exact certificate")
            return x == y

        return _Tensor(shape, equal)
    if op == "where":
        condition, a, b = args

        def entry(i):
            choose = condition.at(_broadcast(i, condition.shape))
            if type(choose) is not bool:
                raise Unsupported("a data-dependent branch has no exact certificate")
            selected = a if choose else b
            return selected.at(_broadcast(i, selected.shape))

        return _Tensor(shape, entry, a.complex or b.complex)
    if op == "einsum":
        operands, out = static["subscripts"].split("->")
        if "." in operands:
            raise Unsupported("ellipsis einsum has no exact certificate")
        return _einsum(tuple(map(_scalars, args)), operands.split(","), out, shape)
    if op == "getitem":
        return _get_item(args[0], static["index"], shape)
    if op == "diag" and len(args[0].shape) == 1:
        (a,) = map(_scalars, args)
        offset = static.get("k", 0)
        return _Tensor(
            shape,
            lambda i: a.at((min(i),)) if i[1] - i[0] == offset else _Scalar("0"),
            a.complex,
        )
    raise Unsupported(f"no exact semantics for kernel {op}")


def _region_value(ins, output, region):
    index = next(i for i, value in enumerate(ins.outputs) if value is output)
    if index >= len(region.results):
        raise Unsupported("a region status is not an exact value")
    return region.results[index]


def _indicator(condition, complex_):
    return _Scalar("1" if condition else "0") if complex_ else int(condition)


def _static_index(index):
    if type(index) is not int:
        raise Unsupported("exact coordinate selection needs a static index")
    return index


def _scalar(value: _Scalar | bool | int) -> _Scalar:
    return value if isinstance(value, _Scalar) else _number(value)


def _scalars(a):
    return _Tensor(a.shape, lambda i: _scalar(a.at(i)), a.complex)


def _successful_value(record, instructions):
    value = record.value
    if isinstance(value, tuple):
        return value
    mask = instructions.get(value)
    # The mask, its test and both literals carry exactly their recorded static
    # arguments: a NaN of the value's dtype and the int32 success code.
    if mask is not None and mask.op == "where" and _static(mask, {}):
        valid, good, failed = mask.inputs
        condition, sentinel = instructions.get(valid), instructions.get(failed)
        good_value = instructions.get(good)
        if (
            condition is not None
            and condition.op == "eq"
            and _static(condition, {})
            and any(v is record.status for v in condition.inputs)
            and good_value is not None
            and good_value.op == "guard"
            and _static(good_value, {})
            and _nan(sentinel, value.dtype)
        ):
            other = next((v for v in condition.inputs if v is not record.status), None)
            ok = instructions.get(other)
            if ok is not None and _static(ok, {"dtype": np.dtype("int32"), "value": 0}):
                value = good
    return value


def _value_term(record, resolve, instructions):
    value = _successful_value(record, instructions)
    if isinstance(value, tuple):
        raise Unsupported("tuple-valued answers need a product certificate")
    return _scalars(resolve(value))
