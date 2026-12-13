"""Interpret recorded SSA values as tensors and select their successful paths."""

from functools import cache
from math import isfinite

from ...errors import Unsupported
from ...ir import Value
from ._tensor import (
    _broadcast,
    _conjugate,
    _diagonal,
    _einsum,
    _matmul,
    _number,
    _pointwise,
    _Scalar,
    _shape,
    _sum_tensor,
    _Tensor,
    _transpose,
    _unary,
)


def _get_item(a, index, shape):
    coordinates = []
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
    """Recognize a finite, nonzero test of the exact same SSA divisor in either order."""
    if ins.op != "where":
        return None
    predicate, x, fallback = ins.inputs
    unit = instructions.get(fallback)
    if unit is None or unit.op != "constant" or dict(unit.static)["value"] != 1:
        return None
    return x if _finite_nonzero(predicate, instructions) is x else None


def _finite_nonzero(predicate, instructions):
    """Return the input whose entries both conjuncts validate."""
    mask = instructions.get(predicate)
    if mask is None or mask.op != "logical_and":
        return None
    finite, different = map(instructions.get, mask.inputs)
    if finite is not None and finite.op == "ne":
        finite, different = different, finite
    if finite is None or finite.op != "isfinite":
        return None
    if different is None or different.op != "ne":
        return None
    (x,) = finite.inputs
    left, right = different.inputs
    if left is not x and right is not x:
        return None
    zero = instructions.get(right if left is x else left)
    if zero is None or zero.op != "constant" or dict(zero.static)["value"] != 0:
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
        return _Scalar(f"(if {value.text} ≠ (0 : 𝕜) then {value.text} else 1)", value.direction)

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
                return resolve(ins.inputs[0])
            return lower(ins, value, resolve, instructions)
        if value.source is not None:
            return resolve(value.source)
        if fallback is not None:
            return fallback(value)
        raise Unsupported("the exact expression uses an unbound program value")

    return resolve, instructions


def _reduction(dims, static, shape):
    """Return reduced axes and corresponding positions of surviving indices."""
    axes = static.get("axis")
    if axes is None:
        axes = tuple(range(len(dims)))
    elif isinstance(axes, int):
        axes = (axes,)
    if any(not -len(dims) <= axis < len(dims) for axis in axes):
        raise Unsupported("reduction axis outside the source rank")
    reduced = tuple(sorted(axis % len(dims) for axis in axes))
    if len(set(reduced)) != len(reduced):
        raise Unsupported("repeated reduction axis")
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


def _program_terms(body, bindings, fallback=None, *, nonzero=()):
    def lower(ins, value, resolve, instructions):
        divisor = _protected_divisor(ins, instructions)
        if (
            divisor is not None
            and divisor.dtype == value.dtype
            and _shape(divisor) == _shape(value)
        ):
            return _exact_divisor(resolve(divisor), nonzero)
        return _kernel(ins, value, resolve, nonzero)

    return _ssa_reader(body, bindings, lower, fallback)


def _kernel(ins, output, resolve, nonzero):
    op, static = ins.op, dict(ins.static)
    shape = _shape(output)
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
    if op == "directional":
        region, *arguments = ins.inputs
        count = len(region.params)
        points, tangents = arguments[:count], arguments[count:]
        bindings = {v: lambda v=v: resolve(v) for v in region.captures}

        def dual(point, tangent):
            a, d = resolve(point), resolve(tangent)
            return _Tensor(a.shape, lambda i: _Scalar(a.at(i).text, d.at(i).text), a.complex)

        bindings.update(
            (v, lambda p=p, d=d: dual(p, d))
            for v, p, d in zip(region.params, points, tangents, strict=True)
        )
        read, _ = _program_terms(region.body, bindings, nonzero=nonzero)
        value = read(_region_value(ins, output, region))
        return _Tensor(shape, lambda i: _Scalar(value.at(i).direction), value.complex)
    if len(ins.outputs) != 1:
        raise Unsupported(f"no exact semantics for multi-output kernel {op}")
    if any(not isinstance(value, Value) for value in ins.inputs):
        raise Unsupported(f"no exact region semantics for kernel {op}")
    args = tuple(map(resolve, ins.inputs))
    if op == "constant":
        value = static["value"]
        complex_ = output.dtype.kind == "c"
        scalar = value if not complex_ and isinstance(value, (bool, int)) else _number(value)
        return _Tensor(shape, lambda _: scalar, complex_)
    if op in ("zeros", "ones"):
        return _Tensor(
            shape, lambda _: _Scalar("0" if op == "zeros" else "1"), output.dtype.kind == "c"
        )
    if op == "arange":
        return _Tensor(shape, lambda i: i[0])
    if op == "eye":
        complex_ = output.dtype.kind == "c"
        return _Tensor(shape, lambda i: _indicator(i[0] == i[1], complex_), complex_)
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
    if op in ("add", "sub", "mul", "div"):
        left, right = args
        return _pointwise(op, shape, _scalars(left), _scalars(right))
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
    if op in ("matmul", "dot") and len(args) == 2:
        a, b = map(_scalars, args)
        if len(a.shape) == len(b.shape) == 1:
            return _einsum((a, b), ("i", "i"), "", ())
        return _matmul(a, b)
    if op == "einsum":
        operands, out = static["subscripts"].split("->")
        if "." in operands:
            raise Unsupported("ellipsis einsum has no exact certificate")
        return _einsum(tuple(map(_scalars, args)), operands.split(","), out, shape)
    if op in ("reshape", "expand_dims", "squeeze"):
        return args[0].reshape(shape)
    if op == "broadcast_to":
        (a,) = args
        return _Tensor(shape, lambda i: a.at(_broadcast(i, a.shape)), a.complex)
    if op == "transpose":
        return _transpose(args[0], tuple(reversed(range(len(shape)))))
    if op in ("moveaxis", "swapaxes"):
        if op == "moveaxis":
            source, destination = static["source"], static["destination"]
            source = (source,) if isinstance(source, int) else source
            destination = (destination,) if isinstance(destination, int) else destination
            source = tuple(i % len(shape) for i in source)
            order = [i for i in range(len(shape)) if i not in source]
            for i, axis in sorted(zip((i % len(shape) for i in destination), source, strict=True)):
                order.insert(i, axis)
        else:
            order = list(range(len(shape)))
            a, b = static["axis1"], static["axis2"]
            order[a], order[b] = order[b], order[a]
        return _transpose(args[0], tuple(order))
    if op == "getitem":
        return _get_item(args[0], static["index"], shape)
    if op == "diagonal":
        return _diagonal(_scalars(args[0]), static.get("offset", 0))
    if op == "diag" and len(args[0].shape) == 1:
        (a,) = map(_scalars, args)
        offset = static.get("k", 0)
        return _Tensor(
            shape,
            lambda i: a.at((min(i),)) if i[1] - i[0] == offset else _Scalar("0"),
            a.complex,
        )
    if op == "sum":
        (a,) = map(_scalars, args)
        axes, positions = _reduction(a.shape, static, shape)
        return _sum_tensor(a, axes, shape, positions)
    if op == "astype":
        (a,) = args
        if ins.inputs[0].dtype.kind not in "fc" or ins.outputs[0].dtype.kind not in "fc":
            raise Unsupported("discrete casts have no exact field semantics")
        if a.complex and ins.outputs[0].dtype.kind != "c":
            raise Unsupported("complex-to-real casts have no exact field semantics")
        return _Tensor(shape, a.at, output.dtype.kind == "c")
    if op in ("neg", "conj", "real"):
        (a,) = map(_scalars, args)
        if op == "conj":
            return _conjugate(a)
        if op == "real" and not a.complex:
            return a
        return _Tensor(shape, lambda i: _unary(op, a.at(i)), a.complex and op != "real")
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


def _scalars(a):
    def entry(i):
        value = a.at(i)
        return value if isinstance(value, _Scalar) else _number(value)

    return _Tensor(a.shape, entry, a.complex)


def _successful_value(record, instructions):
    value = record.value
    if isinstance(value, tuple):
        return value
    mask = instructions.get(value)
    if mask is not None and mask.op == "where":
        valid, good, failed = mask.inputs
        condition, sentinel = instructions.get(valid), instructions.get(failed)
        good_value = instructions.get(good)
        if (
            condition is not None
            and condition.op == "eq"
            and any(v is record.status for v in condition.inputs)
            and good_value is not None
            and good_value.op == "guard"
            and sentinel is not None
            and sentinel.op == "constant"
            and not isfinite(dict(sentinel.static)["value"])
        ):
            other = next((v for v in condition.inputs if v is not record.status), None)
            ok = instructions.get(other)
            if ok is not None and ok.op == "constant" and dict(ok.static)["value"] == 0:
                value = good
    return value


def _value_term(record, resolve, instructions):
    value = _successful_value(record, instructions)
    if isinstance(value, tuple):
        raise Unsupported("tuple-valued answers need a product certificate")
    return _scalars(resolve(value))
