"""Identify new dense coefficients from the live array operations of a candidate."""

from enum import Flag, auto
from math import prod

from ..fields import array_leaves
from ..ir import Region, Value
from ..kernels import Poly, declaration
from ..operators import Operator, operators_in, same
from ..queries import Apply
from .goals import make_query


def _matrix(shape, target):
    """Do not equate independent symbolic axes just because today's sizes match."""

    def matches(x, y):
        return (
            Poly.constant(x).terms == Poly.constant(y).terms
            if isinstance(x, Poly) and isinstance(y, Poly)
            else int(x) == int(y)
        )

    return len(shape) == 2 and any(
        matches(shape[0], a) and matches(shape[1], b) for a, b in (target, target[::-1])
    )


class _Origin(Flag):
    OTHER = 0
    COEFFICIENT = auto()
    BASIS = auto()
    COORDINATES = auto()
    BASIS_ACTION = auto()


def _applies_to_basis(ins, source):
    return (
        _Origin.BASIS in source
        and _Origin.COEFFICIENT in source
        and ins.op in {"matmul", "mul", "einsum", "where", "broadcast_to"}
    )


def _forms_matrix(ins, inputs, origins, target, source):
    if not any(_matrix(v.shape, target) for v in ins.outputs):
        return False
    if ins.op == "diag":
        return True
    if not source & _Origin.COEFFICIENT:
        return False
    if _applies_to_basis(ins, source):
        return True
    # A Gram contraction on rank axes is not a new coefficient merely
    # because rank and a fixed output dimension coincide.
    return (
        ins.op in {"matmul", "mul", "einsum"}
        and len(inputs) >= 2
        and all(
            origin & _Origin.COEFFICIENT and not _matrix(v.shape, target)
            for v, origin in zip(inputs, origins, strict=True)
        )
        and (
            all(
                Poly.constant(x).terms == Poly.constant(y).terms
                for x, y in zip(ins.outputs[0].shape, target, strict=True)
            )
            or all(prod(map(int, v.shape)) < prod(map(int, target)) for v in inputs)
        )
    )


def _output_origin(ins, source, origins):
    if ins.op == "guard":
        return origins[0]
    if ins.op == "arange":
        return _Origin.COORDINATES
    if ins.op == "eye" or (ins.op == "one_hot" and source & _Origin.COORDINATES):
        return _Origin.BASIS
    # A change of representation preserves a basis. A computed
    # eigenvector matrix that happened to start at an identity need not.
    if ins.op in {"astype", "transpose", "conj", "reshape"}:
        return source
    if _applies_to_basis(ins, source):
        # One action fits the budget. Stacking its results can form the full matrix.
        return _Origin.COEFFICIENT | _Origin.BASIS_ACTION
    return source & _Origin.COEFFICIENT


def _assembles(body, target, coefficients):
    """Propagate origins through a call's actual arguments and individual outputs."""
    axes = {Poly.constant(x).terms for x in target}
    outer = {
        value: _Origin.COEFFICIENT
        for value in coefficients
        if any(Poly.constant(dim).terms in axes for dim in value.shape)
    }
    summaries = {}

    def region_results(ins, scope):
        """Return each region's output origins, or None on a nested violation."""
        results = []
        for spec in declaration(ins.op).regions(*ins.inputs, **dict(ins.static)):
            if spec.position >= len(ins.inputs):
                continue
            region = ins.inputs[spec.position]
            child = {v: scope.get(v, _Origin.OTHER) for v in region.captures}
            for param, (actual, _) in zip(region.params, spec.parameters, strict=True):
                child[param] = scope.get(actual, _Origin.OTHER)
            if visit(region.body, child):
                return None
            results.extend(child.get(v, _Origin.OTHER) for v in region.results)
        return results

    def visit(body, scope):
        for ins in body:
            inputs = tuple(v for v in ins.inputs if isinstance(v, Value))
            origins = tuple(scope.get(v, _Origin.OTHER) for v in inputs)
            if (program := ins.outlined) is not None:
                # The same definition can be called on a basis and on a RHS.
                key = id(program), origins
                if key not in summaries:
                    child = dict(zip(program.inputs, origins, strict=True))
                    if visit(program.body, child):
                        return True
                    (record,) = program.results
                    summaries[key] = tuple(child.get(v, _Origin.OTHER) for v in record.leaves())
                scope.update(zip(ins.outputs, summaries[key], strict=True))
                continue

            source = _Origin.OTHER
            for origin in origins:
                source |= origin
            if any(isinstance(v, Region) for v in ins.inputs):
                results = region_results(ins, scope)
                if results is None:
                    return True
                if ins.op == "map":
                    # Each result is stacked independently. The last output is status.
                    for value, origin in zip(ins.outputs[:-1], results, strict=True):
                        if origin & _Origin.BASIS_ACTION and _matrix(value.shape, target):
                            return True
                        scope[value] = origin
                    continue
                for origin in results:
                    source |= origin & _Origin.COEFFICIENT
            if _forms_matrix(ins, inputs, origins, target, source):
                return True
            scope.update(dict.fromkeys(ins.outputs, _output_origin(ins, source, origins)))
        return False

    formed = visit(body, outer)
    return formed, {v for v, origin in outer.items() if origin & _Origin.BASIS}


def forms_coefficient(operator, body, holes, limit, *, result=None):
    """Account for a stored result, explicit assembly or an action on a full basis.

    A returned eigenbasis, a matrix of right-hand sides and an existing dense
    input do not by themselves imply materialization of the coefficient.
    """
    if not isinstance(operator, Operator) or operator.stored_matrix is not None:
        return False
    shape = operator.shape
    if prod(map(int, shape)) <= limit:
        return False
    coefficients = set(array_leaves(operator))
    if result is not None:
        for part in operators_in(result):
            matrix = part.stored_matrix
            if (
                isinstance(matrix, Value)
                and matrix not in coefficients
                and _matrix(matrix.shape, shape)
            ):
                return True
    assembled, bases = _assembles(body, shape, coefficients)
    if assembled:
        return True
    for need, args, *_ in holes:
        if need.query is Apply and not bases.isdisjoint(args):
            action = make_query(need, args, selected=False)
            if (
                action.vector in bases
                and same(action.operator, operator)
                and len(action.vector.shape) == 2
                and action.vector.shape[1] == action.operator.shape[1]
            ):
                return True
    return False
