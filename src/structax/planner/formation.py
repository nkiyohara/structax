"""Identify new dense coefficients from the live array operations of a candidate."""

from enum import Flag, auto
from math import prod

from ..fields import array_leaves
from ..ir import Region, Value
from ..kernels import Poly, declaration
from ..kernels.scans import scan_regions
from ..operators import Operator, operators_in, same
from ..queries import Apply
from .goals import make_query


def _matrix(shape, target):
    """Do not equate independent symbolic axes just because today's sizes match."""

    def matches(x, y):
        # A static slice length can be represented by an int or constant Poly.
        if isinstance(x, Poly) and isinstance(y, Poly):
            if any(m for m, _ in x.terms) and any(m for m, _ in y.terms):
                return x.terms == y.terms
        return int(x) == int(y)

    return len(shape) == 2 and any(
        matches(shape[0], a) and matches(shape[1], b) for a, b in (target, target[::-1])
    )


class _Origin(Flag):
    OTHER = 0
    DATA = auto()  # Includes compact storage, e.g. only the nonzero lags.
    COEFFICIENT = auto()  # A storage axis also matches a target axis.
    RHS = auto()
    BASIS = auto()
    COORDINATES = auto()
    BASIS_ACTION = auto()
    REDUCED_BASIS = auto()


_VIEWS = {
    "astype",
    "transpose",
    "conj",
    "reshape",
    "getitem",
    "expand_dims",
    "broadcast_to",
    "moveaxis",
    "flip",
    "pad",
    "split",
    "stack",
    "concatenate",
}
_COMPARISONS = {"eq", "ne", "lt", "le", "gt", "ge"}
_POINTWISE = _COMPARISONS | {
    "add",
    "sub",
    "neg",
    "mul",
    "div",
    "mod",
    "remainder",
    "abs",
    "maximum",
    "logical_and",
    "logical_or",
    "logical_not",
    "where",
    "real",
    "imag",
    "power",
    "pow",
    "sqrt",
    "exp",
    "log",
    "cos",
}


def _forms_matrix(ins, inputs, origins, target, source):
    if not any(_matrix(v.shape, target) for v in ins.outputs):
        return False
    if ins.op == "diag":
        return True
    if not source & _Origin.COEFFICIENT or source & _Origin.RHS:
        return False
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
    if ins.op in {"constant", "zeros", "ones"}:
        # The optional placement argument supplies no entries.
        return _Origin.OTHER
    if ins.op == "argsort":
        # Ordering columns by eigenvalue only supplies a permutation.
        return source & _Origin.COORDINATES
    if ins.op in {"check", "verify"}:
        return _Origin.OTHER
    if ins.op in _VIEWS:
        return source

    data = source & (_Origin.DATA | _Origin.COEFFICIENT | _Origin.RHS)
    if ins.op in {"scatter", "scatter_add"}:
        # Destination positions can be supplied as constants. Keep the origin
        # on a flat destination too, until a later view exposes both axes.
        source |= _Origin.COORDINATES
    elif ins.op in {"matmul", "einsum", "outer"}:
        if not source & _Origin.BASIS:
            return data
    elif ins.op == "call" and source == _Origin.COORDINATES:
        # grid_coordinates lowers modular index arithmetic to a callback.
        return source
    elif ins.op in {"sum", "max"} and source & _Origin.BASIS:
        return data | _Origin.REDUCED_BASIS
    elif ins.op not in _POINTWISE and ins.op != "gather":
        # Reductions consume a row. Numerical kernels (including eigensolvers)
        # need not return a basis just because one was used to compute them.
        return data

    if source & _Origin.RHS:
        return data
    if source & (_Origin.BASIS | _Origin.COORDINATES):
        if source & _Origin.DATA:
            return data | _Origin.BASIS_ACTION
        # Normalizing a basis by phases computed from its own columns
        # produces numerical eigenvectors, unlike scaling by a literal.
        if ins.op == "mul" and source & _Origin.REDUCED_BASIS:
            return data
        if ins.op in _COMPARISONS:
            return _Origin.BASIS
    return source


def _assembles(body, target, coefficients, rhs):
    """Propagate origins through a call's actual arguments and individual outputs."""
    axes = {Poly.constant(x).terms for x in target}
    outer = dict.fromkeys(array_leaves(rhs), _Origin.RHS)
    for value in coefficients:
        outer[value] = _Origin.DATA
        if any(Poly.constant(dim).terms in axes for dim in value.shape):
            outer[value] |= _Origin.COEFFICIENT
    summaries = {}

    def bind(scope, outputs, origins):
        # A row action fits. Stacking, reshaping or broadcasting can complete it.
        for value, origin in zip(outputs, origins, strict=True):
            if origin & _Origin.BASIS_ACTION and _matrix(value.shape, target):
                return True
            scope[value] = origin
        return False

    def region_results(ins, scope, scan):
        """Return each region's output origins, or None on a nested violation."""
        results: list[_Origin] = []
        for spec in declaration(ins.op).regions(*ins.inputs, **dict(ins.static)):
            if spec.position >= len(ins.inputs):
                continue
            region = ins.inputs[spec.position]
            child = {v: scope.get(v, _Origin.OTHER) for v in region.captures}
            for param, (actual, _) in zip(region.params, spec.parameters, strict=True):
                child[param] = scope.get(actual, _Origin.OTHER)
            # A scan step can read coordinates written by a previous step.
            # Join carry origins until stable, bounded by the finite flag set.
            while True:
                if visit(region.body, child):
                    return None
                if not scan:
                    break
                carry = region.params[0]
                updated = child[carry] | child.get(region.results[0], _Origin.OTHER)
                if updated == child[carry]:
                    break
                child[carry] = updated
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
                if bind(scope, ins.outputs, summaries[key]):
                    return True
                continue

            source = _Origin.OTHER
            for origin in origins:
                source |= origin
            if any(isinstance(v, Region) for v in ins.inputs):
                scan = declaration(ins.op).regions is scan_regions
                results = region_results(ins, scope, scan)
                if results is None:
                    return True
                if ins.op == "map" or scan:
                    # Maps and scans have one output per result, then status.
                    if bind(scope, ins.outputs[:-1], results):
                        return True
                    continue
                for origin in results:
                    source |= origin & (_Origin.DATA | _Origin.COEFFICIENT | _Origin.RHS)
            if _forms_matrix(ins, inputs, origins, target, source):
                return True
            origin = _output_origin(ins, source, origins)
            if bind(scope, ins.outputs, (origin,) * len(ins.outputs)):
                return True
        return False

    formed = visit(body, outer)
    return formed, {v for v, origin in outer.items() if origin & _Origin.BASIS}


def forms_coefficient(operator, body, holes, limit, *, result=None, rhs=()):
    """Account for a stored result, explicit assembly or an action on a full basis.

    A returned eigenbasis, a matrix of right-hand sides and an existing dense
    input do not by themselves imply materialization of the coefficient.
    This check sees SSA, including outlined bodies and declared regions. Opaque
    external kernels must enforce limits on their own internal allocations.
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
    assembled, bases = _assembles(body, shape, coefficients, rhs)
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
