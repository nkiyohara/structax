"""Identify new dense coefficients from the live array operations of a candidate."""

from enum import Flag, auto
from math import prod

from ..fields import array_leaves
from ..ir import Region, Value
from ..ir.program import dependencies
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
    DATA = auto()  # Compact operator storage, including scalars and short bands.
    STORED = auto()  # Entries already available at full size.
    FLAT_RHS = auto()
    RHS = auto()
    VECTORS = auto()  # Numerical eigenvectors or singular vectors.
    BASIS = auto()
    COORDINATES = auto()
    REDUCED_BASIS = auto()
    MATRIX_INPUT = RHS | VECTORS | STORED


def _output_origin(ins, value, source, origins):
    """Keep all dependencies unless the kernel assigns a different result role."""
    if ins.op == "guard":
        return origins[0]
    if ins.op == "reshape" and source == _Origin.FLAT_RHS and value.ndim >= 2:
        # A Kronecker action unfolds a full vector into a matrix of columns.
        return _Origin.RHS
    if ins.op == "diag":
        return source | _Origin.DATA
    if ins.op == "arange":
        return _Origin.COORDINATES
    if ins.op == "eye":
        return _Origin.BASIS
    if ins.op == "one_hot" and source & _Origin.COORDINATES:
        return source | _Origin.BASIS
    if ins.op in {"constant", "zeros", "ones", "check", "verify"}:
        # Placement arguments and success codes supply no coefficient entries.
        return _Origin.OTHER
    if ins.op == "argsort":
        return source & _Origin.COORDINATES
    if ins.op in {"eigh", "svd"} and value.ndim >= 2:
        return _Origin.VECTORS
    if ins.op in {"sum", "max"} and source & _Origin.BASIS and value.ndim:
        return (source & ~_Origin.BASIS) | _Origin.REDUCED_BASIS
    if (
        ins.op == "mul"
        and source & _Origin.BASIS
        and source & _Origin.REDUCED_BASIS
        and not source & _Origin.DATA
    ):
        # Eigenvector phases computed from the columns normalize a numerical basis.
        return _Origin.VECTORS
    if ins.op in {"eq", "ne", "lt", "le", "gt", "ge", "is_zero"} and source & _Origin.COORDINATES:
        source |= _Origin.BASIS
    return source


def _assembles(body, target, coefficients, rhs, readouts):
    """Propagate origins through a call's actual arguments and individual outputs."""
    size = tuple(map(int, target))
    outer = {}
    for v in array_leaves(rhs):
        if v.ndim >= 2:
            outer[v] = _Origin.RHS
        elif v.ndim == 1 and int(v.shape[0]) >= prod(size):
            outer[v] = _Origin.FLAT_RHS
    for value in coefficients:
        # A square leaf may have separate symbolic row and column names.
        stored = tuple(map(int, value.shape)) in (size, size[::-1])
        outer[value] = _Origin.STORED if stored else _Origin.DATA
    summaries = {}

    def origin_of(scope, value):
        # A fragment can also receive a stored matrix via an unbound form
        # or an external input. Replay resolves the actual producer.
        if value in scope:
            return scope[value]
        return _Origin.STORED if _matrix(value.shape, target) else _Origin.OTHER

    def bind(scope, outputs, origins, allowed):
        # A row action fits. Stacking, reshaping or broadcasting can complete it.
        for value, origin in zip(outputs, origins, strict=True):
            if not value.ndim:
                # A scalar fill cannot make a new matrix an existing RHS or basis.
                origin &= ~(_Origin.MATRIX_INPUT | _Origin.FLAT_RHS)
            if value in allowed:
                origin = _Origin.STORED
            elif (
                origin & _Origin.DATA
                and not origin & _Origin.MATRIX_INPUT
                and _matrix(value.shape, target)
            ):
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
            child = {v: origin_of(scope, v) for v in region.captures}
            for param, (actual, _) in zip(region.params, spec.parameters, strict=True):
                child[param] = origin_of(scope, actual)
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

    def visit(body, scope, requested=()):
        # Scope an allowance to the live producer of this particular result,
        # including the corresponding return values inside outlined calls.
        allowed: set[Value] = set()
        if requested:
            needed = set(requested)
            for ins in reversed(body):
                if not needed.isdisjoint(ins.outputs):
                    needed.update(dependencies(ins.inputs))
            allowed.update(v for v in needed if _matrix(v.shape, target))
        for ins in body:
            inputs = tuple(v for v in ins.inputs if isinstance(v, Value))
            origins = tuple(origin_of(scope, v) for v in inputs)
            if (program := ins.outlined) is not None:
                # The same definition can be called on a basis and on a RHS.
                (record,) = program.results
                selected = tuple(
                    v for out, v in zip(ins.outputs, record.leaves(), strict=True) if out in allowed
                )
                key = id(program), origins, selected
                if key not in summaries:
                    child = dict(zip(program.inputs, origins, strict=True))
                    if visit(program.body, child, selected):
                        return True
                    summaries[key] = tuple(child.get(v, _Origin.OTHER) for v in record.leaves())
                if bind(scope, ins.outputs, summaries[key], allowed):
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
                    if bind(scope, ins.outputs[:-1], results, allowed):
                        return True
                    continue
                for origin in results:
                    source |= origin
            outputs = tuple(_output_origin(ins, v, source, origins) for v in ins.outputs)
            if bind(scope, ins.outputs, outputs, allowed):
                return True
        return False

    formed = visit(body, outer, tuple(v for v in readouts if _matrix(v.shape, target)))
    return formed, {
        v
        for v, origin in outer.items()
        if origin & _Origin.BASIS and not origin & _Origin.MATRIX_INPUT
    }


def forms_coefficient(operator, body, holes, limit, *, result=None, rhs=(), readouts=()):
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
    assembled, bases = _assembles(body, shape, coefficients, rhs, readouts)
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
