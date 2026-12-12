"""Identify new dense coefficients from the live array operations of a candidate."""

from math import prod

from ..fields import array_leaves
from ..ir import Region, Value
from ..ir.program import instructions
from ..kernels import Poly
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


def _assembles(body, target, coefficients):
    """Track thin factors and coordinate bases separately from supplied right-hand sides."""
    # A static time horizon and a rank axis can have equal lengths without
    # sharing an index. Only stored coefficient axes seed this data flow.
    axes = {Poly.constant(x).terms for x in target}
    derived = {
        value
        for value in coefficients
        if any(Poly.constant(dim).terms in axes for dim in value.shape)
    }
    bases = set()
    coordinates = set()
    for ins in body:
        inputs = tuple(v for v in ins.inputs if isinstance(v, Value))
        depends = not derived.isdisjoint(inputs)
        if ins.op == "arange":
            coordinates.update(ins.outputs)
        basis = (
            ins.op == "eye"
            or (ins.op == "one_hot" and not coordinates.isdisjoint(inputs))
            or not bases.isdisjoint(inputs)
        )
        if depends:
            derived.update(ins.outputs)
        # Only representation-preserving operations pass a coordinate
        # basis through. Eigenvector actions can start from an identity too.
        if basis and ins.op in {
            "eye",
            "one_hot",
            "astype",
            "transpose",
            "conj",
            "guard",
            "reshape",
        }:
            bases.update(ins.outputs)
        if not any(_matrix(v.shape, target) for v in ins.outputs):
            continue
        if ins.op == "diag":
            return True, bases
        if depends and ins.op in {"matmul", "mul", "einsum", "where", "broadcast_to"}:
            if basis or (
                ins.op in {"matmul", "mul", "einsum"}
                and len(inputs) >= 2
                and all(v in derived and not _matrix(v.shape, target) for v in inputs)
                # A Gram contraction on rank axes is not a new coefficient
                # merely because rank and a fixed output dimension coincide.
                and (
                    all(
                        Poly.constant(x).terms == Poly.constant(y).terms
                        for x, y in zip(ins.outputs[0].shape, target, strict=True)
                    )
                    or all(prod(map(int, v.shape)) < prod(map(int, target)) for v in inputs)
                )
            ):
                return True, bases
    return False, bases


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
    for ins in instructions(body):
        for block in ins.blocks():
            sources = (
                (*block.params, *block.captures) if isinstance(block, Region) else block.inputs
            )
            if _assembles(block.body, shape, sources)[0]:
                return True
    return False
