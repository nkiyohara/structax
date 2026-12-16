"""Bind local kernel contracts to a closed SSA graph by operand identity."""

from dataclasses import dataclass
from math import copysign, isnan
from typing import Any

import numpy as np

from ...errors import Unsupported
from ...ir import Builder, Instruction, Program, Value
from ...ir.optimize import Rewrite
from ...ir.program import live
from ...kernels import Poly
from ._tensor import _shape


def require(condition, reason: str) -> None:
    if not condition:
        raise Unsupported(f"Expected {reason} in the checked solve")


def _exact(x: object, y: object) -> bool:
    """Equal values of the same types, so 0.0 or False never stands for the integer 0."""
    if type(x) is not type(y):
        return False
    if type(x) in (tuple, list):
        assert isinstance(x, (tuple, list)) and isinstance(y, (tuple, list))
        return len(x) == len(y) and all(map(_exact, x, y))
    if type(x) is dict:
        assert isinstance(x, dict) and isinstance(y, dict)
        return x.keys() == y.keys() and all(_exact(x[k], y[k]) for k in x)
    # Identity first, as dict equality does, so a shared NaN constant still matches itself.
    return x is y or bool(x == y)


def _static(ins: Instruction, attrs: dict[str, object]) -> bool:
    """The instruction carries exactly these static arguments, compared by type and value."""
    return len(ins.static) == len(attrs) and _exact(dict(ins.static), attrs)


def _size(x: object) -> int:
    """An executable static size: an integer or a symbolic size with an integer value."""
    if type(x) is int:
        return x
    if type(x) is Poly and type(x.value) is int:
        return x.value
    raise Unsupported("Expected an integer static size in the checked solve")


def _sizes(shape: object) -> tuple[int, ...]:
    """The executable static shape of a reshape or a filled array."""
    if type(shape) is not tuple:
        raise Unsupported("Expected a static shape in the checked solve")
    return tuple(map(_size, shape))


def _stored(value: object, dtype: object) -> bool:
    """NumPy converts this literal to the dtype. It refuses a complex one for a real dtype."""
    real = isinstance(dtype, np.dtype) and dtype.kind != "c"
    return not (real and isinstance(value, (complex, np.complexfloating)))


def _all_live(program: Program) -> bool:
    """Every instruction feeds a result. An execution also runs the ones that do not."""
    leaves = tuple(v for record in program.results for v in record.leaves())
    return len(live(program.body, leaves)[0]) == len(program.body)


def _nan(ins: Instruction | None, dtype: object) -> bool:
    """A NaN literal of exactly this dtype, with no other static arguments."""
    if ins is None or ins.op != "constant":
        return False
    value = dict(ins.static).get("value")
    return type(value) is float and isnan(value) and _static(ins, {"dtype": dtype, "value": value})


def _same_literal(x: object, y: object, dtype: object) -> bool:
    """Both literals store the same bits in this floating dtype.

    Sharing merges 2 and 2.0 of one floating dtype and keeps either spelling. Integer and
    Boolean storage keep the exact comparison, since it also reads status codes.
    """
    if not (isinstance(dtype, np.dtype) and dtype.kind == "f"):
        return False
    if not (type(x) in (int, float) and type(y) in (int, float)):
        return False
    assert isinstance(x, (int, float)) and isinstance(y, (int, float))
    if isnan(x) and isnan(y):
        return True
    return x == y and (x != 0 or copysign(1, x) == copysign(1, y))


def _same_call(a: Instruction, b: Instruction) -> bool:
    if a.op != b.op or len(a.inputs) != len(b.inputs) or len(a.outputs) != len(b.outputs):
        return False
    if len(a.static) != len(b.static):
        return False
    attrs: dict[str, object] = dict(a.static)
    if _static(b, attrs):
        return True
    if a.op != "constant":
        return False
    other: dict[str, object] = dict(b.static)
    x, y = attrs.pop("value"), other.pop("value")
    return _exact(attrs, other) and _same_literal(x, y, attrs["dtype"])


class Graph:
    """Each result has one producer. Keep all uses of a multi-result call together."""

    def __init__(self, program: Program):
        self.program = program
        self.defs = {out: ins for ins in program.body for out in ins.outputs}
        self.used: set[Value] = set()
        self.body = program.body

    def one(self, op: str, **attrs) -> Instruction:
        candidates = [ins for ins in self.body if ins.op == op and _static(ins, attrs)]
        require(len(candidates) == 1, f"one {op} with attributes {attrs}")
        (ins,) = candidates
        self.used.update(ins.outputs)
        return ins

    def read(self, v: Value, op: str, arity: int, **attrs) -> tuple[Value, ...]:
        ins = self.defs.get(v)
        if (
            ins is None
            or ins.op != op
            or len(ins.inputs) != arity
            or ins.outputs != (v,)
            or not _static(ins, attrs)
        ):
            raise Unsupported(f"Expected {op} with {arity} operands in the checked solve")
        self.used.add(v)
        return ins.inputs

    def literal(self, v: Value, dtype):
        ins = self.defs.get(v)
        if ins is None or ins.op != "constant":
            raise Unsupported("Expected a scalar constant in the checked solve")
        x = dict(ins.static)["value"]
        self.read(v, "constant", 0, dtype=dtype, value=x)
        require(
            not v.shape and v.dtype == dtype and _stored(x, dtype),
            "a scalar of the declared dtype",
        )
        return x

    def close(self) -> None:
        """Require that the proof read each instruction and that a result needs it."""
        require(
            self.used == self.defs.keys() and _all_live(self.program),
            "every instruction accounted for",
        )

    def unguard(self, v: Value) -> Value:
        require(v.guards, "a nonempty value guard")
        x, *statuses = self.read(v, "guard", 1 + len(v.guards))
        require(
            v.source is (x if x.source is None else x.source)
            and tuple(statuses) == v.guards
            and v.dtype == x.dtype
            and v.shape == x.shape
            and set(x.guards) <= set(statuses),
            "a guard preserving its value and all inherited checks",
        )
        return x

    def guarded_result(self, raw: Value) -> Value:
        """Only the guarded solution may enter the correction region."""
        guards = [i.outputs[0] for i in self.body if i.op == "guard" and i.inputs[0] is raw]
        require(len(guards) == 1 and self.unguard(guards[0]) is raw, "one guarded substitution")
        return guards[0]

    def match(
        self,
        trace: Builder,
        roots: tuple[tuple[Value, Value], ...],
        *,
        holes: tuple[Value, ...] = (),
    ) -> dict[Value, Value]:
        """Match a traced numerical predicate up to sharing, pinning each external input.

        A hole records the SSA register read by the predicate. The caller proves
        its meaning separately. Compare both outputs of frexp even if one is dead.
        """
        rewrite = Rewrite()
        definitions = {out: ins for ins in rewrite.block(trace.body) for out in ins.outputs}
        bound: dict[Value, Value] = {}
        pending = [(rewrite.resolve(pattern), v) for pattern, v in roots]
        while pending:
            pattern, actual = pending.pop()
            if pattern in bound:
                require(bound[pattern] is actual, "consistent reuse of a predicate operand")
                continue
            require(
                pattern.dtype == actual.dtype and _shape(pattern) == _shape(actual),
                "matching predicate shapes and dtypes",
            )
            if pattern in holes:
                bound[pattern] = actual
                continue
            if pattern not in definitions:
                require(pattern is actual, "the original operand of the numerical predicate")
                continue
            op = definitions[pattern]
            call = self.defs.get(actual)
            if call is None or not _same_call(op, call):
                raise Unsupported(f"Expected {op.op} in the numerical predicate")
            for x, y in zip(op.outputs, call.outputs, strict=True):
                require(x.dtype == y.dtype and _shape(x) == _shape(y), "typed predicate results")
                bound[x] = y
                self.used.add(y)
            require(bound[pattern] is actual, f"the correct {op.op} result index")
            pending.extend(zip(op.inputs, call.inputs, strict=True))
        require(all(hole in bound for hole in holes), "all numerical predicate operands")
        return bound


def row_slice(graph: Graph, v: Value, whole: Value) -> tuple[int, int]:
    """The first and last row bound of a static row slice with all columns."""
    ins = graph.defs.get(v)
    if ins is None:
        raise Unsupported("Expected a static row slice in the checked solve")
    index: tuple[tuple[Any, ...], ...] = dict(ins.static).get("index", ())
    require(
        ins.op == "getitem"
        and ins.inputs == (whole,)
        and len(ins.static) == 1
        and type(index) is tuple
        and len(index) == 1
        and type(index[0]) is tuple
        and len(index[0]) == 4
        and index[0][0] == "slice"
        and index[0][3] is None,
        "a static row slice",
    )
    _, start, stop, _ = index[0]
    rows = (_size(start), _size(stop))
    require(
        0 <= rows[0] < rows[1] <= _shape(whole)[0]
        and _shape(v) == (rows[1] - rows[0], *_shape(whole)[1:])
        and v.dtype == whole.dtype,
        "a nonempty row slice",
    )
    graph.used.add(v)
    return rows


def row_stack(graph: Graph, v: Value) -> tuple[Value, ...]:
    """The two row blocks that a concatenation holds in order."""
    parts = graph.read(v, "concatenate", 2, axis=0)
    require(
        len({_shape(x)[1:] for x in (v, *parts)}) == 1
        and sum(_shape(x)[0] for x in parts) == _shape(v)[0]
        and all(x.dtype == v.dtype for x in parts),
        "a row concatenation of two blocks",
    )
    return parts


@dataclass(frozen=True)
class Factors:
    """The SSA operands for the exact contract of `Structax.IR.PivotedSolve.solve`."""

    core: Value
    projected: Value
    packed: Value
    guarded: Value
    solution: Value
    rows: Value | None
    intermediate: Value | None


def pivoted_solve(graph: Graph, r: int, m: int, dtype: np.dtype) -> Factors:
    """Require P A = L U, L Y = P B and U Z = Y to use one LU and one row map."""
    lu = graph.one("lu")
    (core,) = lu.inputs
    packed, pivots = lu.outputs
    fwd = graph.one("solve_triangular", lower=True, orientation="plain", unit=True)
    back = graph.one("solve_triangular", lower=False, orientation="plain", unit=False)
    guarded, permuted = fwd.inputs
    (y,) = fwd.outputs
    (z,) = back.outputs
    projected, rows = graph.read(permuted, "gather", 2)
    require(
        graph.unguard(guarded) is packed
        and back.inputs == (guarded, y)
        and graph.read(rows, "pivots_to_permutation", 1) == (pivots,),
        "shared packed factors and the same LU permutation on the right-hand side",
    )
    require(
        all(v.dtype == dtype and _shape(v) == (r, r) for v in (core, packed, guarded))
        and all(v.dtype == dtype and _shape(v) == (r, m) for v in (projected, permuted, y, z))
        and all(v.dtype == np.dtype("int32") and _shape(v) == (r,) for v in (pivots, rows)),
        "square LU factors and a dimension-preserving row permutation",
    )
    return Factors(core, projected, packed, guarded, graph.guarded_result(z), rows, None)


def cholesky_solve(graph: Graph, r: int, m: int, dtype: np.dtype) -> Factors:
    """Use the same L in L Y = B and Lᵀ Z = Y, with identity row map."""
    factor = graph.one("cholesky")
    (core,) = factor.inputs
    (packed,) = factor.outputs
    fwd = graph.one("solve_triangular", lower=True, orientation="plain", unit=False)
    back = graph.one("solve_triangular", lower=True, orientation="adjoint", unit=False)
    guarded, projected = fwd.inputs
    (y,) = fwd.outputs
    (z,) = back.outputs
    second, forward = back.inputs
    require(
        graph.unguard(guarded) is packed
        and second is guarded
        and graph.unguard(forward) is y
        and all(v.dtype == dtype and _shape(v) == (r, r) for v in (core, packed, guarded))
        and all(v.dtype == dtype and _shape(v) == (r, m) for v in (projected, y, forward, z)),
        "two compatible substitutions with one Cholesky factor",
    )
    return Factors(core, projected, packed, guarded, graph.guarded_result(z), None, forward)
