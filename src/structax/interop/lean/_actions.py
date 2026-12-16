"""Bind a dense action query and its whole final SSA to Structax.IR.sound."""

from collections.abc import Set
from math import isnan
from pathlib import Path

import numpy as np

from ...backends import by_name
from ...errors import Unsupported
from ...ir import Instruction, Program, Value, run
from ...ir.layout import InputLayout, InputSlot, input_slots
from ...ir.program import Output
from ...operators import Dense, Product, Sum
from ...queries import Apply
from ._bounds import VerifiedRun
from ._checked import _CheckedExecution, _ir_contract
from ._kernel import _all_live, _exact, _sizes, _static, _stored
from ._registers import (
    Registers,
    dense_expression,
    ir_header,
    real_weight,
    shape_type,
    unchanged_inputs,
)
from ._tensor import _shape

_ARITHMETIC = frozenset({"matmul", "transpose", "conj", "add", "mul", "neg"})
_BOUNDARY = frozenset(
    {
        "all",
        "check",
        "constant",
        "eq",
        "guard",
        "isfinite",
        "logical_and",
        "max",
        "maximum",
        "where",
        "zeros",
    }
)
_DTYPES = tuple(map(np.dtype, ("float32", "float64", "complex64", "complex128")))
_INT = np.dtype("int32")
_BOOL = np.dtype("bool")


def _require(ok, reason: str) -> None:
    if not ok:
        raise Unsupported(f"Checked actions require {reason}")


def _combine(op: str, items: list[str]) -> str:
    _require(items, "nonempty products and sums")
    expression = items[0]
    for item in items[1:]:
        expression = f"(.{op} {expression} {item})"
    return expression


def _query(query, slots: tuple[InputSlot, ...], dtype: np.dtype) -> tuple[str, str]:
    """Interpret only the original layout. Neither the graph nor the SSA is in scope."""

    def read(slot: InputSlot) -> str:
        _require(
            type(slot) is InputSlot and 0 <= slot.index < len(slots) and slot == slots[slot.index],
            "consistent input slots",
        )
        return f"(.input (reg inputs {slot.index}))"

    def operator(a) -> str:
        _require(not a.properties, "operators without property assumptions")
        if type(a) is Product:
            return _combine("mul", [operator(part) for part in a.factors])
        if type(a) is Sum:
            parts = []
            for weight, part in zip(a.weights, a.terms, strict=True):
                x = operator(part)
                c = real_weight(weight, dtype)
                parts.append(x if weight == 1 else f"(.scale {c} {x})")
            return _combine("add", parts)
        if type(a) is not Dense:
            raise Unsupported(f"No checked dense action for {type(a).__name__}")
        return dense_expression(a, read(a.matrix))

    _require(
        type(query) is Apply and query.method is None and query.key is None,
        "a plain action or flat tuple of actions",
    )
    op, rhs = operator(query.operator), read(query.vector)
    shape = (int(query.operator.shape[0]), *query.vector.shape[1:])
    return shape_type(shape), f"(.mul {op} {rhs})"


class _Lowering:
    """Encode arithmetic once in execution order and retain all three status edges.

    A caller that gives a value its own start slot passes it in `slots`. Values in
    `moved` come from array casts, which the caller checks.
    """

    def __init__(
        self,
        program: Program,
        dtype: np.dtype,
        *,
        slots: tuple[Value, ...] = (),
        moved: Set[Value] = frozenset(),
    ):
        self.dtype = dtype
        self.defs: dict[Value, Instruction] = {}
        self.used: set[Value] = set(moved)
        self.scope = "finished" if slots else "scope"
        self.registers = Registers((*slots, *program.inputs), "start" if slots else "inputs")
        for ins in program.body:
            _require(len(ins.outputs) == 1, "single-result operations")
            (v,) = ins.outputs
            _require(not v.repeats, "straight-line instructions")
            if ins.op != "guard":
                _require(v.source is None, "no implicit operand remapping")
            if ins.op not in ("guard", "where") or v.dtype != self.dtype:
                _require(not v.guards, "guards only on returned arithmetic")
            self.defs[v] = ins
            if ins.op in _ARITHMETIC:
                _require(v.dtype == dtype, "uniform arithmetic")
                self.used.add(v)
                self.registers.arithmetic(
                    ins, lambda x: real_weight(self._literal(x, dtype), dtype)
                )

    def _take(self, v: Value, name: str, arity: int, dtype, shape, /, **attributes):
        ins = self.defs.get(v)
        if (
            ins is None
            or ins.op != name
            or len(ins.inputs) != arity
            or v.dtype != dtype
            or _shape(v) != shape
            or not _static(ins, attributes)
        ):
            raise Unsupported(f"Expected a typed {name} with {arity} operands and shape {shape}")
        self.used.add(v)
        return ins.inputs

    def _literal(self, v: Value, dtype):
        ins = self.defs.get(v)
        _require(ins is not None and ins.op == "constant", "a literal")
        value = dict(self.defs[v].static).get("value")
        self._take(v, "constant", 0, dtype, (), value=value, dtype=dtype)
        _require(_stored(value, dtype), "a literal of the declared dtype")
        return value

    def _success(self, condition: Value, columns: tuple[int, ...]) -> Value:
        status, zero = self._take(condition, "eq", 2, _BOOL, columns)
        _require(_exact(self._literal(zero, _INT), 0), "status equality to OK")
        return status

    def _status(self, v: Value, shape: tuple[int, ...]) -> str:
        """A scalar zero can seed a join. Finite observations retain the tested register."""
        ins = self.defs.get(v)
        if ins is None:
            raise Unsupported("Missing status producer")
        columns = shape[1:]
        if ins.op == "constant":
            _require(_exact(self._literal(v, _INT), 0), "an initial OK status")
            return ".zero"
        if ins.op == "zeros":
            declared = dict(ins.static).get("shape")
            self._take(v, "zeros", 0, _INT, columns, dtype=_INT, shape=declared)
            _require(_sizes(declared) == columns, "statuses of the declared shape")
            return ".zero"
        if ins.op == "maximum":
            a, b = self._take(v, "maximum", 2, _INT, columns)
            return f"(.join {self._status(a, shape)} {self._status(b, shape)})"
        if ins.op == "max":
            _require(not columns, "independent column statuses")
            (source,) = self._take(v, "max", 1, _INT, ())
            return self._status(source, shape)
        code = dict(ins.static).get("otherwise")
        _require(type(code) is int and 0 <= code < 2**31, "a valid failure code")
        (predicate,) = self._take(v, "check", 1, _INT, columns, otherwise=code)
        ok, condition, skip = self._take(predicate, "where", 3, _BOOL, columns)
        prior = self._success(ok, columns)
        initial, reduced = self._take(condition, "logical_and", 2, _BOOL, columns)
        _require(
            self._literal(initial, _BOOL) is True and self._literal(skip, _BOOL) is True,
            "true initial and skipped checks",
        )
        (all_rows,) = self._take(reduced, "all", 1, _BOOL, columns, axis=(0,))
        (tested,) = self._take(all_rows, "isfinite", 1, _BOOL, shape)
        _require(_shape(tested) == shape, "finite checks on the indicated shape")
        register = self.registers.ref(tested, self.scope)
        return f"(.finite {self._status(prior, shape)} {register} {code})"

    def close(self, program: Program) -> None:
        """Require that the proof read each instruction and that a result needs it."""
        _require(
            self.used == self.defs.keys() and _all_live(program),
            "every instruction to be accounted for",
        )

    def subject(self, record: Output) -> Value:
        """The register that `output` published, below its mask and guard."""
        assert isinstance(record.value, Value)
        return self.defs[self.defs[record.value].inputs[1]].inputs[0]

    def output(self, record: Output) -> str:
        v = record.value
        if not isinstance(v, Value) or record.diagnostics:
            raise Unsupported("Expected a dense action with one array result")
        shape = _shape(v)
        valid, guarded, sentinel = self._take(v, "where", 3, self.dtype, shape)
        failed = self._literal(sentinel, self.dtype)
        _require(type(failed) is float and isnan(failed), "a NaN failure sentinel")
        raw, guard = self._take(guarded, "guard", 2, self.dtype, shape)
        _require(
            v.guards == guarded.guards == (guard,)
            and guarded.source is raw
            and _shape(raw) == shape
            and _shape(record.status) == shape[1:]
            and record.status.per_column == bool(shape[1:]),
            "one preserved value guard and matching status axes",
        )
        mask = self._success(valid, shape[1:])
        edges = [self._status(x, shape) for x in (guard, record.status, mask)]
        return "⟨" + ", ".join([self.registers.ref(raw, self.scope), *edges]) + "⟩"


def _tuple(parts: list[str]) -> str:
    return "".join(f"  .cons {part} (\n" for part in parts) + "  .nil" + ")" * len(parts)


def _queries(layout: InputLayout) -> tuple[tuple[str, str], ...]:
    """The specification of every action, before reading any instruction."""
    roots = layout.tree if isinstance(layout.tree, tuple) else (layout.tree,)
    slots = input_slots(layout)
    _require(layout.backend == "numpy" and roots and slots, "a NumPy query with array inputs")
    dtype = slots[0].dtype
    _require(dtype in _DTYPES, "floating-point or complex inputs")
    return tuple(_query(q, slots, dtype) for q in roots)


def _source(layout: InputLayout, program: Program) -> str:
    specs = _queries(layout)
    slots = input_slots(layout)
    _require(
        len(specs) == len(program.results) and len(slots) == len(program.inputs),
        "a NumPy program with one result per action and one input per slot",
    )
    dtype = slots[0].dtype
    _require(unchanged_inputs(slots, program.inputs, dtype), "unmodified input slots of one dtype")

    lowering = _Lowering(program, dtype)
    outputs = [lowering.output(record) for record in program.results]
    lowering.close(program)
    result = ", ".join(s for s, _ in specs)
    query = _tuple([x for _, x in specs])
    return f"""{ir_header(slots, "IR")}
def result : List Shape := [{result}]
def query : Tuple (Expr inputs) result :=
{query}

{lowering.registers.region("program", "scope")}

def outputs : Tuple (Output scope) result :=
{_tuple(outputs)}

theorem checked {{K : Type}} [RCLike K] (ρ : Env (Val K) inputs) (tests : FiniteTests scope) :
    Agrees program ρ tests query outputs :=
  sound program query outputs (by decide +kernel) ρ tests
"""


_REQUIRED = """
example {K : Type} [RCLike K] (ρ : Env (Val K) inputs) (tests : FiniteTests scope) :
    Structax.IR.Agrees program ρ tests query outputs := checked ρ tests
"""


class CheckedActions(_CheckedExecution):
    """Prove every dense action of a frozen program with `Structax.IR.sound`.

    The source contains the typed query, SSA, output wiring and proof. The
    theorem covers exact-arithmetic agreement and the response to each column's
    finite-result observation.
    """

    __slots__ = ()
    _primitives = _ARITHMETIC | _BOUNDARY
    _subject = "dense actions"

    @classmethod
    def _admits(cls, layout: InputLayout, outputs: tuple[int, ...]) -> None:
        _queries(layout)

    def __init__(
        self,
        layout: InputLayout,
        program: Program,
        outputs: tuple[int, ...],
        *,
        lean_root: str | Path,
        timeout: float,
        evidence: str | Path | None = None,
    ):
        deadline = self._freeze(layout, program, outputs, timeout)
        source = _source(self._layout, self._program)
        self._certify(_ir_contract(source, _REQUIRED), lean_root, deadline, evidence)

    def run(self, query: Apply | tuple[Apply, ...], /) -> VerifiedRun:
        """Run the frozen program once. No output of this checker has a bound."""
        return self._unbounded(run(self._program, self._inputs(query), by_name("numpy")))
