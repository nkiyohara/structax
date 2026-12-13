"""Bind a dense action query and its whole final SSA to Structax.IR.sound."""

from math import isfinite, isnan
from pathlib import Path

import numpy as np

from ...api import Plan
from ...backends import by_name
from ...errors import Unsupported
from ...ir import Instruction, Program, Value, run
from ...ir.layout import InputLayout, InputSlot, input_slots
from ...ir.program import Output
from ...operators import Dense, Product, Sum
from ...queries import Apply
from ...result import Diagnostics, Result
from ._checked import _CONFIRM, _audit, _CheckedExecution, _result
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


def _type(shape: tuple[int, ...]) -> str:
    _require(len(shape) in (1, 2) and min(shape) > 0, "nonempty vectors or matrices")
    columns = f"some {shape[1]}" if len(shape) == 2 else "none"
    return f"⟨{shape[0]}, {columns}⟩"


def _weight(weight, dtype: np.dtype) -> str:
    """Embed a real literal after storage rounding, never its decimal spelling."""
    _require(type(weight) in (int, float, complex), "static scalar weights")
    _require(not weight.imag, "real coefficients")
    try:
        with np.errstate(over="ignore"):
            scalar = dtype.type(weight.real).real
    except OverflowError as error:
        raise Unsupported("Checked actions require finite coefficients") from error
    _require(isfinite(scalar), "finite coefficients")
    num, den = scalar.as_integer_ratio()
    return f"({num} / {den})" if den != 1 else f"({num})"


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
                c = _weight(weight, dtype)
                parts.append(x if weight == 1 else f"(.scale {c} {x})")
            return _combine("add", parts)
        if type(a) is not Dense:
            raise Unsupported(f"No checked dense action for {type(a).__name__}")
        _require(
            a.orientation in ("plain", "conjugate", "transpose", "adjoint"),
            "a known matrix orientation",
        )
        x = read(a.matrix)
        if a.orientation in ("transpose", "adjoint"):
            x = f"(.trans {x})"
        if a.orientation in ("conjugate", "adjoint"):
            x = f"(.conj {x})"
        return x

    _require(
        type(query) is Apply and query.method is None and query.key is None,
        "a plain action or flat tuple of actions",
    )
    op, rhs = operator(query.operator), read(query.vector)
    shape = (int(query.operator.shape[0]), *query.vector.shape[1:])
    return _type(shape), f"(.mul {op} {rhs})"


class _Lowering:
    """Encode arithmetic once in execution order and retain all three status edges."""

    def __init__(self, program: Program, dtype: np.dtype):
        self.dtype = dtype
        self.defs: dict[Value, Instruction] = {}
        self.used: set[Value] = set()
        # The distance from the latest SSA binding gives a scoped register.
        self.positions = {v: -i for i, v in enumerate(program.inputs)}
        self.types: list[str] = []
        self.body = ["  let p0 : Program inputs inputs := .inputs"]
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
                self._bind(ins, v)

    def _ref(self, v: Value, scope="_") -> str:
        _require(v in self.positions, "an arithmetic register in scope")
        return f"(reg {scope} {len(self.types) - self.positions[v]})"

    def _take(self, v: Value, name: str, arity: int, dtype, shape, /, **attributes):
        ins = self.defs.get(v)
        if (
            ins is None
            or ins.op != name
            or len(ins.inputs) != arity
            or v.dtype != dtype
            or _shape(v) != shape
            or len(ins.static) != len(attributes)
            or dict(ins.static) != attributes
        ):
            raise Unsupported(f"Expected a typed {name} with {arity} operands and shape {shape}")
        self.used.add(v)
        return ins.inputs

    def _literal(self, v: Value, dtype):
        ins = self.defs.get(v)
        _require(ins is not None and ins.op == "constant", "a literal")
        value = dict(self.defs[v].static).get("value")
        self._take(v, "constant", 0, dtype, (), value=value, dtype=dtype)
        return value

    def _bind(self, ins: Instruction, v: Value) -> None:
        op = ins.op
        arity = 2 if op in ("matmul", "add", "mul") else 1
        args = self._take(v, op, arity, self.dtype, _shape(v))
        if op == "mul":
            scalar, x = args
            c = _weight(self._literal(scalar, self.dtype), self.dtype)
            term = f".scale {c} {self._ref(x)}"
        elif op == "neg":
            term = f".scale (-1) {self._ref(args[0])}"
        else:
            name = {"matmul": "mul", "transpose": "trans", "conj": "conj", "add": "add"}[op]
            term = f".{name} " + " ".join(map(self._ref, args))
        n = len(self.types)
        self.types.append(_type(_shape(v)))
        self.positions[v] = n + 1
        self.body.append(f"  let p{n + 1} := p{n}.bind ({term})")

    def _success(self, condition: Value, columns: tuple[int, ...]) -> Value:
        status, zero = self._take(condition, "eq", 2, _BOOL, columns)
        _require(self._literal(zero, _INT) == 0, "status equality to OK")
        return status

    def _status(self, v: Value, shape: tuple[int, ...]) -> str:
        """A scalar zero can seed a join. Finite observations retain the tested register."""
        ins = self.defs.get(v)
        if ins is None:
            raise Unsupported("Missing status producer")
        columns = shape[1:]
        if ins.op == "constant":
            _require(self._literal(v, _INT) == 0, "an initial OK status")
            return ".zero"
        if ins.op == "zeros":
            self._take(v, "zeros", 0, _INT, columns, dtype=_INT, shape=v.shape)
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
        return f"(.finite {self._status(prior, shape)} {self._ref(tested, 'scope')} {code})"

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
        return "⟨" + ", ".join([self._ref(raw, "scope"), *edges]) + "⟩"


def _tuple(parts: list[str]) -> str:
    return "".join(f"  .cons {part} (\n" for part in parts) + "  .nil" + ")" * len(parts)


def _source(layout: InputLayout, program: Program) -> str:
    roots = layout.tree if isinstance(layout.tree, tuple) else (layout.tree,)
    slots = input_slots(layout)
    _require(
        layout.backend == "numpy"
        and roots
        and len(roots) == len(program.results)
        and slots
        and len(slots) == len(program.inputs),
        "a NumPy program with one result per action and one input per slot",
    )
    dtype = slots[0].dtype
    _require(dtype in _DTYPES, "floating-point or complex inputs")
    for i, (slot, v) in enumerate(zip(slots, program.inputs, strict=True)):
        _require(
            slot.index == i
            and slot.shape == _shape(v)
            and slot.dtype == v.dtype == dtype
            and not (slot.repeats or v.repeats or v.guards or v.per_column or v.source is not None),
            "unmodified input slots of one dtype",
        )

    specs = [_query(q, slots, dtype) for q in roots]
    lowering = _Lowering(program, dtype)
    outputs = [lowering.output(record) for record in program.results]
    _require(lowering.used == lowering.defs.keys(), "every instruction to be accounted for")
    inputs = ", ".join(_type(slot.shape) for slot in slots)
    scope = ", ".join(reversed(lowering.types))
    result = ", ".join(s for s, _ in specs)
    query = _tuple([x for _, x in specs])
    body = "\n".join([*lowering.body, f"  p{len(lowering.types)}"])
    return f"""import Structax.IR
import Lean

run_cmd IO.println s!"ready with Lean {{Lean.versionString}}"

open Structax.IR

def inputs : List Shape := [{inputs}]
def result : List Shape := [{result}]
def query : Tuple (Expr inputs) result :=
{query}

def scope : List Shape := [{scope}] ++ inputs
def program : Program inputs scope :=
{body}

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
    """Check and bind a NumPy plan for one dense action or a flat tuple of actions.

    Construct with a trusted built Lean project at `lean_root`. The deadline
    `timeout` is in seconds. The verifier checks all outputs at once. It
    supports products, weighted sums, transposes and conjugates of dense
    matrices with vector or matrix right-hand sides of one common dtype.

    `source` contains the typed query, SSA, output wiring and proof.
    `Structax.IR.sound` proves exact-arithmetic agreement and the response
    to each column's finite-result observation. The translation, observation
    and numerical kernels are trusted. No rounding bound is computed.
    """

    __slots__ = ()
    _primitives = _ARITHMETIC | _BOUNDARY

    def __init__(self, plan: Plan, *, lean_root: str | Path, timeout: float = 120):
        deadline = self._freeze(plan._layout, plan._program, timeout)
        source = _source(self._layout, self._program)
        self._certify(source + _REQUIRED + _audit("checked") + _CONFIRM, lean_root, deadline)

    def results(self, query: Apply | tuple[Apply, ...], /) -> tuple[Result, ...]:
        """Run the frozen program once. Always return a tuple in query order."""
        records = run(self._program, self._inputs(query), by_name("numpy"))
        if len(records) != len(self._program.results):
            raise ValueError("The checked program did not return every output")
        return tuple(_result(record.value, record.status, Diagnostics()) for record in records)
