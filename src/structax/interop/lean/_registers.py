"""Share the scoped matrix instruction encoding across checked SSA regions."""

from collections.abc import Callable, Sequence
from math import isfinite

import numpy as np

from ...errors import Unsupported
from ...ir import Instruction, Value
from ...operators import Dense
from ._tensor import _shape


def shape_type(shape: tuple[int, ...]) -> str:
    if len(shape) not in (1, 2) or min(shape) <= 0:
        raise Unsupported("Expected a nonempty vector or matrix")
    columns = f"some {shape[1]}" if len(shape) == 2 else "none"
    return f"⟨{shape[0]}, {columns}⟩"


def dense_expression(a: Dense, x: str, *, real: bool = False) -> str:
    if a.orientation not in ("plain", "conjugate", "transpose", "adjoint"):
        raise Unsupported("Expected a known matrix orientation")
    if a.orientation in ("transpose", "adjoint"):
        x = f"(.trans {x})"
    if not real and a.orientation in ("conjugate", "adjoint"):
        x = f"(.conj {x})"
    return x


def real_ratio(weight, dtype: np.dtype) -> tuple[int, int]:
    """Embed a real literal after storage rounding, never its decimal spelling."""
    if type(weight) not in (int, float, complex) or weight.imag:
        raise Unsupported("Expected a real static scalar weight")
    try:
        with np.errstate(over="ignore"):
            scalar = dtype.type(weight.real).real
    except OverflowError as error:
        raise Unsupported("Expected a finite coefficient") from error
    if not isfinite(scalar):
        raise Unsupported("Expected a finite coefficient")
    return scalar.as_integer_ratio()


def real_weight(weight, dtype: np.dtype) -> str:
    num, den = real_ratio(weight, dtype)
    return f"({num} / {den})" if den != 1 else f"({num})"


class Registers:
    """The distance from the latest binding gives a scoped reference."""

    def __init__(self, inputs: Sequence[Value], scope: str):
        self.positions = {v: -i for i, v in enumerate(inputs)}
        self.scope = scope
        self.types: list[str] = []
        self.lines = [f"  let p0 : Program {scope} {scope} := .inputs"]

    def ref(self, v: Value, scope: str = "_") -> str:
        if v not in self.positions:
            raise Unsupported("Expected an arithmetic register in scope")
        return f"(reg {scope} {len(self.types) - self.positions[v]})"

    def alias(self, v: Value, source: Value) -> None:
        if source not in self.positions:
            raise Unsupported("An alias requires a register in scope")
        self.positions[v] = self.positions[source]

    def resume(self, result: Value, scope: str) -> "Registers":
        """Bind a single kernel result above all previous registers."""
        after = Registers((result,), scope)
        after.positions.update({v: pos - len(self.types) - 1 for v, pos in self.positions.items()})
        return after

    def bind(self, v: Value, term: str) -> None:
        n = len(self.types)
        self.types.append(shape_type(_shape(v)))
        self.positions[v] = n + 1
        self.lines.append(f"  let p{n + 1} := p{n}.bind ({term})")

    def arithmetic(self, ins: Instruction, literal: Callable[[Value], str]) -> None:
        (v,) = ins.outputs
        op = ins.op
        arity = 2 if op in ("matmul", "add", "mul") else 1
        if ins.static or len(ins.inputs) != arity:
            raise Unsupported(f"Expected {arity} operands and no attributes on {op}")
        if op == "mul":
            scalar, x = ins.inputs
            term = f".scale {literal(scalar)} {self.ref(x)}"
        elif op == "neg":
            term = f".scale (-1) {self.ref(ins.inputs[0])}"
        else:
            name = {"matmul": "mul", "transpose": "trans", "conj": "conj", "add": "add"}.get(op)
            if name is None:
                raise Unsupported(f"No checked matrix operation for {op}")
            term = f".{name} " + " ".join(map(self.ref, ins.inputs))
        self.bind(v, term)

    def shapes(self) -> str:
        return "[" + ", ".join(reversed(self.types)) + "] ++ " + self.scope

    def body(self) -> str:
        return "\n".join([*self.lines, f"  p{len(self.types)}"])
