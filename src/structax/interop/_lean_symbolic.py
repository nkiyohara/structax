"""Express open primal equalities only when both sides have a symbolic meaning."""

from functools import cache

from ..errors import Unsupported
from ..ir import Value
from ..ir.layout import separate_storage
from ..operators import Factored, Guarded
from ..planner.goals import make_query
from ..queries import Apply, DenseEntries, DiagonalEntries, LogAbsDet, LogDet, TensorEntries, Trace
from ._lean_matrix import _Matrices, _matrix
from ._lean_ssa import _successful_value
from ._lean_tensor import _is_complex, _number, _shape


def _symbolic_type(value):
    shape = _shape(value)
    scalar = {"b": "Bool", "i": "ℤ", "u": "ℕ", "f": "𝕜", "c": "𝕜"}.get(
        getattr(value.dtype, "kind", None)
    )
    if scalar is None:
        raise Unsupported(f"no symbolic scalar type for {value.dtype}")
    if len(shape) == 2 and scalar == "𝕜":
        return _matrix(shape)
    return " → ".join((*(f"Fin {size}" for size in shape), scalar))


def _function(indices, body):
    return f"(fun {' '.join(indices)} ↦ {body})" if indices else body


def _entry(term, indices):
    return f"({term} {' '.join(indices)})" if indices else term


def _broadcast_entry(term, shape, indices):
    offset = len(indices) - len(shape)
    return _entry(term, ["0" if n == 1 else indices[offset + i] for i, n in enumerate(shape)])


class _SymbolicMatrices(_Matrices):
    """Matrix expressions over the program inputs, retaining storage sharing."""

    def __init__(self):
        super().__init__({})
        self.definitions = []
        self.opaque = {}
        self.slots = {}
        self.complex = False

    def variable(self, value, type_):
        if getattr(value.dtype, "kind", None) != "f" or not type_.endswith("𝕜"):
            return super().variable(value, type_)
        # A real input remains real when another operand promotes the calculation.
        name = super().variable(value, type_.replace("𝕜", "ℝ"))
        indices = [f"i{i}" for i in range(len(value.shape))]
        return _function(indices, f"({_entry(name, indices)} : 𝕜)")

    def raw(self, value):
        return self.variable(value, _symbolic_type(value))

    def read(self, operator):
        if isinstance(operator, (Guarded, Factored)):
            return self.read(operator.operator)
        try:
            return super().read(operator)
        except Unsupported as exc:
            layout, storage = separate_storage(operator, backend="symbolic")
            slots = tuple(self.slots.setdefault(v, len(self.slots)) for v in storage)
            # An independently rebuilt operator over the same inputs has the same key.
            key = (layout, slots)
            if key not in self.opaque:
                self.opaque[key] = (f"entries{len(self.opaque)}", str(exc))
            return self.opaque[key][0]

    def query(self, query, value):
        shape = None if isinstance(value, tuple) else _shape(value)
        self.complex |= _is_complex(query.operator.dtype)
        a = self.read(query.operator)
        if isinstance(query, Apply) and isinstance(query.vector, Value):
            vector = self.raw(query.vector)
            if len(query.vector.shape) == len(shape or ()) in (1, 2):
                op = "*ᵥ" if len(query.vector.shape) == 1 else "*"
                if (int(query.operator.shape[0]), *_shape(query.vector)[1:]) == shape:
                    return f"({a} {op} {vector})"
        if isinstance(query, (TensorEntries, DenseEntries)) and shape == _shape(query.operator):
            return a
        if isinstance(query, Trace):
            return f"(Matrix.trace {a})"
        if (
            isinstance(query, DiagonalEntries)
            and query.offset == 0
            and query.operator.shape[0] == query.operator.shape[1]
        ):
            return f"(Matrix.diag {a})"
        if isinstance(query, LogDet):
            return f"((Real.log (RCLike.re (Matrix.det {a}))) : 𝕜)"
        if isinstance(query, LogAbsDet):
            return f"((Real.log ‖Matrix.det {a}‖) : 𝕜)"
        raise Unsupported(f"no symbolic query semantics for {type(query).__name__}")

    def program(self, program, record):
        instructions = {v: ins for ins in program.body for v in ins.outputs}

        @cache
        def read(value):
            kind = getattr(value.dtype, "kind", None)
            if kind is None:
                raise Unsupported(f"no symbolic scalar type for {value.dtype}")
            self.complex |= kind == "c"
            ins = instructions.get(value)
            if ins is None:
                if value not in program.inputs:
                    raise Unsupported("unbound symbolic SSA value")
                return self.raw(value)
            op, static = ins.op, dict(ins.static)
            if op == "guard":
                return read(ins.inputs[0])
            shape = _shape(value)
            indices = [f"i{i}" for i in range(len(shape))]

            def define(expression):
                name = f"v{len(self.definitions)}"
                self.definitions.append(
                    f"    let {name} : {_symbolic_type(value)} := {expression}\n"
                )
                return name

            # A 'like' operand determines dtype and device, never the entries.
            if op == "constant" and not shape:
                literal = static["value"]
                if value.dtype.kind == "b":
                    return define("true" if literal else "false")
                if value.dtype.kind in "iu":
                    return define(str(int(literal)))
                return define(_number(literal).text)
            if value.dtype.kind not in "fc" or len(ins.outputs) != 1:
                raise Unsupported(f"no symbolic specification for SSA kernel {op}")
            if op in ("eye", "zeros", "ones"):
                body = "if i0 = i1 then 1 else 0" if op == "eye" else str(int(op == "ones"))
                return define(_function(indices, body))
            if any(not isinstance(v, Value) for v in ins.inputs):
                raise Unsupported(f"no symbolic specification for SSA kernel {op}")
            inputs = ins.inputs
            terms = tuple(map(read, inputs))
            if op == "astype" and inputs[0].dtype.kind in "iufc":
                if inputs[0].dtype.kind == "c" and value.dtype.kind == "f":
                    raise Unsupported("no symbolic complex-to-real cast")
                return define(_function(indices, f"({_entry(terms[0], indices)} : 𝕜)"))
            if any(v.dtype.kind not in "fc" for v in inputs):
                raise Unsupported(f"no symbolic mixed-type specification for SSA kernel {op}")
            if op == "matmul" and len(inputs) == 2:
                a, b = inputs
                if len(a.shape) == 2 and len(b.shape) in (1, 2):
                    mul = "*ᵥ" if len(b.shape) == 1 else "*"
                    return define(f"{terms[0]} {mul} {terms[1]}")
            if op == "transpose" and len(shape) == 2:
                return define(f"Matrix.transpose {terms[0]}")
            if op == "reshape" and _shape(inputs[0]) == shape:
                return terms[0]
            if op in ("add", "sub", "mul", "div"):
                symbol = {"add": "+", "sub": "-", "mul": "*", "div": "/"}[op]
                a, b = (
                    _broadcast_entry(t, _shape(v), indices)
                    for t, v in zip(terms, inputs, strict=True)
                )
                return define(_function(indices, f"{a} {symbol} {b}"))
            if op in ("conj", "neg", "real"):
                entry = _entry(terms[0], indices)
                body = {
                    "conj": f"star {entry}",
                    "neg": f"-{entry}",
                    "real": f"(RCLike.re {entry} : 𝕜)",
                }
                return define(_function(indices, body[op]))
            if op == "diagonal":
                rows, cols = _shape(inputs[0])
                offset = static.get("offset", 0)
                if rows == cols and not offset:
                    return define(f"Matrix.diag {terms[0]}")
                i, j = max(-offset, 0), max(offset, 0)
                return define(f"fun i ↦ {terms[0]} ⟨i.val + {i}, by omega⟩ ⟨i.val + {j}, by omega⟩")
            if op == "sum":
                dims = _shape(inputs[0])
                axes = static.get("axis")
                axes = (
                    range(len(dims)) if axes is None else (axes,) if isinstance(axes, int) else axes
                )
                reduced = {axis % len(dims) for axis in axes}
                remaining = iter(indices)
                source = [f"j{i}" if i in reduced else next(remaining) for i in range(len(dims))]
                body = "".join(f"∑ j{i} : Fin {dims[i]}, " for i in sorted(reduced))
                return define(_function(indices, body + _entry(terms[0], source)))
            raise Unsupported(f"no symbolic specification for SSA kernel {op}")

        value = _successful_value(record, instructions)
        if isinstance(value, tuple):
            return f"({', '.join(map(read, value))})"
        return read(value)

    def equation(self, declaration, lhs, rhs, reason):
        if self.opaque:
            raise Unsupported(next(iter(self.opaque.values()))[1])
        if len({value for value, _ in self.variables}) < len(self.variables):
            raise Unsupported("one input has incompatible symbolic interpretations")
        binders = "".join(f" ({name} : {type_})" for (_, type_), name in self.variables.items())
        source = (
            f"def {declaration}{binders} : Prop :=\n"
            + "".join(self.definitions)
            + f"    {lhs} = {rhs}\n"
        )
        field = "ℂ" if self.complex else "ℝ"
        return f"\n-- Open equality obligation. {' '.join(reason.splitlines())}\n" + source.replace(
            "𝕜", field
        )


def _symbolic_obligation(plan, index, goal, arguments, reason):
    matrices = _SymbolicMatrices()
    query = make_query(goal, arguments)
    declaration = f"plan_equality_obligation_{index}"
    record = plan._program.results[index]
    lhs = matrices.query(query, record.value)
    rhs = matrices.program(plan._program, record)
    return declaration, matrices.equation(declaration, lhs, rhs, reason)
