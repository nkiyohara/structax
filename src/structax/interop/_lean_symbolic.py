"""Express open query and differential equalities as typed Lean propositions."""

from functools import cache

from ..errors import Unsupported
from ..ir import Value
from ..operators import Factored, Guarded
from ..planner.differential import differentiable
from ..planner.goals import make_query
from ..queries import Apply, Contract, DenseEntries, DiagonalEntries, LogAbsDet, LogDet, Trace
from ._lean_matrix import _Matrices, _matrix
from ._lean_ssa import _successful_value
from ._lean_tensor import _shape


def _symbolic_type(value):
    shape = _shape(value)
    scalar = {"b": "Bool", "i": "ℤ", "u": "ℕ"}.get(getattr(value.dtype, "kind", None), "𝕜")
    if len(shape) == 2 and scalar == "𝕜":
        return _matrix(shape)
    return " → ".join((*(f"Fin {size}" for size in shape), scalar))


class _SymbolicMatrices(_Matrices):
    """Compact query and SSA terms, with typed parameters for missing semantics."""

    def __init__(self):
        super().__init__({})
        self.notes = []
        self.definitions = []

    def parameter(self, key, type_, prefix, description):
        key = (key, type_)
        if key not in self.variables:
            name = f"{prefix}{len(self.variables)}"
            self.variables[key] = name
            self.notes.append(f"-- {name} supplies {description}\n")
        return self.variables[key]

    def raw(self, value):
        return self.variable(value, _symbolic_type(value))

    def read(self, operator):
        if isinstance(operator, (Guarded, Factored)):
            return self.read(operator.operator)
        try:
            return super().read(operator)
        except Unsupported:
            return self.parameter(
                id(operator),
                _matrix(_shape(operator)),
                "entries",
                f"the entries of {type(operator).__name__} in its matrix cut",
            )

    def query(self, query, value):
        if isinstance(value, tuple):
            result_type = " × ".join(f"({_symbolic_type(v)})" for v in value)
            shape = None
        else:
            result_type, shape = _symbolic_type(value), _shape(value)
        a = self.read(query.operator)
        if isinstance(query, Apply) and isinstance(query.vector, Value):
            vector = self.raw(query.vector)
            if len(query.vector.shape) == len(shape or ()) in (1, 2):
                op = "*ᵥ" if len(query.vector.shape) == 1 else "*"
                if (int(query.operator.shape[0]), *_shape(query.vector)[1:]) == shape:
                    return f"({a} {op} {vector})"
        if isinstance(query, (Contract, DenseEntries)) and shape == _shape(query.operator):
            return a
        if isinstance(query, Trace):
            return f"(Matrix.trace {a})"
        if (
            isinstance(query, DiagonalEntries)
            and query.offset == 0
            and (query.operator.shape[0] == query.operator.shape[1])
        ):
            return f"(Matrix.diag {a})"
        if isinstance(query, LogDet):
            return f"((Real.log (RCLike.re (Matrix.det {a}))) : 𝕜)"
        if isinstance(query, LogAbsDet):
            return f"((Real.log ‖Matrix.det {a}‖) : 𝕜)"
        kind = type(query).__name__
        query_map = self.parameter(
            ("query", kind),
            f"{_matrix(_shape(query.operator))} → ({result_type})",
            "query",
            f"the exact {kind} operation with the query's fixed arguments",
        )
        return f"({query_map} {a})"

    def program(self, program, record):
        instructions = {v: ins for ins in program.body for v in ins.outputs}

        @cache
        def read(value):
            ins = instructions.get(value)
            if ins is None:
                return self.raw(value)
            op = ins.op
            if op == "guard":
                return read(ins.inputs[0])
            inputs = tuple(v for v in ins.inputs if isinstance(v, Value))
            terms = tuple(map(read, inputs))
            value_type = _symbolic_type(value)

            def define(expression):
                name = f"v{len(self.definitions)}"
                self.definitions.append(f"    let {name} : {value_type} := {expression}\n")
                return name

            if op == "matmul" and len(inputs) == 2:
                a, b = inputs
                if len(a.shape) == 2 and len(b.shape) in (1, 2):
                    mul = "*ᵥ" if len(b.shape) == 1 else "*"
                    return define(f"{terms[0]} {mul} {terms[1]}")
            if op == "transpose" and len(value.shape) == 2:
                return define(f"Matrix.transpose {terms[0]}")
            if op == "reshape" and _shape(inputs[0]) == _shape(value):
                return terms[0]
            if op in ("add", "sub") and all(_shape(v) == _shape(value) for v in inputs):
                symbol = "+" if op == "add" else "-"
                return define(f"{terms[0]} {symbol} {terms[1]}")
            function_type = " → ".join((*(f"({_symbolic_type(v)})" for v in inputs), value_type))
            function = self.parameter(value, function_type, "ssa", f"SSA kernel {op}")
            return define(f"{function} {' '.join(terms)}") if terms else function

        value = _successful_value(record, instructions)
        if isinstance(value, tuple):
            return f"({', '.join(map(read, value))})"
        return read(value)

    def equation(self, declaration, lhs, rhs, reason):
        binders = "".join(f" ({name} : {type_})" for (_, type_), name in self.variables.items())
        description = " ".join(reason.splitlines())
        return (
            f"\n-- Open equality obligation. {description}\n"
            + "".join(self.notes)
            + f"def {declaration} {{𝕜 : Type}} [RCLike 𝕜]{binders} : Prop :=\n"
            + "".join(self.definitions)
            + f"    {lhs} = {rhs}\n"
        )


def _symbolic_obligation(plan, index, goal, arguments, reason, *, mode=None, program=None):
    matrices = _SymbolicMatrices()
    query = make_query(goal, arguments)
    declaration = f"plan_equality_obligation_{index}"
    if mode is None:
        program = plan._program
        value = program.results[index].value
        lhs = matrices.query(query, value)
    else:
        declaration += f"_{mode}"
        value = program.results[index].value
        if isinstance(value, tuple):
            result_type = " × ".join(f"({_symbolic_type(v)})" for v in value)
        else:
            result_type = _symbolic_type(value)
        a = matrices.read(query.operator)
        working = plan.forward.assembled.program
        floating = sum(differentiable(v) for v in working.inputs)
        seeds = program.inputs[len(program.inputs) - floating :]
        if mode == "reverse":
            masks = len(plan.forward.assembled.graph.roots)
            bar_count = sum(
                len(r.value) if isinstance(r.value, tuple) else 1 for r in working.results[:masks]
            )
            end = len(program.inputs) - floating - masks
            seeds = (*program.inputs[end - bar_count : end], *seeds)
        inputs = tuple(dict.fromkeys((*arguments, *seeds)))
        input_types = "".join(f"({_symbolic_type(v)}) → " for v in inputs)
        operation = matrices.parameter(
            ("differential", mode),
            f"{_matrix(_shape(query.operator))} → {input_types}({result_type})",
            "differential",
            f"the exact {mode} map evaluated on the saved primal and seed arguments",
        )
        lhs = f"({operation} {a} {' '.join(map(matrices.raw, inputs))})"
    rhs = matrices.program(program, program.results[index])
    return declaration, matrices.equation(declaration, lhs, rhs, reason)
