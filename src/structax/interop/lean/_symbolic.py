"""Express open primal equalities only when both sides have a symbolic meaning."""

from functools import partial

from ...errors import Unsupported
from ...ir import Value
from ...ir.layout import separate_storage
from ...operators import Factored, Guarded
from ...planner.goals import make_query
from ...queries import Apply, DenseEntries, DiagonalEntries, LogAbsDet, LogDet, TensorEntries, Trace
from ._matrix import _Matrices, _matrix
from ._ssa import _successful_value, _term_reader
from ._tensor import _binary, _broadcast, _is_complex, _Scalar, _shape, _unary


def _symbolic_type(value):
    shape = _shape(value)
    scalar = {"b": "Bool", "i": "ℤ", "u": "ℕ", "f": "𝕜", "c": "𝕜"}.get(
        getattr(value.dtype, "kind", "")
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
    return _entry(term, tuple(map(str, _broadcast(indices, shape))))


def _varying_axes(shape, rank):
    """A broadcast input ignores leading axes and reads singleton axes at zero."""
    return {i for i, n in enumerate(shape, rank - len(shape)) if n != 1}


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
        self.complex |= getattr(value.dtype, "kind", None) == "c"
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
        bindings = {v: partial(self.raw, v) for v in program.inputs}
        read, instructions = _term_reader(_Expressions(self), program.body, bindings)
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


class _Expressions:
    """Share let-bound matrix terms without enumerating their coordinates."""

    def __init__(self, matrices):
        self.matrices = matrices

    def _define(self, out, expression):
        self.matrices.complex |= out.dtype.kind == "c"
        name = f"v{len(self.matrices.definitions)}"
        self.matrices.definitions.append(
            f"    let {name} : {_symbolic_type(out)} := {expression}\n"
        )
        return name

    def _entries(self, out, entry, *, axes=None):
        indices = [f"i{i}" for i in range(len(out.shape))]
        binders = [name if axes is None or i in axes else "_" for i, name in enumerate(indices)]
        return self._define(out, _function(binders, entry(indices)))

    def literal(self, out, scalar):
        text = scalar.text if isinstance(scalar, _Scalar) else str(scalar).lower()
        return self._entries(out, lambda _: text, axes=())

    def identity(self, out):
        return self._entries(out, lambda i: f"if {i[0]} = {i[1]} then 1 else 0")

    def binary(self, out, op, x, y, left, right):
        def entry(indices):
            a = _Scalar(_broadcast_entry(x, left, indices))
            b = _Scalar(_broadcast_entry(y, right, indices))
            return _binary(op, a, b).text

        rank = len(out.shape)
        return self._entries(
            out, entry, axes=_varying_axes(left, rank) | _varying_axes(right, rank)
        )

    def unary(self, out, op, x):
        def entry(indices):
            value = _entry(x, indices)
            return _unary(op, _Scalar(value)).text

        return self._entries(out, entry)

    def cast(self, out, x):
        return self._entries(out, lambda indices: f"({_entry(x, indices)} : 𝕜)")

    def product(self, out, x, y, left, right):
        mul = "⬝ᵥ" if len(left) == 1 else "*ᵥ" if len(right) == 1 else "*"
        return self._define(out, f"{x} {mul} {y}")

    def diagonal(self, out, x, dimensions, offset):
        if dimensions[0] == dimensions[1] and not offset:
            return self._define(out, f"Matrix.diag {x}")
        i, j = max(-offset, 0), max(offset, 0)
        return self._define(out, f"fun i ↦ {x} ⟨i.val + {i}, by omega⟩ ⟨i.val + {j}, by omega⟩")

    def permute(self, out, x, order):
        inverse = tuple(order.index(i) for i in range(len(order)))
        return self._entries(out, lambda indices: _entry(x, [indices[i] for i in inverse]))

    def expand(self, out, x, dimensions):
        axes = _varying_axes(dimensions, len(out.shape))
        return self._entries(
            out, lambda indices: _broadcast_entry(x, dimensions, indices), axes=axes
        )

    def reshape(self, out, x, dimensions):
        shape = _shape(out)
        if [n for n in dimensions if n != 1] != [n for n in shape if n != 1]:
            raise Unsupported("reshaping needs an explicit symbolic index equivalence")

        def entry(indices):
            live = iter(i for i, n in zip(indices, shape, strict=True) if n != 1)
            return _entry(x, ["0" if n == 1 else next(live) for n in dimensions])

        return self._entries(out, entry, axes=_varying_axes(shape, len(shape)))

    def reduce(self, out, x, dimensions, axes, positions):
        def entry(indices):
            source = [
                f"j{i}" if i in axes else indices[positions[i]] for i in range(len(dimensions))
            ]
            sums = "".join(f"∑ j{i} : Fin {dimensions[i]}, " for i in axes)
            return sums + _entry(x, source)

        return self._entries(out, entry, axes=positions.values())

    def extension(self, ins, out, read, definitions):
        # Report the first unsupported producer in the live expression.
        for operand in ins.inputs:
            if isinstance(operand, Value):
                read(operand)
        raise Unsupported(f"no symbolic specification for SSA kernel {ins.op}")


def _symbolic_obligation(plan, index, goal, arguments, reason):
    matrices = _SymbolicMatrices()
    query = make_query(goal, arguments)
    declaration = f"plan_equality_obligation_{index}"
    record = plan._program.results[index]
    lhs = matrices.query(query, record.value)
    rhs = matrices.program(plan._program, record)
    return declaration, matrices.equation(declaration, lhs, rhs, reason)
