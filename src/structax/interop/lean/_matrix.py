"""Render matrix expressions and equality declarations in Lean."""

from functools import reduce

from ...errors import Unsupported
from ...ir import Value
from ...operators import (
    Block,
    BlockDiagonal,
    Dense,
    Diagonal,
    Identity,
    Inverse,
    Kronecker,
    Product,
    Selection,
    Sum,
    Zero,
)


def _matrix(shape):
    rows, columns = map(int, shape)
    return f"Matrix (Fin {rows}) (Fin {columns}) 𝕜"


def _identity(n):
    return f"(1 : {_matrix((n, n))})"


def _zero(rows, columns):
    return f"(0 : {_matrix((rows, columns))})"


def _product(factors):
    factors = tuple(factors)
    return factors[0] if len(factors) == 1 else f"({' * '.join(factors)})"


def _reindex(equiv, matrix):
    return f"(Matrix.reindexLinearEquiv 𝕜 𝕜 {equiv} {equiv} {matrix})"


def _kronecker(left, right):
    return _reindex("finProdFinEquiv", f"(Matrix.kronecker {left} {right})")


def _from_blocks(entries):
    return _reindex("finSumFinEquiv", f"(Matrix.fromBlocks {' '.join(entries)})")


def _rational(number):
    numerator, denominator = number.as_integer_ratio()
    value = f"({numerator} : 𝕜)"
    return value if denominator == 1 else f"({value} / {denominator})"


class _Matrices:
    """Interpret both operator trees in one context over an `RCLike` scalar field."""

    def __init__(self, names):
        self.names = names
        self.variables = {}

    def variable(self, value, type_):
        if not isinstance(value, Value):
            raise Unsupported("Lean matrix expressions need symbolic array references")
        key = (value, type_)
        name = self.names.setdefault(key, f"x{len(self.names)}")
        self.variables[key] = name
        return name

    def scale(self, weight, matrix):
        if isinstance(weight, Value):
            scalar = self.variable(weight, "𝕜")
        elif type(weight) in (int, float, complex):
            if weight == 1:
                return matrix
            try:
                scalar = _rational(weight.real)
                if weight.imag:
                    scalar = f"({scalar} + {_rational(weight.imag)} * (RCLike.I : 𝕜))"
            except (ValueError, OverflowError) as exc:
                raise Unsupported("Lean matrix expressions need finite scalar literals") from exc
        else:
            raise Unsupported(f"no Lean interpretation for weight {type(weight).__name__}")
        return f"({scalar} • {matrix})"

    def sum(self, weights, terms):
        parts = tuple(
            self.scale(weight, self.read(term)) for weight, term in zip(weights, terms, strict=True)
        )
        return parts[0] if len(parts) == 1 else f"({' + '.join(parts)})"

    def block(self, rows):
        if len(rows) != 2 or len(rows[0]) != 2:
            raise Unsupported("Lean block expressions need a two-by-two grid")
        return _from_blocks(self.read(part) for row in rows for part in row)

    def read(self, operator):
        kind = type(operator)
        if kind is Dense:
            matrix = self.variable(operator.matrix, _matrix(operator.matrix.shape))
        elif kind is Diagonal:
            values = operator.values
            entries = self.variable(values, f"Fin {int(values.shape[0])} → 𝕜")
            matrix = f"(Matrix.diagonal {entries})"
        elif kind is Selection:
            count = int(operator.indices.shape[0])
            indices = self.variable(operator.indices, f"Fin {count} → Fin {operator.n}")
            matrix = f"(Structax.selectionMatrix (R := 𝕜) {indices})"
        elif kind is Identity:
            return _identity(operator.n)
        elif kind is Zero:
            return _zero(*operator.shape)
        elif kind is Sum:
            return self.sum(operator.weights, operator.terms)
        elif kind is Product:
            return _product(map(self.read, operator.factors))
        elif kind is Kronecker:
            return reduce(_kronecker, map(self.read, operator.factors))
        elif kind is Block:
            return self.block(operator.rows)
        elif kind is BlockDiagonal:
            if len(operator.blocks) != 2:
                raise Unsupported("Lean direct sums need two blocks")
            left, right = operator.blocks
            upper = _zero(left.shape[0], right.shape[1])
            lower = _zero(right.shape[0], left.shape[1])
            return _from_blocks((self.read(left), upper, lower, self.read(right)))
        elif kind is Inverse:
            return f"({self.read(operator.operand)}⁻¹)"
        else:
            raise Unsupported(f"no Lean interpretation for {kind.__name__}")
        match operator.orientation:
            case "transpose":
                return f"(Matrix.transpose {matrix})"
            case "adjoint":
                return f"(Matrix.conjTranspose {matrix})"
            case "conjugate":
                return f"(Matrix.map {matrix} star)"
            case "plain":
                return matrix

    def result(self, step):
        inputs = len(self.variables)
        rhs = self.read(step.result)
        if len(self.variables) != inputs:
            raise Unsupported("rewrite result uses arrays outside the source matrix interpretation")
        return rhs


def _theorem(name, variables, lhs, rhs, tactic, premises):
    binders = "".join(f" ({name} : {type_})" for (_, type_), name in variables.items())
    assumptions = "".join(f"\n    ({p.name} : {p.statement})" for p in premises)
    return (
        f"\ntheorem {name} {{𝕜 : Type}} [RCLike 𝕜]{binders}{assumptions} :\n"
        f"    {lhs} =\n"
        f"      {rhs} := by\n"
        f"{tactic}"
    )
