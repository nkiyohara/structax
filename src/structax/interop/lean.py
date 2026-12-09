"""Export algebraic proof obligations and numerical specifications for a plan."""

import re
from dataclasses import dataclass, replace
from functools import reduce
from pathlib import Path

from ..api import Plan
from ..errors import Unsupported
from ..fields import literal_one
from ..functions import probing
from ..functions.compatible import iterative_kernel_solve
from ..functions.matrix_functions.taylor import phi_action_pullback, phi_action_tangent
from ..ir import Value
from ..methods import Method
from ..operators import (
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
    inv,
    same,
)
from ..planner.goals import Answer, RewriteStep, concrete_method, uses_auto_method
from ..planner.report import selected_steps
from ..preconditioning import adi_pullback
from ..properties import unitary
from ..rules import Rule, derivatives, randnla, shifted_spectral, tangents
from ..structures.block_bands.rules import solve_cyclic_reduction


@dataclass(frozen=True)
class Premise:
    """A hypothesis of the equality, its origin, and its numerical evidence."""

    name: str
    statement: str
    origin: str
    runtime_evidence: str


@dataclass(frozen=True)
class Validation:
    """A selected step and the equality emitted for Lean."""

    step: RewriteStep
    declaration: str
    contract: str
    premises: tuple[Premise, ...]


@dataclass(frozen=True)
class Composition:
    """Equalities within one goal. `inverse_steps` gives the validations lifted through inverse."""

    validations: tuple[Validation, ...]
    declaration: str
    premises: tuple[Premise, ...]
    inverse_steps: tuple[Validation, ...] = ()


@dataclass(frozen=True)
class Unvalidated:
    """A selected rule or rewrite application without an instantiated goal."""

    rule: Rule
    reason: str
    step: RewriteStep | None = None


@dataclass(frozen=True)
class Obligation:
    """An exact rule and the theorem available to discharge its algebraic obligation.

    Instantiation on the selected inputs and discharge of the theorem's premises
    are tracked separately in `Proof.validations` and `Proof.unvalidated`.
    """

    rule: Rule
    theorem: str | None


@dataclass(frozen=True)
class NumericalSpec:
    """A numerical algorithm. Its rule carries the statement and literature reference.

    A supporting theorem can describe a recurrence, projection, or estimator.
    Accuracy of the computed answer depends on the method's numerical specification.
    Native network algorithms have a method but no registered rule.
    Methods can be empty when a specialized rule takes its settings from query fields.
    """

    rule: Rule | None
    methods: tuple[type[Method], ...]
    supporting_theorem: str | None


@dataclass(frozen=True)
class Proof:
    """Lean source and its coverage. Compile the source to check the goals.

    `obligations` records every selected exact rule, including rules sharing a theorem.
    `theorems` lists their distinct resolved declarations and `missing` names exact
    rules with unresolved references. A Lean `#check` exposes the general theorem type.
    `validations` gives the separately instantiated goals and their premises.
    `numerical` records algorithms whose accuracy depends on a numerical specification.
    `compositions` gives equalities from consecutive steps, including lifts through
    inverse and any inverse normalization needed to reach the next expression.
    `unvalidated` lists applications without emitted goals, and `trusted` records
    assumptions outside those goals.
    """

    theorems: tuple[str, ...]
    missing: tuple[str, ...]
    source: str
    validations: tuple[Validation, ...] = ()
    unvalidated: tuple[Unvalidated, ...] = ()
    trusted: tuple[str, ...] = (
        "Python translation of operator trees and sharing of symbolic array references",
        "Exact matrix meanings of leaves, orientations, weighted sums, products and inverses",
        "Row-major indexing of Kronecker products and consecutive indexing of block matrices",
        "Selection indices interpreted as in-range finite indices",
        "Numerical kernels and runtime status checks",
    )
    compositions: tuple[Composition, ...] = ()
    obligations: tuple[Obligation, ...] = ()
    numerical: tuple[NumericalSpec, ...] = ()


_source_tokens = re.compile(
    r'/-|--[^\n]*|"(?:\\.|[^"\\])*"'
    r"|^[ \t]*namespace\s+([\w'.]+)"
    r"|^[ \t]*end\s+([\w'.]+)"
    r"|^[ \t]*(theorem|lemma)\s+([\w'.]+)",
    re.MULTILINE,
)
_comment_tokens = re.compile(r"/-|-/")


def _declared(source, *, include_lemmas):
    depth = position = 0
    namespaces: list[str] = []
    while match := (_comment_tokens if depth else _source_tokens).search(source, position):
        position = match.end()
        if match[0] == "/-":
            depth += 1
        elif match[0] == "-/":
            depth -= 1
        elif match[1]:
            namespaces.append(match[1])
        elif match[2]:
            if namespaces and namespaces[-1] == match[2]:
                namespaces.pop()
        elif match[3] == "theorem" or (match[3] == "lemma" and include_lemmas):
            name = match[4]
            full = name if name.startswith("Structax.") else ".".join((*namespaces, name))
            if full.startswith("Structax."):
                yield full


def _library_declarations(root, *, include_lemmas):
    paths = (root / "Structax.lean", *(root / "Structax").rglob("*.lean"))
    return frozenset(
        name
        for path in paths
        for name in _declared(path.read_text(encoding="utf-8"), include_lemmas=include_lemmas)
    )


def theorems(root: Path) -> frozenset[str]:
    """Library contracts introduced by `theorem`. Proofs may also use auxiliary lemmas."""
    return _library_declarations(root, include_lemmas=False)


# Direct imports checked in Lean alongside the Structax theorems in the axiom audit.
_MATHLIB_THEOREMS = frozenset(
    {
        "Matrix.dotProduct_mulVec",
        "Matrix.diag_apply",
        "Matrix.hadamard_apply",
        "Matrix.kronecker_apply",
        "Matrix.blockDiagonal'_apply",
        "Matrix.mul_apply",
        "Matrix.mulVec_single_one",
        "Matrix.posDef_iff_dotProduct_mulVec",
        "Matrix.blockDiagonal_apply",
        "Matrix.IsHermitian.hadamard",
    }
)


# These algorithms get their settings from query fields or specialized dispatch
# predicates instead of declaring a concrete method on the rule.
_NUMERICAL_RULES = frozenset(
    {
        iterative_kernel_solve,
        shifted_spectral.shared_shifted_lanczos,
        shifted_spectral.read_shifted_lanczos,
        shifted_spectral.shifted_solve_tangent,
        shifted_spectral.shifted_solve_pullback,
        randnla.shared_lanczos,
        randnla.trace_log_slq_pullback,
        randnla.trace_log_slq_tangent,
        derivatives.slq_quadrature_pullback,
        tangents.slq_quadrature_tangent,
        phi_action_pullback,
        phi_action_tangent,
        probing.inverse_graph_pullback,
        probing.inverse_graph_tangent,
        adi_pullback,
    }
)


def _numerical(rule):
    if rule in _NUMERICAL_RULES:
        return True
    # Direct coloring recovers entries under a sparsity promise. Odd-even block
    # elimination runs to completion. Both rules have exact algebraic contracts.
    if rule in (probing.diagonal_graph, solve_cyclic_reduction):
        return False
    if rule.method not in (None, Method):
        return not rule.method.exact
    # Method itself delegates to another query. That query has its own obligation.
    # A fusion or specialized differential may inherit its numerical producers.
    return any(_numerical(producer) for producer in rule.producers)


def _coverage(plan, declared, candidates, assembled, rewrites):
    # A joint producer has no method on its own goal. Projection edges carry
    # the methods of the queries it actually answered, including for custom fusions.
    methods = {}
    for step in candidates:
        if (
            step.rule is None
            and not uses_auto_method(step.goal)
            and (method := concrete_method(step))
            and not method.exact
        ):
            for goal in step.needs:
                producer = assembled.choice[goal].rule
                if producer is not None and producer.groups is not None:
                    methods.setdefault(producer, {})[method] = None
        elif (
            step.rule in _NUMERICAL_RULES
            and isinstance(step.goal, Answer)
            and step.goal.method is not None
            and not uses_auto_method(step.goal)
        ):
            method = type(step.goal.method.structure.tree)
            methods.setdefault(step.rule, {})[method] = None

    obligations, numerical = [], []
    rules = dict.fromkeys(plan.rules_used)
    rules.update(dict.fromkeys(step.rule for step in rewrites))
    for rule in rules:
        theorem = rule.proof if rule.proof in declared else None
        if rule in methods or _numerical(rule):
            declared_methods = (rule.method,) if rule.method not in (None, Method) else ()
            numerical.append(
                NumericalSpec(rule, tuple(methods.get(rule, declared_methods)), theorem)
            )
        else:
            obligations.append(Obligation(rule, theorem))
    # A network extraction may itself perform a Krylov solve outside the rule planner.
    extracted = getattr(plan, "_extracted", None)
    if extracted is not None:
        numerical.extend(NumericalSpec(None, (m,), None) for m in extracted.methods if not m.exact)
    return tuple(obligations), tuple(numerical)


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


@dataclass(frozen=True)
class _Equality:
    validation: Validation
    variables: dict[tuple[Value, str], str]
    lhs: str
    rhs: str
    source: str
    under_inverse: bool = False
    normalized_rhs: str | None = None
    inverse_premises: tuple[Premise, ...] = ()
    inverse_simplifiers: tuple[str, ...] = ()

    @property
    def endpoints(self):
        if self.under_inverse:
            return f"({self.lhs}⁻¹)", self.normalized_rhs or f"({self.rhs}⁻¹)"
        return self.lhs, self.rhs


def _theorem(name, variables, lhs, rhs, tactic, premises):
    binders = "".join(f" ({name} : {type_})" for (_, type_), name in variables.items())
    assumptions = "".join(f"\n    ({p.name} : {p.statement})" for p in premises)
    return (
        f"\ntheorem {name} {{𝕜 : Type}} [RCLike 𝕜]{binders}{assumptions} :\n"
        f"    {lhs} =\n"
        f"      {rhs} := by\n"
        f"{tactic}"
    )


def _equality(step, name, matrices, lhs, rhs, tactic, premises=(), *, simp=False):
    source = _theorem(name, matrices.variables, lhs, rhs, tactic, premises)
    if simp:
        source = "\nset_option linter.unusedSimpArgs false in" + source
    return _Equality(
        Validation(step, name, "Same problem", premises), matrices.variables, lhs, rhs, source
    )


_WOODBURY = "Structax.Updates.woodbury"


def _woodbury(step, index, matrices):
    source = step.source
    choice = step.choice
    if not isinstance(source, Inverse) or not isinstance(source.operand, Sum):
        raise Unsupported("Woodbury needs an inverse of a sum")
    weights, terms = source.operand.weights, source.operand.terms
    if type(choice) is not int or not 0 <= choice < len(terms) or len(terms) < 2:
        raise Unsupported("Woodbury needs the selected term of a sum")
    update = terms[choice]
    if not isinstance(update, Product) or len(update.factors) < 2:
        raise Unsupported("Woodbury needs a product for the update")
    left, *middle, right = update.factors

    lhs = matrices.read(source)
    base_weights = weights[:choice] + weights[choice + 1 :]
    base_terms = terms[:choice] + terms[choice + 1 :]
    base = matrices.sum(base_weights, base_terms)
    inverse_premises, inverse_simplifiers = (), ""
    if len(base_terms) == 1 and literal_one(base_weights[0]):
        (base_operator,) = base_terms
        normalized, inverse_premises, rules = _inverse_result(base_operator, matrices)
        if matrices.read(normalized) != f"({base}⁻¹)":
            inverse_simplifiers = ", ".join(rules) + ",\n    "
    u, w = matrices.read(left), matrices.read(right)
    center = _product(map(matrices.read, middle)) if middle else _identity(left.shape[1])
    if int(left.shape[1]) < int(right.shape[0]):
        c = matrices.scale(weights[choice], _identity(left.shape[1]))
        w = f"({center} * {w})"
    else:
        c = matrices.scale(weights[choice], center)
    rhs = matrices.result(step)
    premises = (
        Premise(
            "hA",
            f"IsUnit {base}",
            "Invertibility of the sum of the terms outside the selected update",
            "A successful runtime solve of the base supplies numerical evidence via factor checks.",
        ),
        Premise(
            "hcore",
            f"IsUnit (1 + {w} * {base}⁻¹ * {u} * {c})",
            "Invertibility of the small core formed from the base and selected update",
            "A successful runtime solve of the core supplies numerical evidence via factor checks.",
        ),
    )
    tactic = (
        f"  simpa only [{inverse_simplifiers}"
        "Matrix.mul_assoc, Matrix.one_mul, Matrix.mul_one, inv_one,\n"
        "    Matrix.mul_smul, Matrix.smul_mul, sub_eq_add_neg, neg_one_smul, ← neg_smul,\n"
        "    neg_add, neg_neg, neg_div, neg_mul, one_smul, add_assoc, add_comm,\n"
        "    add_left_comm] using\n"
        f"    ({_WOODBURY} {base} {u} {c} {w} hA hcore)\n"
    )
    return _equality(
        step,
        f"woodbury_step_{index}",
        matrices,
        lhs,
        rhs,
        tactic,
        (*premises, *inverse_premises),
        simp=bool(inverse_simplifiers),
    )


_MUL_ADD = "Structax.Algebra.mul_add"
_KRON_ADD = "Structax.Algebra.kron_add"
_KRON_MUL = "Structax.Algebra.kron_mul_kron"
_INV_BLOCK = "Structax.Updates.inv_unit_block"
_BLOCK_LDU = "Structax.Updates.block_ldu"


def _block_ldu(step, index, matrices):
    source = step.source
    if not isinstance(source, Block) or len(source.rows) != 2 or len(source.rows[0]) != 2:
        raise Unsupported("block elimination needs a two-by-two grid")
    (a, b), (c, d) = source.rows
    if a.shape[0] != a.shape[1] or d.shape[0] != d.shape[1]:
        raise Unsupported("block elimination needs square diagonal blocks")

    name = f"{step.rule.name}_step_{index}"
    lhs = matrices.read(source)
    rhs = matrices.result(step)
    upper_zero, lower_zero = isinstance(b, Zero), isinstance(c, Zero)
    if upper_zero and lower_zero:
        tactic = "  simp only [Matrix.one_mul]\n"
        return _equality(step, name, matrices, lhs, rhs, tactic, simp=True)

    factors = step.result.factors if isinstance(step.result, Product) else (step.result,)
    first = next((part for part in factors if not isinstance(part, Identity)), None)
    if upper_zero or lower_zero:
        # The direct sum comes first for an upper triangular matrix pivoting on A,
        # or for a lower triangular matrix pivoting on D.
        pivot_a = isinstance(first, BlockDiagonal) == lower_zero
    elif isinstance(first, Block):
        # The factor on the left of the direct sum is lower triangular for pivot A.
        pivot_a = isinstance(first.rows[0][1], Zero)
    else:
        raise Unsupported("cannot identify the selected block pivot")

    parts = " ".join(matrices.read(part) for part in (a, b, c, d))
    pivot, projection = ("A", 1) if pivot_a else ("D", 2)
    premise = Premise(
        f"h{pivot}",
        f"IsUnit {matrices.read(a if pivot_a else d)}",
        f"Invertibility of the {'upper-left' if pivot_a else 'lower-right'} diagonal pivot",
        "A successful runtime solve of the selected pivot supplies numerical evidence "
        "via factor checks when the plan performs that solve.",
    )
    tactic = (
        "  have hldu := congrArg (Matrix.reindexLinearEquiv 𝕜 𝕜 finSumFinEquiv finSumFinEquiv)\n"
        f"      (({_BLOCK_LDU} {parts}).{projection} {premise.name})\n"
        "  simp only [Matrix.reindexLinearEquiv_mul, Matrix.mul_assoc, Matrix.one_mul,\n"
        "    Matrix.mul_one, Matrix.mul_zero, Matrix.zero_mul, neg_zero, add_zero, add_assoc,\n"
        "    Matrix.fromBlocks_one, Matrix.reindexLinearEquiv_one, inv_one, sub_eq_add_neg,\n"
        "    neg_smul, one_smul, neg_one_smul, Matrix.mul_smul, Matrix.smul_mul] at hldu ⊢\n"
        "  with_reducible exact hldu\n"
    )
    return _equality(step, name, matrices, lhs, rhs, tactic, (premise,), simp=True)


_simplifiers = {
    _MUL_ADD: (
        f"{_MUL_ADD}.1, {_MUL_ADD}.2, Matrix.mul_assoc, Matrix.mul_smul, Matrix.smul_mul,\n"
        "    Matrix.one_mul, Matrix.mul_one, smul_add, smul_smul"
    ),
    _KRON_ADD: (
        f"Matrix.kronecker, {_KRON_ADD}.1, {_KRON_ADD}.2,\n"
        "    Matrix.kronecker_smul, Matrix.smul_kronecker, map_add, map_smul,\n"
        "    smul_add, smul_smul, add_assoc, add_comm, add_left_comm"
    ),
    _KRON_MUL: (
        f"Matrix.kronecker, Matrix.reindexLinearEquiv_mul, {_KRON_MUL},\n"
        "    Matrix.mul_assoc, Matrix.one_mul, Matrix.mul_one"
    ),
    _INV_BLOCK: (
        f"Matrix.coe_reindexLinearEquiv, Matrix.inv_reindex, {_INV_BLOCK}.1, {_INV_BLOCK}.2,\n"
        "    neg_one_smul, ← neg_div, ← neg_mul, ← neg_smul, neg_add_rev, neg_neg, neg_zero,\n"
        "    add_assoc, add_comm, add_left_comm"
    ),
}


def _algebraic(step, index, matrices):
    lhs = matrices.read(step.source)
    rhs = matrices.result(step)
    tactic = f"  simp only [{_simplifiers[step.rule.proof]}]"
    if step.rule.proof == _MUL_ADD:
        tactic += " <;> try simp only [add_assoc, add_comm, add_left_comm]"
    tactic += "\n"
    return _equality(step, f"{step.rule.name}_step_{index}", matrices, lhs, rhs, tactic, simp=True)


_INVERSE_SIMPLIFIERS = (
    "Matrix.mul_inv_rev",
    "Matrix.coe_reindexLinearEquiv",
    "Matrix.inv_reindex",
    "Matrix.kronecker",
    "Matrix.inv_kronecker",
    "inv_one",
    "Matrix.one_mul",
    "Matrix.mul_one",
    "Matrix.zero_mul",
    "Matrix.mul_zero",
    "neg_zero",
)


def _inverse_result(operator, matrices):
    """Interpret inverse normalization, with explicit premises for direct sums."""
    premises, simplifiers = [], []

    def invertible(part):
        name = f"pivot{len(premises)}"
        premises.append(
            Premise(
                name,
                f"IsUnit {matrices.read(part)}",
                "Invertibility of a factor whose inverse normalization requires it",
                "A successful runtime solve supplies numerical evidence via factor checks.",
            )
        )
        return name

    def visit(part):
        if unitary in part.properties:
            raise Unsupported("no normalization equality for inversion of a unitary promise")
        if isinstance(part, (Product, Kronecker, BlockDiagonal)):
            factors = part.blocks if isinstance(part, BlockDiagonal) else part.factors
            if any(rows != cols for rows, cols in (factor.shape for factor in factors)):
                return
            if isinstance(part, BlockDiagonal):
                if len(factors) != 2:
                    raise Unsupported("Lean direct sums need two blocks")
                left, right = factors
                a, d = matrices.read(left), matrices.read(right)
                h_a, h_d = invertible(left), invertible(right)
                simplifiers.append(
                    f"Matrix.inv_fromBlocks_zero₁₂_of_isUnit_iff {a} "
                    f"{_zero(right.shape[0], left.shape[1])} {d} (iff_of_true {h_a} {h_d})"
                )
            for factor in factors:
                visit(factor)
        elif isinstance(part, Inverse):
            h = invertible(part.operand)
            simplifiers.append(
                f"Matrix.nonsing_inv_nonsing_inv {matrices.read(part.operand)} "
                f"(Matrix.isUnit_iff_isUnit_det.mp {h})"
            )
        elif isinstance(part, Sum) and len(part.terms) == 1 and not part.properties:
            raise Unsupported("no inverse normalization equality for a scaled single term")

    visit(operator)
    return inv(operator), tuple(premises), (*_INVERSE_SIMPLIFIERS, *simplifiers)


def _compose(chain):
    declaration = chain[0].validation.declaration
    if len(chain) > 1:
        declaration += f"_through_{chain[-1].validation.declaration}"
    inverse_steps = tuple(eq.validation for eq in chain if eq.under_inverse)
    if inverse_steps:
        declaration += "_in_inverse"
    variables, premises, calls = {}, {}, []

    def bind(premise):
        return premises.setdefault(
            premise.statement, replace(premise, name=f"h{len(premises)}")
        ).name

    for equality in chain:
        variables.update(equality.variables)
        validation = equality.validation
        names = tuple(map(bind, validation.premises))
        arguments = " ".join(("𝕜", "_", *equality.variables.values(), *names))
        call = f"(@{validation.declaration} {arguments})"
        if equality.under_inverse:
            matrix_type = _matrix(validation.step.source.shape)
            call = f"(congrArg (fun A : {matrix_type} ↦ A⁻¹) {call})"
        if equality.normalized_rhs is not None:
            substitutions = {premise.name: bind(premise) for premise in equality.inverse_premises}
            simplifiers = ", ".join(equality.inverse_simplifiers)
            simplifiers = re.sub(
                r"\bpivot\d+\b", lambda match: substitutions[match[0]], simplifiers
            )
            calls.append(
                f"(Eq.trans {call} (show ({equality.rhs}⁻¹) = {equality.normalized_rhs} from by\n"
                f"    simp only [{simplifiers}] <;> simp only [Matrix.mul_assoc]))"
            )
        else:
            calls.append(call)

    transitivity = reduce(lambda left, right: f"(Eq.trans {left} {right})", calls)
    hypotheses = tuple(premises.values())
    composition = Composition(
        tuple(eq.validation for eq in chain), declaration, hypotheses, inverse_steps
    )
    source = _theorem(
        declaration,
        variables,
        chain[0].endpoints[0],
        chain[-1].endpoints[1],
        f"  exact {transitivity}\n",
        hypotheses,
    )
    if any(eq.normalized_rhs is not None for eq in chain):
        source = "\nset_option linter.unusedSimpArgs false in" + source
    return composition, source


_generators = {
    **dict.fromkeys(_simplifiers, _algebraic),
    _WOODBURY: _woodbury,
    _BLOCK_LDU: _block_ldu,
}


def proof(plan: Plan, root: Path) -> Proof:
    """Export rule-level obligations, numerical specifications and supported rewrite goals."""
    declared = _library_declarations(root, include_lemmas=True) | _MATHLIB_THEOREMS
    stage = getattr(plan, "stage", plan)
    assembled = getattr(stage, "_assembled", None)
    candidates = tuple(selected_steps(assembled)) if assembled is not None else ()
    rewrites = plan.rewrite_steps
    obligations, numerical = _coverage(plan, declared, candidates, assembled, rewrites)
    uses = {}
    for o in obligations:
        if o.theorem is not None:
            uses.setdefault(o.theorem, []).append(" ".join(o.rule.name.splitlines()))
    missing = tuple(o.rule.name for o in obligations if o.theorem is None)
    source = "import Structax\n" + "".join(
        f"-- Algebraic obligation for {', '.join(names)}\n#check @{theorem}\n"
        for theorem, names in uses.items()
    )
    for spec in numerical:
        methods = ", ".join(" ".join(method.__name__.splitlines()) for method in spec.methods)
        label = spec.rule.name if spec.rule is not None else methods
        source += f"-- Numerical specification for {' '.join(label.splitlines())}\n"
        if spec.rule is not None:
            if methods:
                source += f"-- Method: {methods}\n"
            for detail in (spec.rule.statement, spec.rule.reference):
                if detail:
                    source += f"-- {' '.join(detail.splitlines())}\n"
    for name in missing:
        source += f"-- Unresolved theorem for {' '.join(name.splitlines())}\n"
    validations, goals, unvalidated, compositions = [], [], [], []
    # RewriteStep equality omits the source and result, so track application identity.
    considered_steps = set()
    index = 0
    for candidate in candidates:
        names, chain = {}, []
        if not candidate.rewrites:
            continue
        goal = candidate.goal
        operand = goal.operator if isinstance(goal, Answer) else goal.operators
        current = operand.read()
        for step in candidate.rewrites:
            direct = same(current, step.source)
            under_inverse = (
                not direct and isinstance(current, Inverse) and same(current.operand, step.source)
            )
            current = step.result
            index += 1
            rule = step.rule
            considered_steps.add(id(step))
            generate = _generators.get(rule.proof)
            equality = None
            try:
                if generate is None:
                    raise Unsupported("no equality generator")
                if rule.proof not in declared:
                    raise Unsupported("the equality theorem is missing")
                matrices = _Matrices(names)
                equality = generate(step, index, matrices)
            except Unsupported as exc:
                unvalidated.append(Unvalidated(rule, str(exc), step))

            if under_inverse:
                current = None
                try:
                    matrices = _Matrices(names) if equality is None else matrices
                    current, premises, simplifiers = _inverse_result(step.result, matrices)
                    if equality is not None:
                        rhs = matrices.read(current)
                        equality = replace(equality, under_inverse=True)
                        if rhs != equality.endpoints[1]:
                            equality = replace(
                                equality,
                                normalized_rhs=rhs,
                                inverse_premises=premises,
                                inverse_simplifiers=simplifiers,
                            )
                except Unsupported as exc:
                    if equality is not None:
                        unvalidated.append(Unvalidated(rule, str(exc), step))
                    equality = None

            if chain and (
                not (direct or under_inverse)
                or equality is None
                or chain[-1].endpoints[1] != equality.endpoints[0]
            ):
                if len(chain) > 1 or chain[0].under_inverse:
                    composition, goal = _compose(chain)
                    compositions.append(composition)
                    goals.append(goal)
                chain = []
            if equality is not None:
                validations.append(equality.validation)
                goals.append(equality.source)
                chain.append(equality)
        if chain and (len(chain) > 1 or chain[0].under_inverse):
            composition, goal = _compose(chain)
            compositions.append(composition)
            goals.append(goal)
    # Normalization and native network rewrites can sit outside assembled candidates.
    for step in rewrites:
        if id(step) not in considered_steps:
            unvalidated.append(Unvalidated(step.rule, "no instantiated equality", step))
    rewrite_rules = {step.rule for step in rewrites}
    unvalidated.extend(
        Unvalidated(o.rule, "no instantiated goal")
        for o in obligations
        if o.rule not in rewrite_rules
    )
    if goals:
        source += "\nopen scoped Matrix\n" + "".join(goals)
    return Proof(
        tuple(uses),
        missing,
        source,
        tuple(validations),
        tuple(unvalidated),
        compositions=tuple(compositions),
        obligations=obligations,
        numerical=numerical,
    )


__all__ = ["Composition", "Premise", "Proof", "Unvalidated", "Validation", "proof", "theorems"]
