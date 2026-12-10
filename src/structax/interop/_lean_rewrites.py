"""Validate selected rewrites and compose consecutive equalities within a goal."""

import re
from dataclasses import dataclass, replace

from ..algebra import TensorNetwork
from ..errors import Unsupported
from ..fields import literal_one
from ..ir import Value
from ..operators import (
    Block,
    BlockDiagonal,
    Identity,
    Inverse,
    Kronecker,
    Product,
    Sum,
    Zero,
    inv,
    same,
)
from ..planner.goals import Answer
from ..properties import unitary
from ._lean_certificates import _tensor_rewrite_validation
from ._lean_manifest import Composition, Premise, UnvalidatedStep, Validation
from ._lean_matrix import _identity, _Matrices, _matrix, _product, _theorem, _zero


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


def _equality(step, name, matrices, lhs, rhs, tactic, premises=()):
    source = _theorem(name, matrices.variables, lhs, rhs, tactic, premises)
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
        return _equality(step, name, matrices, lhs, rhs, tactic)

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
    return _equality(step, name, matrices, lhs, rhs, tactic, (premise,))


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
    return _equality(step, f"{step.rule.name}_step_{index}", matrices, lhs, rhs, tactic)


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

    calc = "  calc\n" + "".join(
        f"    {lhs if i == 0 else '_'} = {rhs} := {call}\n"
        for i, ((lhs, rhs), call) in enumerate(
            zip((eq.endpoints for eq in chain), calls, strict=True)
        )
    )
    hypotheses = tuple(premises.values())
    composition = Composition(
        tuple(eq.validation for eq in chain), declaration, hypotheses, inverse_steps
    )
    source = _theorem(
        declaration,
        variables,
        chain[0].endpoints[0],
        chain[-1].endpoints[1],
        calc,
        hypotheses,
    )
    return composition, source


_generators = {
    **dict.fromkeys(_simplifiers, _algebraic),
    _WOODBURY: _woodbury,
    _BLOCK_LDU: _block_ldu,
}


def _rewrite_validations(plan, candidates, rewrites, declared):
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
                if rule.proof not in declared:
                    raise Unsupported("the equality theorem is missing")
                if generate is None:
                    if isinstance(step.source, TensorNetwork) or isinstance(
                        step.result, TensorNetwork
                    ):
                        validation, tensor_goal = _tensor_rewrite_validation(
                            plan, step, candidate, index
                        )
                        validations.append(validation)
                        goals.append(tensor_goal)
                    else:
                        raise Unsupported("no equality generator")
                else:
                    matrices = _Matrices(names)
                    equality = generate(step, index, matrices)
            except Unsupported as exc:
                unvalidated.append(UnvalidatedStep(rule, str(exc), step))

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
                        unvalidated.append(UnvalidatedStep(rule, str(exc), step))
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
    # Normalization can sit outside assembled candidates.
    for step in rewrites:
        if id(step) not in considered_steps:
            unvalidated.append(UnvalidatedStep(step.rule, "no instantiated equality", step))
    return validations, goals, unvalidated, compositions
