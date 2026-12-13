"""Generate exact root, differential, and tensor rewrite certificates."""

from collections.abc import Callable
from dataclasses import replace
from functools import partial
from math import prod

from ...errors import PlanningError, Unsupported
from ...ir import Value
from ...operators import same
from ...planner.differential import differentiable, primal_query
from ...planner.goals import make_query
from ...planner.report import output_keys
from ...rules import Rule
from ._manifest import Certificate, CertificateGap, Premise, Validation
from ._premises import _PlanPremises
from ._provenance import _certificate_provenance, _certificate_steps, _derivative_steps
from ._ssa import _program_terms, _scalar, _value_term
from ._symbolic import _symbolic_obligation
from ._tensor import (
    _conjugate,
    _coordinates,
    _direction,
    _dual,
    _matrix_entries,
    _pointwise,
    _query_entries,
    _Scalar,
    _shape,
    _sum_tensor,
    _Tensor,
    _Term,
    _unary,
)


def _expression(tensor) -> _Term:
    # The finite certificate makes every coordinate equality explicit. Large or
    # non-static index domains need a symbolic certificate rather than expansion.
    if prod(tensor.shape) > 256:
        raise Unsupported("the exact tensor certificate would expand more than 256 coordinates")
    terms = [_scalar(tensor.at(i)).value for i in _coordinates(tensor.shape)]
    if sum(len(term.text) for term in terms) > 12_000:
        raise Unsupported("the exact contraction exceeds the coordinate proof size limit")
    if not tensor.shape:
        return _Term.combine(f"({terms[0]} : 𝕜)", *terms)
    entries = ", ".join(map(str, terms))
    return _Term.combine(f"(![{entries}] : Fin {prod(tensor.shape)} → 𝕜)", *terms)


class _CertificateContext:
    def __init__(self, plan):
        self.plan = plan
        self.assembled = plan._assembled
        self.variables = {}
        self.premises = {}
        self.nonzero_entries: dict[str, str] = {}
        self.real_entries: dict[str, str] = {}
        self.arguments: dict[Value, Callable[[], _Tensor]] = {
            v: partial(self.input, v, f"x{i}") for i, v in enumerate(plan._program.inputs)
        }
        self.resolve, self.instructions = _program_terms(
            plan._program.body, self.arguments, nonzero=self.nonzero_entries
        )

    def input(self, value, name):
        if not differentiable(value):
            raise Unsupported("exact value certificates need real or complex data")
        shape = _shape(value)
        complex_ = value.dtype.kind == "c"
        # Use one scalar field for arithmetic, with real storage embedded when a
        # complex output or input also occurs in this root.
        domain = "𝕜" if complex_ else "ℝ"
        self.variables[name] = " → ".join((*(f"Fin {size}" for size in shape), domain))

        def at(index):
            refs = " ".join(map(str, index))
            term = f"({name} {refs})" if refs else name
            return _Scalar(term if complex_ else f"({term} : 𝕜)")

        return _Tensor(shape, at, complex_)

    def nonzero(self, value, *, real=False):
        statement = f"{value.text} ≠ (0 : 𝕜)"
        if statement not in self.premises:
            premise = Premise(
                f"nonzero_{len(self.premises)}",
                statement,
                "Exact invertibility of a diagonal entry",
                "Runtime singularity checks provide numerical evidence.",
            )
            self.premises[statement] = premise
            self.nonzero_entries[value.text] = f"conditions.{premise.name}"
            self.nonzero_entries[_unary("conj", value).text] = (
                f"(star_ne_zero.mpr conditions.{premise.name})"
            )
        if real and value.text not in self.real_entries:
            statement = f"starRingEnd 𝕜 {value.text} = {value.text}"
            premise = Premise(
                f"real_diag_{len(self.real_entries)}",
                statement,
                "A Hermitian diagonal has real entries.",
                "The diagonal solve checks reality when verifying positive definiteness.",
            )
            self.premises[statement] = premise
            self.real_entries[value.text] = premise.name

    def _step(self, lhs, rhs, shape, reverse):
        """Choose the normalization required by this pair of exact expressions."""
        if lhs == rhs:
            return "rfl"
        tactics = []
        if shape:
            tactics.append("funext i")
        guards = [
            f"ite_eq_left {proof}"
            for value, proof in self.nonzero_entries.items()
            if value in lhs.divisors or value in rhs.divisors
        ]
        if guards:
            tactics.append(f"simp only [{', '.join(guards)}]")
        if shape:
            # Only distribute tactics when case splitting creates multiple goals.
            if prod(shape) == 1:
                tactics.extend(("fin_cases i", "simp", "ring"))
            else:
                tactics.append("fin_cases i <;> simp <;> ring")
        else:
            if reverse and (lhs.has_star or rhs.has_star):
                rules = [
                    "RCLike.star_def",
                    *(f"conditions.{p}" for p in self.real_entries.values()),
                ]
                tactics.append(f"simp [{', '.join(rules)}]")
            tactics.append("ring")
        return "\n      ".join(tactics)

    def theorem(self, declaration, before, expressions, shape, *, reverse=False):
        if not expressions:
            raise ValueError("an equality certificate needs a destination")
        binders = "{𝕜 : Type} [RCLike 𝕜]" + "".join(
            f" ({name} : {domain})" for name, domain in self.variables.items()
        )
        # Plan admission can require more than the mathematical identity.
        # Retain the whole contract, and project only the facts each step uses.
        prelude, requires, intro = "", "", ""
        if self.premises:
            domain = f"{declaration}_Conditions"
            fields = "".join(f"    ({p.name} : {p.statement})\n" for p in self.premises.values())
            prelude = f"structure {domain} {binders} : Prop where\n{fields}\n"
            requires = f"{domain} (𝕜 := 𝕜) {' '.join(self.variables)} →\n    "
            intro = "  intro conditions\n"
        calc = []
        lhs = before
        for i, rhs in enumerate(expressions):
            tactic = self._step(lhs, rhs, shape, reverse)
            calc.append(f"    {lhs if i == 0 else '_'} = {rhs} := by\n      {tactic}\n")
            lhs = rhs
        return (
            f"\nsection\n{prelude}variable {binders}\n"
            f"theorem {declaration} :\n    {requires}{before} =\n      {expressions[-1]} := by\n"
            f"{intro}  calc\n" + "".join(calc) + "end\n"
        )

    def value(self, index, goal, arguments):
        expected = _query_entries(make_query(goal, arguments), self.resolve, self.nonzero)
        actual = _value_term(self.plan._program.results[index], self.resolve, self.instructions)
        if expected.shape != actual.shape:
            raise Unsupported("the query and recorded value have different coordinate shapes")
        return expected, actual

    def rewrite_expressions(self, goal, arguments, shape):
        query = primal_query(goal, arguments)
        candidate = self.assembled.choice[goal]
        bindings = {
            v: lambda a=a: self.resolve(a) for v, a in zip(candidate.params, arguments, strict=True)
        }
        resolve, _ = _program_terms(candidate.body, bindings, self.resolve)
        for step in candidate.rewrites:
            if not same(query.operator, step.source):
                break
            try:
                query = replace(query, operator=step.result)
                value = _query_entries(query, resolve, self.nonzero)
                if value.shape != shape:
                    break
                yield _expression(value)
            except (Unsupported, ValueError):
                # Compare the root directly when an intermediate has no interpretation.
                break

    def derivative(self, index, goal, arguments, expected, mode, program):
        working = self.plan._forward.assembled
        if working is not self.assembled:
            raise Unsupported("working precision needs an explicit exact derivative interpretation")
        count = len(working.graph.roots)
        primal = working.program
        prefix = len(primal.inputs)
        bindings = {
            formal: self.arguments[actual]
            for formal, actual in zip(program.inputs[:prefix], primal.inputs, strict=True)
        }
        held_records = primal.results[count:]
        answer_values = tuple(
            v
            for r in primal.results[:count]
            for v in (r.value if isinstance(r.value, tuple) else (r.value,))
        )
        retained = (*held_records, *primal.results[:count])
        retained = tuple(
            (record, value)
            for record in retained
            for value in (record.value if isinstance(record.value, tuple) else (record.value,))
        )
        for formal, (record, value) in zip(program.inputs[prefix:], retained):

            def get(record=record, value=value):
                if record.value is value:
                    return _value_term(record, self.resolve, self.instructions)
                return self.resolve(value)

            bindings[formal] = get
        prefix += len(retained)
        floating = tuple(v for v in primal.inputs if differentiable(v))
        varied = program.inputs[-len(floating) :] if floating else ()
        directions = {p: partial(self.input, p, f"d{i}") for i, p in enumerate(floating)}

        def direction(value):
            base = self.resolve(value)
            return _dual(base, directions[value]()) if value in directions else base

        bars = program.inputs[prefix : prefix + len(answer_values)]
        if mode == "forward":
            bindings.update(zip(varied, directions.values(), strict=True))
        else:
            for i, bar in enumerate(bars):
                bindings[bar] = partial(self.input, bar, f"y{i}")
            prefix += len(answer_values)
            for mask in program.inputs[prefix : prefix + count]:
                bindings[mask] = partial(_Tensor, _shape(mask), lambda _: True)
            for parameter, value in zip(varied, floating, strict=True):
                bindings[parameter] = partial(direction, value)
        actual, instructions = _program_terms(program.body, bindings, nonzero=self.nonzero_entries)
        actual = _value_term(program.results[index], actual, instructions)
        analytic = _query_entries(make_query(goal, arguments), direction, self.nonzero)
        tangent = _direction(analytic)
        if mode == "forward":
            if tangent.shape != actual.shape:
                raise Unsupported("the query and recorded tangent have different shapes")
            return tangent, actual
        if any(isinstance(r.value, tuple) for r in primal.results[: index + 1]):
            raise Unsupported("tuple-valued cotangents need a product certificate")
        bar = self.input(bars[index], f"y{index}")
        pairing = _pointwise("mul", tangent.shape, _conjugate(bar), tangent)
        pairing = _sum_tensor(pairing, tuple(range(len(expected.shape))), (), {})
        if pairing.complex:
            projection = pairing
            pairing = _Tensor((), lambda _: _unary("real", projection.at(())))
        reverse = _direction(actual)
        return pairing, reverse


def emit_certificates(plan, assembled, declared, numerical, mode):
    certificates, sources, gaps = [], [], []
    derivative_rules: dict[Rule, None] = {}
    promises = _PlanPremises(plan)
    paths = output_keys(plan._layout.tree)
    derivative_program, derivative_error = None, None
    if mode is not None:
        try:
            derivative_program = plan._derivative_program(mode)
        except (PlanningError, Unsupported) as error:
            derivative_error = str(error)
    numerical_rules = {s.rule for s in numerical}
    for index, ((goal, arguments), path) in enumerate(
        zip(assembled.graph.roots, paths, strict=True)
    ):
        declaration = f"plan_certificate_{index}"
        context = _CertificateContext(plan)
        steps, candidates = _certificate_steps(assembled, goal)
        expected, primal_gap = None, None
        try:
            for step in steps:
                if step.rule in numerical_rules:
                    raise Unsupported(f"{step.rule.name} has a numerical specification")
                if step.rule.proof not in declared:
                    raise Unsupported(f"no equality theorem for {step.rule.name}")
            expected, actual = context.value(index, goal, arguments)
            lhs, rhs = _expression(expected), _expression(actual)
            intermediates = tuple(context.rewrite_expressions(goal, arguments, expected.shape))
            promises.bind(context, index, candidates)
            source = context.theorem(declaration, lhs, (*intermediates, rhs), expected.shape)
            sources.append(_certificate_provenance(steps) + source)
        except Unsupported as exc:
            primal_gap = str(exc)
            obligation, source = None, ""
            if not any(step.rule in numerical_rules for step in steps):
                try:
                    obligation, source = _symbolic_obligation(
                        plan, index, goal, arguments, primal_gap
                    )
                    if promises.cancellations[index] or any(
                        c.relied_on or c.verified for c in candidates
                    ):
                        raise Unsupported("the symbolic equality needs the selected rule premises")
                except Unsupported as symbolic:
                    obligation, source = None, ""
                    primal_gap += f". {symbolic}"
            gaps.append(CertificateGap(index, path, primal_gap, declaration=obligation))
            sources.append(_certificate_provenance(steps, numerical_rules) + source)
        cancellations = promises.cancellations[index]
        if cancellations:
            origins = ", ".join(f"{where} {prop.name}" for (where, prop), _ in cancellations)
            gaps.append(CertificateGap(index, path, f"Original generator erased for {origins}"))
        derivative_declaration = None
        if mode is not None:
            differential = []
            try:
                for step in _derivative_steps(plan, index, goal, arguments, mode, declared):
                    differential.append(step)
                    derivative_rules[step.rule] = None
                if derivative_program is None:
                    raise Unsupported(derivative_error)
                if primal_gap is not None:
                    raise Unsupported(f"the primal equality is open. {primal_gap}")
                expected_diff, actual_diff = context.derivative(
                    index, goal, arguments, expected, mode, derivative_program
                )
                diff = f"{declaration}_{mode}"
                sources.append(
                    _certificate_provenance(differential)
                    + context.theorem(
                        diff,
                        _expression(expected_diff),
                        (_expression(actual_diff),),
                        expected_diff.shape,
                        reverse=mode == "reverse",
                    )
                )
                derivative_declaration = diff
            except Unsupported as exc:
                # A free function standing for the derivative would not express
                # differentiation of this query with respect to these inputs.
                gaps.append(CertificateGap(index, path, str(exc), mode))
                sources.append(_certificate_provenance(differential))
            steps += tuple(differential)
        if primal_gap is not None:
            continue
        certificates.append(
            Certificate(
                index,
                path,
                declaration,
                steps,
                tuple(context.premises.values()),
                tuple(dict.fromkeys(p for c in candidates for p in c.verified)),
                (
                    *dict.fromkeys(p for c in candidates for p in c.relied_on),
                    *(pair for pair, _ in cancellations),
                ),
                derivative_declaration,
            )
        )
    for gap in gaps:
        mode = gap.derivative or "value"
        sources.append(
            f"\n-- Root {gap.root}, {mode} certificate gap: {' '.join(gap.reason.splitlines())}\n"
        )
    return tuple(certificates), tuple(sources), tuple(gaps), tuple(derivative_rules)


def _tensor_rewrite_validation(plan, step, candidate, index):
    context = _CertificateContext(plan)

    def input_value(value):
        if value not in candidate.params:
            return context.resolve(value)
        return context.input(
            value, f"a{next(i for i, v in enumerate(candidate.params) if v is value)}"
        )

    resolve, _ = _program_terms(candidate.body, {}, input_value)
    lhs = _matrix_entries(step.source, resolve, context.nonzero)
    rhs = _matrix_entries(step.result, resolve, context.nonzero)
    if lhs.shape != rhs.shape:
        raise Unsupported("a tensor rewrite changes the matrix cut")
    declaration = f"tensor_rewrite_step_{index}"
    source = context.theorem(declaration, _expression(lhs), (_expression(rhs),), lhs.shape)
    validation = Validation(step, declaration, "Same problem", tuple(context.premises.values()))
    return validation, source
