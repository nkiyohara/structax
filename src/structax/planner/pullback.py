"""Compiling the derivative of a plan.

A plan's cotangent is planned like its value. The forward program also returns the arrays
of the forms it chose. A derivative rule is then run once, on symbolic values, with those
forms held fixed: what it asks is planned by the same search, extraction and assembly,
and its scalar becomes a small program over the original input slots, which the backend
differentiates. So an adjoint solve reuses the factors, and nothing is ever differentiated
through a factorization or a loop. A candidate whose program would put a factorization
or an iteration downstream of a varied input is not admissible. A derivative rule
declared with `differentiates_forms=True` recomputes its forms from the
varied inputs, and a factorization is then admissible; an iteration never is.
Whether an argument of a sub-query varies is not tracked through the search; the check
of the assembled program catches a rule that would factor or iterate on one, and the
derivative is then refused rather than computed.
One scalar per root keeps an invalid contribution local to its query and to the columns
whose cotangents are not zero.
"""

from dataclasses import replace
from functools import cached_property, lru_cache, partial
from weakref import proxy

from .. import kernels
from ..algebra import TensorNetwork
from ..calculus.network import mask_rhs_columns, network_entries_pairing
from ..errors import Unsupported
from ..ir import Builder, Output, Program, Value, run
from ..ir.runtime import validate_execution
from ..ir.trace import project, variation
from ..operators import Operator
from ..rules import infer
from . import report
from .assemble import cast_precision, check_limits, components, working_arguments, working_results
from .diagnose import derivative_error, trial_program
from .differential import (
    Held,
    differentiable,
    finish_derivatives,
    linearize_nested,
    plan_asked,
    primal_query,
    rhs_entries,
    rhs_entry_variation,
    varied_query,
)
from .goals import make_query
from .semantics import derivative_semantics, second_order_refusal


def _fresh(value):
    if isinstance(value, tuple):
        return tuple(_fresh(v) for v in value)
    return Value(value.shape, value.dtype)


def _flat(values):
    return tuple(v for group in values for v in (group if isinstance(group, tuple) else (group,)))


class Reverse:
    """The lazily compiled scalar program of a plan's derivative rules, and its pullback.

    `backward(arrays, output, cotangent)` is the backend's `vjp` for the plan."""

    def __init__(self, assembled, backend, *, wrt=None, second=False, active_inputs=None):
        if second and wrt is not None:
            # `along` holds one direction per selected input. An input left out would
            # move along its own value instead of standing still.
            raise ValueError("second derivatives cover every input; wrt must be None")
        self.second = second
        self._activity = lru_cache(maxsize=16)(partial(Reverse, assembled, backend))
        self.boundary = assembled if assembled.working is not None else None
        assembled = assembled.working or assembled
        self.program = assembled.program
        self.graph = assembled.graph
        self.rules = self.graph.rules
        self.backend = backend
        self.count = len(self.graph.roots)
        # Pricing and execution are separate callers. A mixed sweep always varies
        # every differentiable input, even when first-order activity is known.
        selected = wrt if second or active_inputs is None else active_inputs
        self.floating = tuple(
            i
            for i, v in enumerate(self.program.inputs)
            if differentiable(v) and (selected is None or i in selected)
        )
        self.restricted = selected is not None
        self.saved = Held(assembled)
        self.assembled = assembled
        # Keep the bounded caches per plan without retaining their owner.
        self._partition = lru_cache(maxsize=16)(partial(type(self)._split_fixed, proxy(self)))
        self._directional_status = lru_cache(maxsize=16)(
            partial(type(self)._status_dependencies, proxy(self))
        )
        self._project = lru_cache(maxsize=16)(partial(type(self)._build_contributions, proxy(self)))

    def _checked(self, program, varied, permissions, rewrite):
        for result, (rule, recomputed) in zip(program.results, permissions, strict=True):
            part = project(program, (result,))
            _, forbidden = variation(
                part.body, varied, recomputed=tuple(map(rewrite.resolve, recomputed))
            )
            if forbidden:
                detail = f"varied inputs reach {', '.join(sorted(forbidden))} in {rule.name}"
                raise Unsupported(detail)
        validate_execution(
            program, self.graph.rules.bind(self.backend), mode=self.graph.rules.mode, symbolic=True
        )
        check_limits(self.graph, program)
        return program

    @property
    def scalar_program(self):
        return self._compiled[0]

    @property
    def rules_used(self):
        return self._compiled[1]

    @cached_property
    def _compiled(self):
        rules_used = {}
        return self._program_for((True,) * self.count, rules_used), rules_used

    @cached_property
    def semantics(self):
        """What the first derivative of each output computes."""
        return derivative_semantics(self.assembled)

    def estimated(self):
        """Whether an output with a floating value has a non-exact first derivative."""
        return any(
            not semantics.exact and any(map(differentiable, components(r.value)))
            for r, semantics in zip(self.program.results[: self.count], self.semantics)
        )

    def floating_outputs(self):
        """How many outputs have a floating value."""
        results = self.program.results[: self.count]
        return sum(any(map(differentiable, components(r.value))) for r in results)

    def second_order_refusal(self, seeded=None, cotangent=None):
        """Why the differentiated outputs have no second derivative, or None.

        `seeded` marks the differentiated outputs, or `cotangent` gives the plan's
        output cotangents, None for an output that is not differentiated. Without
        either, the differentiated outputs are unknown, and the refusal is returned only
        when it holds for any of them: when every output with a floating value has a
        non-exact first derivative.
        """
        if cotangent is not None:
            answers, _ = cotangent
            seeded = tuple(
                bar is not None and any(c is not None for c in components(bar[0]))
                for bar in answers
            )
        floating = tuple(
            any(map(differentiable, components(r.value)))
            for r in self.program.results[: self.count]
        )
        if seeded is None:
            if not any(floating) or any(
                f and s.exact for f, s in zip(floating, self.semantics, strict=True)
            ):
                return None
            seeded = floating
        labels = tuple(report.questions(self.graph))
        failed = [
            (semantics, labels[index][3])
            for index, semantics in enumerate(self.semantics)
            if seeded[index] and not semantics.exact
        ]
        return second_order_refusal(failed) if failed else None

    def _program_for(self, seeded, rules_used=None):
        # Refuse before any mixed rule runs, naming the estimator, and only for the
        # outputs whose cotangents are seeded, so an exact sibling stays differentiable.
        if self.second and (refusal := self.second_order_refusal(seeded)) is not None:
            raise refusal
        try:
            return self._compile(seeded, rules_used)
        except Unsupported as error:
            works = trial_program(self.graph, lambda a: Reverse(a, self.backend)._compile(seeded))
            raise derivative_error(self.graph, str(error), mode="reverse", works=works) from error

    def _compile(self, seeded, rules_used=None):
        original = self.program.inputs
        varied = tuple(_fresh(original[i]) for i in self.floating)
        held = tuple(_fresh(r.value) for r in self.program.results[self.count :])
        primals = tuple(_fresh(r.value) for r in self.program.results[: self.count])
        bars = tuple(_fresh(r.value) for r in self.program.results[: self.count])
        masks = tuple(Value(r.status.shape, bool) for r in self.program.results[: self.count])
        # A saved numerical form supplies solves, never its own variation.
        # Independent source directions enter the fixed prefix. The backend
        # transposes only the last group of slots, as in a first pullback.
        directions = tuple(map(_fresh, varied)) if self.second else ()
        along = (
            dict(zip((original[i] for i in self.floating), directions, strict=True))
            if self.second
            else {}
        )
        inputs = original + held + _flat(primals) + _flat(bars) + masks + directions + varied
        moving = {original[i]: point for i, point in zip(self.floating, varied, strict=True)}
        primal_slots = {point: v for v, point in moving.items()}
        builder = Builder(
            inputs,
            properties=lambda op: infer(op, self.rules),
            binding=self.graph.rules.bind(self.backend),
            default_dtype=self.graph.default_dtype,
            verify_residuals=self.graph.verify_residuals,
        )
        with builder:
            scalars = []
            permissions = []
            for index, ((goal, actuals), result, bar) in enumerate(
                zip(self.graph.roots, primals, bars, strict=True)
            ):
                if (
                    not seeded[index]
                    or not any(map(differentiable, components(result)))
                    or (self.restricted and not any(v in moving for v in actuals))
                ):
                    scalars.append(kernels.constant(value=0, dtype="real"))
                    permissions.append((None, ()))
                    continue
                applied, allowed = [], set()

                def leaf(goal, actuals, path, result, bar):
                    if self.restricted and not any(v in moving for v in actuals):
                        return kernels.constant(value=0, dtype="real")
                    query = primal_query(goal, actuals)
                    rule = self.saved.differential("pullback", query, index, path)
                    applied.append(rule)
                    variable = varied_query(goal, tuple(moving.get(v, v) for v in actuals))
                    variable = linearize_nested(variable, primal_slots, self.graph.rules)
                    direction = None
                    if self.second:
                        if rule.kind == "variation" or self.boundary is not None:
                            raise Unsupported(
                                f"second derivatives of a plan unavailable for {rule.name}"
                            )
                        direction = varied_query(goal, tuple(along.get(v, v) for v in actuals))
                        if isinstance(getattr(direction, "vector", None), Operator):
                            raise Unsupported("second derivatives require array right-hand sides")
                        if hasattr(direction, "vector"):
                            direction = replace(
                                direction, vector=kernels.where(masks[index], direction.vector, 0)
                            )
                    if rule.kind == "variation":
                        # The direction slots are independent variables here. Taking
                        # the gradient of this real scalar transposes the one linear map.
                        if hasattr(query, "vector"):

                            def masked(vector):
                                if isinstance(vector, Operator):
                                    return mask_rhs_columns(vector, masks[index])
                                return kernels.where(masks[index], vector, 0)

                            query = replace(query, vector=masked(query.vector))
                            variable = replace(variable, vector=masked(variable.vector))
                        change = self.saved.invoke(
                            rule,
                            query,
                            query,
                            (result, variable),
                            held,
                            index,
                            path,
                            rules_used=rules_used,
                        )
                        terms = [
                            kernels.real(kernels.sum(kernels.conj(c) * v))
                            for c, v in zip(components(bar), components(change), strict=True)
                            if differentiable(c)
                        ]
                        return sum(terms[1:], terms[0])
                    recomputed = ()
                    if rule.differentiates_forms and not self.second:
                        fixed = query
                        n = len(goal.operator.values)
                        args = (*[moving.get(v, v) for v in actuals[:n]], *actuals[n:])
                        result, recomputed = self.saved.recompute(builder, goal, args)
                    else:
                        fixed = query if rule.via else self.saved.query(query, held)
                    if hasattr(fixed, "vector") and not rule.structured_rhs:
                        rhs = mask_rhs_columns(fixed.vector, masks[index])
                        fixed = replace(
                            fixed, vector=kernels.where(masks[index], rhs_entries(rhs), 0)
                        )
                    pullback = self.saved.invoke(
                        rule,
                        query,
                        fixed,
                        (result, bar),
                        held,
                        index,
                        path,
                        rules_used=rules_used,
                        direction=direction,
                    )
                    terms = []
                    if pullback.scalar is not None and (
                        not self.restricted
                        or any(v in moving for v in actuals[: len(goal.operator.values)])
                    ):
                        terms.append(pullback.scalar(variable.operator))
                    for name, weight in pullback.arguments.items():
                        argument = getattr(variable, name)
                        if self.restricted and argument is getattr(query, name):
                            continue
                        if callable(weight):
                            terms.append(weight(argument))
                        elif isinstance(argument, TensorNetwork):
                            source = getattr(query, name)
                            fixed_source = self.saved._fixed_parts(source, held)
                            if name == "vector":
                                source = mask_rhs_columns(source, masks[index])
                                argument = mask_rhs_columns(argument, masks[index])
                            terms.append(
                                network_entries_pairing(source, weight, fixed=fixed_source)(
                                    argument
                                )
                            )
                        elif isinstance(argument, Operator) or differentiable(argument):
                            if isinstance(argument, Operator):
                                source = self.saved._fixed(getattr(query, name), held)
                                argument = rhs_entry_variation(source, argument)
                            if name == "vector":
                                argument = kernels.where(masks[index], argument, 0)
                            terms.append(kernels.real(kernels.sum(kernels.conj(weight) * argument)))
                    allowed.update(recomputed)
                    return (
                        sum(terms[1:], terms[0])
                        if terms
                        else kernels.constant(value=0, dtype="real")
                    )

                scalars.append(self.saved.expression(index, held, leaf, result, bar))
                permissions.append((applied[0] if applied else None, allowed))
        primals = self.program.results[: self.count]
        if not builder.holes:
            return self._checked(
                finish_derivatives(builder, scalars, primals), varied, permissions, builder.rewrite
            )
        output = Builder(
            inputs,
            binding=self.graph.rules.bind(self.backend),
            default_dtype=self.graph.default_dtype,
            verify_residuals=self.graph.verify_residuals,
        )
        with output:
            resolve = plan_asked(
                self.graph,
                builder,
                output,
                scalars,
                varied=varied,
                bound={v: v for v in inputs},
                held=self.saved.bindings(held),
            )
            results = tuple(resolve(value) for value in scalars)
            permissions = [(rule, {resolve(v) for v in accepted}) for rule, accepted in permissions]
            return self._checked(
                finish_derivatives(output, results, primals), varied, permissions, output.rewrite
            )

    @property
    def work(self):
        """Symbolic VJP estimate: fixed work once and differentiated regions at 3x.

        This uses the same arithmetic/storage convention as the directional
        kernel; backend AD fusion can reduce the actual work.
        """
        prelude, _, _ = self._partition((True,) * self.count)
        amount = sum((part.work for part, *_ in self._contributions), kernels.Work())
        return prelude.work + kernels.Work(
            3 * amount.flops, 2 * amount.stored_entries, 2 * amount.depth
        )

    def estimated_seconds(self, target):
        """Price the fixed prefix once and three traversals of each active region."""
        from ..ir.trace import target_time

        prefix, _, _ = self._partition((True,) * self.count)
        return target_time(target, prefix.body, prefix.work) + 3 * sum(
            target_time(target, part.body, part.work) for part, *_ in self._contributions
        )

    @property
    def _contributions(self):
        return self._project((True,) * self.count)

    def _status_dependencies(self, seeded):
        """Check whether transposing a mixed map would require a tangent as a predicate."""
        prefix, program, start = self._partition(seeded)
        directions = program.inputs[start - len(self.floating) : start]
        moving, _ = variation((*prefix.body, *program.body), directions)
        return tuple(result.status in moving for result in program.results)

    def _split_fixed(self, seeded):
        """Execute fixed contractions once, shared by every root's pullback."""
        program = self.scalar_program if all(seeded) else self._program_for(seeded)
        start = len(program.inputs) - len(self.floating)
        moving, _ = variation(program.body, program.inputs[start:])
        fixed = tuple(ins for ins in program.body if moving.isdisjoint(ins.outputs))
        values = tuple(v for ins in fixed for v in ins.outputs)
        # Projecting the residual program drops unused fixed outputs and guards.
        residual = Program(
            (*program.inputs, *values),
            tuple(ins for ins in program.body if not moving.isdisjoint(ins.outputs)),
            program.results,
        )
        needed = set()
        for result in residual.results:
            needed.update(project(residual, (result,)).inputs)
        kept = tuple(value for value in values if value in needed)
        # Status of a scalar may itself depend on varied data. Prelude outputs are
        # raw retained values; attach a constant OK status instead.
        builder = Builder(
            program.inputs[:start],
            binding=self.graph.rules.bind(self.backend),
            default_dtype=self.graph.default_dtype,
            verify_residuals=self.graph.verify_residuals,
        )
        with builder:
            status = kernels.constant(value=0, dtype="int32")
        prelude = Program(
            program.inputs[:start],
            (*builder.body, *fixed),
            tuple(Output(value, status) for value in kept),
        )
        residual = replace(residual, inputs=(*program.inputs, *kept))
        return prelude, residual, start

    def _build_contributions(self, seeded):
        _, program, start = self._partition(seeded)
        positions = {v: i for i, v in enumerate(program.inputs)}
        groups = []
        for (goal, actuals), scalar in zip(self.graph.roots, program.results, strict=True):
            part = project(program, (scalar,))
            indices = tuple(positions[v] for v in part.inputs)
            varied = {
                self.floating[i - start] for i in indices if start <= i < start + len(self.floating)
            }
            query = make_query(goal, actuals)
            vector = getattr(query, "vector", None)
            rhs = None
            if vector in self.program.inputs and vector not in goal.operator.values:
                rhs = self.program.inputs.index(vector)
            groups.append((part, indices, varied, rhs))
        return groups

    def mixed(self, arrays, output, cotangent, directions):
        if self.boundary is not None:
            raise Unsupported("second derivatives of a plan with precision conversion")
        return self._backward(
            arrays, output, cotangent, tuple(directions[i] for i in self.floating)
        )

    def backward(self, arrays, output, cotangent, active_inputs=None):
        # Each restricted view has its own bounded cache indexed by seeded outputs.
        if active_inputs is not None and not self.second:
            selected = tuple(i for i in self.floating if active_inputs[i])
            if selected != self.floating:
                return self._activity(active_inputs=selected).backward(arrays, output, cotangent)
        if self.boundary is None:
            return self._backward(arrays, output, cotangent)
        originals = self.boundary.program.inputs
        records, held = working_results(self.boundary, output)
        bars, _ = cotangent
        weights = []
        for (bar, status, diagnostics), root in zip(bars, self.program.results):
            parts = tuple(
                cast_precision(v, slot.dtype, self.backend.kernels)
                if v is not None and differentiable(slot)
                else None
                for v, slot in zip(components(bar), components(root.value), strict=True)
            )
            weights.append((parts if isinstance(bar, tuple) else parts[0], status, diagnostics))
        gradients = self._backward(
            working_arguments(self.boundary, arrays, self.backend),
            (records, held),
            (tuple(weights), (None,) * len(held)),
        )
        return tuple(
            cast_precision(g, slot.dtype, self.backend.kernels)
            if g is not None and differentiable(slot)
            else g
            for g, slot in zip(gradients, originals, strict=True)
        )

    def _backward(self, arrays, output, cotangent, directions=()):
        records, held = output
        bars, _ = cotangent
        table = self.backend.kernels
        where = table["where"]
        primals, weights, masks, active = [], [], [], []
        for (value, status, _), (bar, _, _), root in zip(
            records, bars, self.program.results[: self.count], strict=True
        ):
            parts = components(value)
            seeds = tuple(
                seed if differentiable(slot) else None
                for seed, slot in zip(components(bar), components(root.value), strict=True)
            )
            if all(seed is None for seed in seeds):
                primals.extend(parts)
                weights.extend(parts)
                masks.append(None)
                active.append(None)
                continue
            zero = True
            for seed in seeds:
                if seed is None:
                    continue
                inactive = table["eq"](seed, 0)
                axes = tuple(range(inactive.ndim - status.ndim))
                zero = zero & (table["all"](inactive, axis=axes) if axes else inactive)
            active.append(~zero)
            mask = ~zero & (status == 0)
            masks.append(mask)
            primals.extend(where(mask, v, 0) for v in parts)
            weights.extend(
                table["zeros"](shape=v.shape, dtype=v.dtype)
                if seed is None
                else where(mask, seed, 0)
                for v, seed in zip(parts, seeds, strict=True)
            )
        fixed = (*arrays, *held, *primals, *weights, *masks, *directions)
        totals = [None] * len(arrays)
        seeded = tuple(mask is not None for mask in active)
        prelude, _, _ = self._partition(seeded)
        shared = tuple(r.value for r in run(prelude, fixed, self.backend))
        points = tuple(arrays[i] for i in self.floating)
        groups = self._project(seeded)
        directional_status = self._directional_status(seeded) if directions else ()
        for i, (program, positions, depends, rhs) in enumerate(groups):
            if active[i] is None or (self.restricted and not depends):
                continue

            def scalar(varied):
                inputs = (*fixed, *varied, *shared)
                (result,) = run(program, tuple(inputs[p] for p in positions), self.backend)
                return result.value, result.status

            one = table["constant"](value=1, dtype=program.results[0].value.dtype)
            gradients, status = self.backend.vjp(scalar, points, one, has_aux=True)
            valid = (status == 0) & (records[i][1] == 0)
            failed = active[i] & ~valid
            for slot, (j, g) in enumerate(zip(self.floating, gradients, strict=True)):
                # An input no seeded scalar reads keeps a structural zero (None).
                if j not in depends or g is None:
                    continue
                seeded = active[i] if j == rhs else ~table["all"](~active[i])
                invalid = failed if j == rhs else ~table["all"](~failed)
                value = where(seeded, g, 0)
                if directions and getattr(records[i][0], "ndim", None) == 0:
                    contribution = self.backend.mixed_guard(
                        value,
                        directions[slot],
                        invalid,
                        directional_status=directional_status[i],
                    )
                else:
                    contribution = where(invalid, float("nan"), value)
                totals[j] = contribution if totals[j] is None else totals[j] + contribution
        return tuple(totals)
