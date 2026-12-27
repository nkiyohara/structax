"""Compiling the tangent of a plan: forward mode, the mirror of `pullback`.

A tangent rule is run once, on symbolic values, with the forms of the forward plan held
fixed, like a derivative rule. Each `d(f)` it calls becomes a `directional` instruction
whose region is the program of `f` over the varied inputs; what the rule does after
that is planned by the same search, extraction and assembly as any query. So the
tangent of a solve reuses the plan's factors, or runs the same named iteration on the
new right-hand side, and the backend differentiates only the regions of `directional`.

Rules for multilinear maps can use `d.direction(value)` to read the tangent of a
primal input directly. They use those directions to build ordinary queries for
the terms of the product rule.

A region of `directional` that would factor or iterate on a varied input is not
admissible, and the tangent is then refused, as for a derivative. A tangent rule
with `differentiates_forms=True` recomputes the requested form from the varied inputs.

The tangent program is compiled the first time forward mode reaches it, so a plan
whose queries have derivative rules and no tangent rules still differentiates in
reverse mode.
"""

from dataclasses import replace
from functools import cached_property, lru_cache, partial

from .. import kernels
from ..algebra import TensorNetwork
from ..calculus.derivatives import has_nested_action
from ..calculus.network import network_entries_tangent
from ..errors import Unsupported
from ..ir import Builder, Value, guard, run
from ..ir.runtime import validate_execution
from ..ir.trace import current, live, variation
from ..operators import Operator
from ..queries import dense_entries
from ..rules import infer
from ..rules.forwarding import as_original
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
from .goals import answer_call, make_query, operand


def _fresh(value):
    return Value(value.shape, value.dtype)


class _InputDifferential:
    """A directional derivative with access to the individual input directions."""

    def __init__(self, differentiate, directions, fixed):
        self._differentiate = differentiate
        self._directions = directions
        self.fixed = fixed

    def __call__(self, function, *, at=None):
        """Differentiate on the root query or on a subquery of its primal inputs."""
        return self._differentiate(function, at)

    def direction(self, value):
        """Return the direction of a primal input, or None if the input is fixed."""
        return self._directions.get(value)


class Forward:
    """The lazily compiled tangent program of an assembled plan.

    `tangent(arguments, tangents, result)` is the backend's `jvp` for the plan: it
    takes the plan's input arrays, their tangents and the forward result, and returns
    the tangent of each answer's value. Statuses, keys and indices have no tangent.
    """

    def __init__(self, assembled, backend, *, selected=None):
        self._activity = lru_cache(maxsize=16)(partial(Forward, assembled, backend))
        self.selected = selected
        self.boundary = assembled if assembled.working is not None else None
        assembled = assembled.working or assembled
        self.assembled = assembled
        self.graph = assembled.graph
        self.saved = Held(assembled)
        self.backend = backend
        self.floating = tuple(
            i
            for i, v in enumerate(assembled.program.inputs)
            if differentiable(v) and (selected is None or i in selected)
        )

    def _builder(self, inputs):
        return Builder(
            inputs,
            properties=lambda op: infer(op, self.graph.rules),
            binding=self.graph.rules.bind(self.backend),
            symbolic=True,
            default_dtype=self.graph.default_dtype,
            verify_residuals=self.graph.verify_residuals,
        )

    def _differential(self, goal, actuals, rule, directions, held):
        def d(function, at):
            subject, slots = (
                (goal, actuals) if at is None else answer_call(at, self.graph.structure.backend)
            )
            points = tuple(dict.fromkeys(v for v in slots if v in directions))
            tangents = tuple(directions[v] for v in points)
            original = make_query(subject, slots)
            fixed_vector = getattr(original, "vector", None)
            vector = None
            wire_rhs = isinstance(fixed_vector, TensorNetwork)
            if wire_rhs or isinstance(fixed_vector, Operator) and has_nested_action(fixed_vector):
                vector = rhs_entries(fixed_vector)
                if differentiable(vector):
                    # The coefficient variation needs the primal RHS entries.
                    tangent = (
                        network_entries_tangent(fixed_vector, vector, differential, rhs=True)
                        if wire_rhs
                        else d(
                            lambda q: rhs_entry_variation(
                                differential.fixed(fixed_vector), q.operator
                            ),
                            dense_entries(fixed_vector),
                        )
                    )
                    points = (*points, vector)
                    tangents = (*tangents, tangent)

            def region(*params):
                target = current()
                moving = dict(zip(points, params, strict=True))
                args = tuple(moving.get(v, v) for v in slots)
                trace = self._builder(params)
                with trace:
                    query = varied_query(subject, args)
                    query = linearize_nested(
                        query, dict(zip(params, points, strict=True)), self.graph.rules
                    )
                    if vector is not None:
                        query = replace(query, vector=moving.get(vector, vector))
                    elif isinstance(fixed_vector, Operator):
                        query = replace(query, vector=rhs_entries(query.vector))
                    expression = function(query)
                bound, recomputed, holes = {}, set(), []
                for hole in trace.holes:
                    q, out, _, _ = hole
                    if rule.differentiates_forms and operand(
                        q, self.graph.structure.backend
                    ) == operand(query, self.graph.structure.backend):
                        result, allowed = self.saved.recompute(target, subject, args)
                        bound.update(zip(components(out), components(result), strict=True))
                        recomputed.update(allowed)
                    else:
                        holes.append(hole)
                resolve = plan_asked(
                    self.graph,
                    trace,
                    target,
                    (expression,),
                    varied=params,
                    bound=bound,
                    holes=holes,
                    held=self.saved.bindings(held) if not rule.differentiates_forms else (),
                )
                value = resolve(expression)
                body, _ = live(target.body, (value, *value.guards))
                _, forbidden = variation(body, params, recomputed=recomputed)
                if forbidden:
                    raise Unsupported(
                        f"varied inputs reach {', '.join(sorted(forbidden))} in {rule.name}"
                    )
                return value

            if points:
                return kernels.directional(region, points, tangents)
            value = region()
            return guard(kernels.zeros(value.shape, dtype=value.dtype), *value.guards)

        differential = _InputDifferential(d, directions, lambda a: self.saved._fixed(a, held))
        return differential

    @property
    def program(self):
        return self._compiled[0]

    @property
    def rules_used(self):
        return self._compiled[1]

    @cached_property
    def _compiled(self):
        """The tangent program over the inputs, the held forms, the primal answers and
        the input tangents. Refused with the reason when a query has no tangent rule or
        a region of `directional` is not admissible."""
        works = trial_program(
            self.graph, lambda a: Forward(a, self.backend, selected=self.selected)._compile()
        )
        rules_used = {}
        return self._compile(works, rules_used), rules_used

    def _compile(self, works=None, rules_used=None):
        primal = self.assembled.program
        n = len(self.graph.roots)
        held = tuple(_fresh(r.value) for r in primal.results[n:])
        answers = tuple(tuple(_fresh(v) for v in components(r.value)) for r in primal.results[:n])
        directions = {primal.inputs[i]: _fresh(primal.inputs[i]) for i in self.floating}
        inputs = (*primal.inputs, *held, *(v for a in answers for v in a), *directions.values())
        trace = self._builder(inputs)
        roots = []
        with trace:
            for index, ((goal, actuals), parts) in enumerate(
                zip(self.graph.roots, answers, strict=True)
            ):
                multiple = isinstance(primal.results[index].value, tuple)
                if not any(map(differentiable, parts)) or (
                    self.selected is not None and not any(v in directions for v in actuals)
                ):
                    zeros = tuple(kernels.zeros(v.shape, dtype=v.dtype) for v in parts)
                    roots.append(zeros if multiple else zeros[0])
                    continue

                def leaf(goal, actuals, path, value, seed):
                    if self.selected is not None and not any(v in directions for v in actuals):
                        return kernels.constant(value=0, dtype="real")
                    query = primal_query(goal, actuals)
                    rule = self.saved.differential("tangent", query, index, path)
                    fixed = (
                        self.saved.query(query, held)
                        if not rule.differentiates_forms and not rule.via
                        else query
                    )
                    if isinstance(getattr(fixed, "vector", None), Operator) and (
                        not isinstance(query.operator, TensorNetwork) or query.method is not None
                    ):
                        fixed = replace(fixed, vector=rhs_entries(fixed.vector))
                    d = self._differential(goal, actuals, rule, directions, held)
                    try:
                        if rule.kind == "variation":
                            # A variation consumes directions directly, including
                            # explicit zero directions for inactive floating slots.
                            delta = varied_query(
                                goal,
                                tuple(
                                    directions[v]
                                    if v in directions
                                    else kernels.zeros(v.shape, dtype=v.dtype)
                                    if differentiable(v)
                                    else v
                                    for v in actuals
                                ),
                            )
                            result = self.saved.invoke(
                                rule,
                                query,
                                query,
                                (value, delta),
                                held,
                                index,
                                path,
                                rules_used=rules_used,
                            )
                        else:
                            result = self.saved.invoke(
                                rule,
                                query,
                                fixed,
                                (value, d),
                                held,
                                index,
                                path,
                                rules_used=rules_used,
                            )
                    except Unsupported as error:
                        raise derivative_error(
                            self.graph, str(error), mode="forward", root=index, works=works
                        ) from error
                    return result

                value = parts if multiple else parts[0]
                result = self.saved.expression(index, held, leaf, value)
                tangents = tuple(
                    as_original(dx, x.dtype)
                    if differentiable(x)
                    else kernels.zeros(x.shape, dtype=x.dtype)
                    for x, dx in zip(parts, components(result), strict=True)
                )
                roots.append(tangents if multiple else tangents[0])
        if trace.holes:
            target = self._builder(inputs)
            with target:
                try:
                    resolve = plan_asked(
                        self.graph,
                        trace,
                        target,
                        tuple(v for r in roots for v in components(r)),
                        held=self.saved.bindings(held),
                    )
                except Unsupported as error:
                    raise derivative_error(
                        self.graph, str(error), mode="forward", works=works
                    ) from error
                roots = [
                    tuple(resolve(v) for v in root) if isinstance(root, tuple) else resolve(root)
                    for root in roots
                ]
                program = finish_derivatives(target, roots, primal.results[:n])
        else:
            with trace:
                program = finish_derivatives(trace, roots, primal.results[:n])
        validate_execution(
            program, self.graph.rules.bind(self.backend), mode=self.graph.rules.mode, symbolic=True
        )
        check_limits(self.graph, program, answers=program.results)
        return program

    def tangent(self, arguments, tangents, result, active_inputs=None):
        if active_inputs is not None:
            selected = tuple(i for i in self.floating if active_inputs[i])
            if selected != self.floating:
                return self._activity(selected=selected).tangent(arguments, tangents, result)
        if self.boundary is None:
            return self._tangent(arguments, tangents, result)
        records, _ = self._tangent(
            working_arguments(self.boundary, arguments, self.backend),
            working_arguments(self.boundary, tangents, self.backend),
            working_results(self.boundary, result),
        )
        answers = []
        for (value, status, diagnostics), root in zip(records, self.boundary.program.results):
            parts = tuple(
                cast_precision(v, slot.dtype, self.backend.kernels) if v is not None else None
                for v, slot in zip(components(value), components(root.value), strict=True)
            )
            answers.append((parts if isinstance(value, tuple) else parts[0], status, diagnostics))
        return tuple(answers), (None,) * len(result[1])

    def _tangent(self, arguments, tangents, result):
        records, held = result
        table = self.backend.kernels
        # A failing RHS column is masked again at the output. Give its primal
        # answer a finite placeholder so contractions can still use good columns.
        primals = tuple(
            table["where"](status == 0, v, 0) if status.ndim else v
            for value, status, _ in records
            for v in components(value)
        )
        arrays = (*arguments, *held, *primals, *(tangents[i] for i in self.floating))
        answers = []
        for tangent, (_, status, diagnostics), answer, (_, actuals) in zip(
            run(self.program, arrays, self.backend),
            records,
            self.program.results,
            self.graph.roots,
            strict=True,
        ):
            valid = (status == 0) & (tangent.status == 0)
            if self.selected is not None and not any(
                self.assembled.program.inputs[i] in actuals for i in self.floating
            ):
                valid = tangent.status == 0
            parts = tuple(
                table["where"](valid, v, float("nan")) if differentiable(slot) else None
                for v, slot in zip(components(tangent.value), components(answer.value), strict=True)
            )
            value = parts if isinstance(tangent.value, tuple) else parts[0]
            answers.append((value, None, (None,) * len(diagnostics)))
        return tuple(answers), (None,) * len(held)
