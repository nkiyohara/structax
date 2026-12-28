"""Retain factorizations for explicit query services."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass, fields, replace
from inspect import signature
from typing import Any, Literal, Protocol, runtime_checkable

from .. import kernels
from ..backends import by_name, run_handle, snapshot
from ..errors import PlanningError, SearchBudgetExceeded
from ..ir import Region, Value, run
from ..ir.layout import bind_tree_occurrences
from ..ir.trace import project
from ..limits import Limits
from ..operators import Factored, Operator, index_statuses, operators_in
from ..planner.goals import Operand, operand
from ..planner.structure import (
    InputLayout,
    bind_inputs,
    input_slots,
    separate_inputs,
    strong_arrays,
)
from ..properties import positive_definite
from ..queries import Query, lstsq, sample, solve
from ..rules import Rules, forms, infer
from .defaults import default_rules
from .entry import _static_plan
from .recording import _inspection


def factor(
    a: Operator,
    /,
    *,
    for_queries: Callable[..., Query]
    | SupportsFactorQuery
    | Sequence[Callable[..., Query] | SupportsFactorQuery]
    | None = None,
    rules: Rules | None = None,
    limits: Limits | None = None,
) -> Factored:
    """`a`, factored for the kinds of query in `for_queries`, for these particular values.

    `for_queries` is a query function or a nonempty sequence of them, as in
    `stx.factor(K, for_queries=(stx.solve, stx.logdet))`. By default it retains factors for
    solves and, for a positive-definite operator, its covariance root when available.
    The result is an operator like any other: queries on it plan without refactoring,
    and it can appear in new expressions, so `F + stx.low_rank(U)` updates the
    factorization instead of repeating it.

    Factor retention has no right-hand side to verify. Residual verification belongs
    to the later solve that uses the retained factor.

    Mutable input arrays are snapshotted. Each query can read the forms it asked
    for, including forms of intermediate operators. A query factory may take just
    the operator, or the operator and a domain-sized right-hand side. Use
    ``QueryFactory`` for custom codomain or key arguments; built-in ``lstsq``
    and ``sample`` have explicit adapters. Factory errors are propagated unchanged.

    `F.status` is not `OK` when a factor broke
    down or a promise was refuted, and every later answer inherits it; solves on `F`
    still measure their backward error against `a` as written.

    Examples:
        >>> K = stx.dense(np.array([[4.0, 2.0], [2.0, 2.0]]), stx.positive_definite)
        >>> F = stx.factor(K, for_queries=(stx.solve, stx.logdet))
        >>> print(stx.compute(stx.solve(F, np.array([6.0, 4.0]))))
        [1. 1.]
        >>> print(round(float(stx.compute(stx.logdet(F))), 4))
        1.3863
    """
    # The compiler reads this policy as PyTree context before planning.
    if isinstance(for_queries, Sequence) and not callable(for_queries):
        for_queries = tuple(for_queries)
    return run_handle(_factor, (a, limits), (for_queries, rules))


def _factor(a, limits, for_queries, rules):
    rules = default_rules if rules is None else rules
    limits = Limits() if limits is None else limits
    if not isinstance(a, Operator):
        raise TypeError(
            f"Expected an operator, got {type(a).__name__}. Wrap arrays with stx.dense(...)."
        )
    functions: tuple[Callable[..., Query] | SupportsFactorQuery, ...]
    if for_queries is None:
        functions = (solve, sample) if positive_definite in infer(a, rules) else (solve,)
    else:
        functions = (
            (for_queries,)
            if callable(for_queries) or isinstance(for_queries, SupportsFactorQuery)
            else tuple(for_queries)
        )
    if not functions:
        raise ValueError("factor needs at least one query function in for_queries")
    structure, inputs = separate_inputs(a)
    backend = by_name(structure.backend)
    symbols = tuple(
        Value(tuple(map(kernels.Poly.constant, s.shape)), s.dtype) for s in input_slots(structure)
    )
    source = bind_inputs(structure, symbols)
    dtype = kernels.resolve_dtype(a.dtype or "real", (), backend.default_dtype)
    key = Value(tuple(map(kernels.Poly.constant, backend.key_shape)), "key")
    queries = tuple(_factor_query(function, source, dtype, key) for function in functions)
    question, actuals = separate_inputs(queries, backend=structure.backend)
    try:
        planned = _static_plan(question, rules, limits, False)
    except PlanningError as error:
        # A structured solve may exist without a covariance root.
        if (
            functions != (solve, sample)
            or for_queries is not None
            or isinstance(error, SearchBudgetExceeded)
            or "exceeded" in error.details()
        ):
            raise
        return _factor(a, limits, solve, rules)
    # Factor and verify the same values even if the caller later mutates its array.
    arrays = tuple(map(snapshot, strong_arrays(inputs, backend, structure)))
    a = bind_inputs(structure, arrays)
    planned_queries = bind_inputs(question, planned._assembled.graph.inputs)
    supplied_queries = bind_inputs(question, actuals)
    slots = bind_tree_occurrences(planned_queries, supplied_queries)
    remap = {id(value): slot for slot, value in slots.items()}
    source = bind_inputs(structure, tuple(remap.get(id(v), v) for v in symbols))
    bindings = bind_tree_occurrences(source, a)
    chosen: dict[Operand, tuple[InputLayout, tuple[int, ...]]] = {}
    for goal, form in reversed(planned._assembled.forms.items()):
        chosen.setdefault(goal.operators, form)
    if for_queries is None:
        for goal, form in planned._assembled.forms.items():
            if (
                goal.shape == forms.sqrt_factor
                and forms.solvable.parts(
                    bind_inputs(form[0], tuple(planned._program.results[i].value for i in form[1]))
                )
                is not None
            ):
                chosen[goal.operators] = form

    positions: dict[int, Value] = {}
    retained = set()

    def keep(form):
        template, indices = form
        return bind_inputs(
            template,
            tuple(positions.setdefault(i, planned._program.results[i].value) for i in indices),
        )

    def retain(node):
        if isinstance(node, Operator):
            # A diagonal is already a solve representation. Replacing it with
            # its sampling root product can lose the diagonal and positive
            # definite structure needed by surrounding low-rank updates.
            # Requested root arrays remain available in the additional forms.
            if forms.diagonal.parts(node) is not None:
                return node
            subject = operand(node, backend.name)
            saved = chosen.get(subject)
            if saved is not None:
                retained.add((subject, saved))
                return keep(saved)
            updates = {}
            for item in fields(node):
                if not item.metadata.get("static"):
                    child = getattr(node, item.name)
                    kept = retain(child)
                    if kept is not child:
                        updates[item.name] = kept
            return replace(node, **updates) if updates else node
        if isinstance(node, tuple):
            kept = tuple(map(retain, node))
            return node if all(x is y for x, y in zip(node, kept, strict=True)) else kept
        return node

    saved = retain(source)
    # Other uses may require a different form of this operand, or of an operand
    # introduced by a rule, such as the small system in the determinant lemma.
    extra = tuple(
        (goal.operators.read(), keep(form))
        for goal, form in planned._assembled.forms.items()
        if goal in planned._assembled.requested_forms
        and (goal.operators, form) not in retained
        and all(v in bindings for v in goal.operators.values)
    )
    records = planned._program.results
    form_records = tuple(records[i] for i in positions)
    form_program = project(planned._program, form_records) if form_records else None
    if form_program is not None and _verifications(form_program.body) >= _verifications(
        planned._program.body
    ):
        program = form_program
        status_count = 0
    else:
        statuses = tuple(
            replace(result, value=result.status, diagnostics=())
            for result in records[: len(queries)]
        )
        program = project(planned._program, (*statuses, *form_records))
        status_count = len(queries)
    if (inspection := _inspection.get()) is not None:
        supplied = bind_tree_occurrences(source, bind_inputs(structure, inputs))
        inspection._record(planned, tuple(supplied.get(v) for v in planned._program.inputs))
    like = arrays[0] if arrays else None
    for v in program.inputs:
        if v not in bindings:
            bindings[v] = backend.kernels["zeros"](
                shape=v.shape, dtype=backend.key_dtype if v.dtype == "key" else v.dtype, like=like
            )
    results = run(program, tuple(bindings[v] for v in program.inputs), backend)
    bindings.update(
        (v, r.value) for v, r in zip(positions.values(), results[status_count:], strict=True)
    )
    template, leaves = separate_inputs((saved, extra), backend=backend.name)
    form, extra = bind_inputs(template, tuple(bindings[v] for v in leaves))
    if saved is source:
        form = a

    status = kernels.max(results[0].status) if results[0].status.ndim else results[0].status
    for r in results[1:]:
        status = kernels.maximum(status, kernels.max(r.status) if r.status.ndim else r.status)
    # The retained forms need not read an operator that a simplification removed.
    stored = (code for part in operators_in(a) for code in part.stored_statuses)
    for code in (*stored, *index_statuses(a)):
        status = kernels.maximum(status, kernels.max(code) if code.ndim else code)
    return Factored(
        a, form, status, planned.verified, planned.relied_on, extra, properties=a.properties
    )


def _verifications(body):
    found = set()
    for ins in body:
        if ins.op == "verify":
            found.add(ins)
        for item in ins.inputs:
            if isinstance(item, Region):
                found.update(_verifications(item.body))
    return found


@runtime_checkable
class SupportsFactorQuery(Protocol):
    """Adapt a custom service to symbolic domain/codomain inputs exactly once."""

    def factor_query(self, operator: Operator, *, dtype: Any, key: Value) -> Query: ...


@dataclass(frozen=True)
class QueryFactory:
    """Select an explicit argument space for a custom factor query factory.

    ``argument`` is ``"operator"``, ``"input_vector"``, ``"output_vector"`` or ``"key"``.
    For example, ``QueryFactory(lambda a, b: lstsq(a, b), "output_vector")``.
    """

    function: Callable[..., Query]
    argument: Literal["operator", "input_vector", "output_vector", "key"] = "operator"

    def __post_init__(self):
        if self.argument not in ("operator", "input_vector", "output_vector", "key"):
            raise ValueError("unknown query-factory argument space")
        if not callable(self.function):
            raise TypeError("query factory must be callable")

    def factor_query(self, operator: Operator, *, dtype: Any, key: Value) -> Query:
        if self.argument == "operator":
            return self.function(operator)
        if self.argument == "key":
            return self.function(operator, key)
        axis = 1 if self.argument == "input_vector" else 0
        return self.function(operator, Value((kernels.Poly.constant(operator.shape[axis]),), dtype))


def _factor_query(function, source, dtype, key):
    if isinstance(function, SupportsFactorQuery):
        return function.factor_query(source, dtype=dtype, key=key)
    if function is sample:
        return function(source, key)
    if function is lstsq:
        return function(source, Value((source.shape[0],), dtype))
    parameters = signature(function)
    try:
        parameters.bind(source)
    except TypeError:
        vector = Value((source.shape[1],), dtype)
        parameters.bind(source, vector)
        return function(source, vector)
    return function(source)


__all__ = ["factor", "SupportsFactorQuery", "QueryFactory"]
