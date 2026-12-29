"""Mandatory original-system actions and optional norm helpers for residual checks."""

from dataclasses import replace
from typing import Literal

from .. import operators
from ..algebra import TensorNetwork
from ..backends.table import CapabilityRefusal
from ..errors import PlanningError, SearchBudgetExceeded
from ..ir import Value
from ..ir.trace import current
from ..operators import Operator
from ..queries import Apply, LeastSquares, Norm, action_shape
from .extract import assemble_feasible, choice_score, extract
from .goals import Answer, answer_call, make_query
from .internal_queries import ResidualAction, RightHandSideEntries


def _norm_trial(engine, graph, index, query):
    goal, _ = answer_call(query, engine.backend)
    branch = engine._branch()
    try:
        with branch.builder(branch.inputs):
            if not branch.expand(goal):
                return None
        trial = branch.state.publish(graph)
        if not trial.complete:
            return None
        # None designates the norm shared by the forward and adjoint checks.
        trial = replace(trial, residuals={**graph.residuals, (index, None): goal})
        choice = extract(trial)
        limits = graph.limits
        if any(
            cap is not None
            for cap in (limits.max_flops, limits.max_stored_entries, limits.max_column_loops)
        ):
            assemble_feasible(trial, choice)
    except PlanningError:
        # A helper may exceed the search or the combined execution budget.
        return None
    score = choice_score(trial, choice)
    return None if score is None else (branch.state, trial, score)


def coefficient_norms(engine, graph):
    """Try norm helpers only after all mandatory expansion and fusion is complete."""
    for index, (root, values) in enumerate(graph.roots):
        if root.query not in (Apply, LeastSquares):
            continue
        query = make_query(root, values)
        if isinstance(query, LeastSquares):
            if query.rtol is not None:
                continue
            coefficient = query.operator
        else:
            coefficient = operators.coefficient(query.operator)
        if coefficient is None:
            continue
        refused = False
        try:
            if coefficient.norm_bound() is not None:
                continue
        except CapabilityRefusal:
            # The target cannot execute the static bound. The helper below
            # competes under the same capability filter, and assembly uses it.
            refused = True
        helper = _norm_trial(engine, graph, index, Norm(operator=coefficient))
        if root.query is Apply and not refused:
            # Assembly divides by √rank_bound. A Frobenius lower bound is
            # conservative here, but cannot replace a least-squares norm.
            # Compare complete DAGs so forward eigen and square-root forms
            # are charged once, including any use by original_action.
            lower = _norm_trial(engine, graph, index, Norm(operator=coefficient, ord="fro_lower"))
            if lower is not None and (helper is None or lower[2] < helper[2]):
                helper = lower
        if helper is not None:
            accepted, graph, _ = helper
            engine.commit(accepted)
    return graph


def actions(engine, roots):
    """Plan missing component actions in the same graph as the checked solve."""
    checks: dict[tuple[int, bool | None | Literal["rhs"]], Answer] = {}
    for index, (root, values) in enumerate(roots):
        if root.query not in (Apply, LeastSquares) or not engine.state.candidates.get(root):
            continue
        query = make_query(root, values)
        lsq = isinstance(query, LeastSquares)
        a = query.operator if lsq else operators.coefficient(query.operator)
        if a is None:
            continue
        if isinstance(query.vector, Operator):
            goal, _ = answer_call(RightHandSideEntries(operator=query.vector), engine.backend)
            if not engine.expand(goal):
                if not engine.state.complete:
                    raise SearchBudgetExceeded(
                        "plan",
                        "residual verification",
                        ("search budget exhausted",),
                        ("increase Limits.search_budget",),
                    )
                raise PlanningError(
                    "solve(K, b)",
                    "b",
                    ("cannot contract the original right-hand side for the backward error",),
                    ("increase Limits.max_dense_entries or pass verify_residuals=False",),
                )
            checks[index, "rhs"] = goal
        if not any(
            (type(part).matvec is Operator.matvec and not part.composite_action)
            or isinstance(part, TensorNetwork)
            for part in operators.operators_in(a)
        ):
            continue
        dtype = current().descriptions(query)[0][1]
        columns = (
            action_shape(query.operator, query.vector)[1] if not lsq else query.vector.shape[1:]
        )
        for adjoint in (False, True) if lsq and query.rtol is None else (False,):
            coeff = a.H if adjoint else a
            rhs = Value((coeff.shape[1], *columns), dtype)
            goal, _ = answer_call(ResidualAction(operator=coeff, vector=rhs), engine.backend)
            if not engine.expand(goal):
                if not engine.state.complete:
                    raise SearchBudgetExceeded(
                        "plan",
                        "residual verification",
                        ("search budget exhausted",),
                        ("increase Limits.search_budget",),
                    )
                raise PlanningError(
                    "lstsq(K, b)" if lsq else "solve(K, b)",
                    "K",
                    ("cannot independently apply the original coefficient for the backward error",),
                    ("provide a coefficient with a direct action, or pass verify_residuals=False",),
                )
            checks[index, adjoint] = goal
    return checks
