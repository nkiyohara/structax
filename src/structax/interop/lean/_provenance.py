"""Trace selected rules and distinguish exact contracts from numerical specifications."""

from ...calculus import derivatives, tangents
from ...errors import Unsupported
from ...families.block_banded.rules import solve_cyclic_reduction
from ...functions import probing
from ...functions.compatible import iterative_kernel_solve
from ...functions.matrix_functions.taylor import phi_action_pullback, phi_action_tangent
from ...generic import randnla, shifted_spectral
from ...methods import Method
from ...planner.differential import primal_query
from ...preconditioning import adi_pullback
from ...rules.core import Rule
from ._manifest import CertificateStep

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
    if rule.kind == "preconditioner" or rule in _NUMERICAL_RULES:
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


def _certificate_steps(assembled, root):
    steps, seen = [], set()
    candidates = []
    pending = [root]
    while pending:
        goal = pending.pop()
        if goal in seen:
            continue
        seen.add(goal)
        candidate = assembled.choice[goal]
        candidates.append(candidate)
        pending.extend(reversed(candidate.needs))
        for rewrite in candidate.rewrites:
            steps.append(CertificateStep(rewrite.rule, rewrite))
        if candidate.rule is not None:
            steps.append(CertificateStep(candidate.rule))
    return tuple(steps), tuple(candidates)


def _derivative_steps(plan, index, goal, arguments, mode, declared):
    derivative = plan._forward if mode == "forward" else plan._reverse
    kind = "tangent" if mode == "forward" else "derivative"
    query = primal_query(goal, arguments)
    path: tuple[Rule, ...] = ()
    while query is not None:
        rule = derivative.saved.differential(kind, query, index, path)
        if rule.proof not in declared:
            raise Unsupported(f"no exact {mode} theorem for {rule.name}")
        if _numerical(rule):
            raise Unsupported(f"{rule.name} has a numerical specification")
        yield CertificateStep(rule, derivative=mode)
        path += (rule,)
        query = rule.via(query) if rule.via is not None else None


def _certificate_provenance(steps, numerical=()):
    return "".join(
        f"\n-- Selected {' '.join(step.rule.name.splitlines())}"
        + (" (numerical specification)" if step.rule in numerical else f" ({step.rule.proof})")
        + (" in reverse" if step.rewrite is not None and step.rewrite.backwards else "")
        + "\n"
        for step in steps
    )
