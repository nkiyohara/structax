"""Trace selected rules and distinguish exact contracts from numerical specifications."""

from ...errors import Unsupported
from ...planner.differential import primal_query
from ...rules.core import Rule
from ._citations import supports_differential
from ._manifest import CertificateStep


def _numerical(rule: Rule) -> bool:
    """Compose the local contract with every producer, including nested fusions."""
    return (
        rule.guarantee in ("numerical", "stochastic")
        or rule.kind == "preconditioner"
        or any(_numerical(producer) for producer in rule.producers)
    )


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
    kind = "tangent" if mode == "forward" else "pullback"
    query = primal_query(goal, arguments)
    path: tuple[Rule, ...] = ()
    while query is not None:
        rule = derivative.saved.differential(kind, query, index, path)
        if _numerical(rule):
            raise Unsupported(f"{rule.name} has a numerical specification")
        if rule.proof not in declared:
            raise Unsupported(f"no exact {mode} theorem for {rule.name}")
        if not supports_differential(rule, rule.proof):
            raise Unsupported(f"unverified {mode} citation {rule.proof} for {rule.name}")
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
