"""Offer grouped operations on eligible call sites, preserving independent statuses."""

from ..errors import SearchBudgetExceeded
from .fusion import bind_projections, delegated_calls
from .goals import Answer, operand
from .internal_queries import JointQuery


def fuse(engine, graph, premises):
    rules = engine.rules.fusion_rules
    if not rules:
        return graph

    def identify(tree):
        return operand(tree, engine.backend)

    projections = {}
    seen = set()
    proposals = 0
    inputs = set(graph.inputs)
    with engine.builder(engine.inputs):
        calls, sites_at_roots = delegated_calls(graph, rules)
        for rule in rules:
            eligible = {id(call.query): call for call in calls if call.producers(rule)}
            if len(eligible) < 2:
                continue
            queries = tuple(call.query for call in eligible.values())
            for operator, group in engine._fusion_options(rule, queries, identify):
                proposals += 1
                if proposals > engine.limits.search_budget:
                    raise SearchBudgetExceeded(
                        "plan",
                        rule.name,
                        ("fusion group budget exhausted",),
                        ("increase Limits.search_budget",),
                    )
                members = tuple(map(id, group))
                distinct = set(members)
                if len(group) < 2 or len(distinct) != len(group) or not distinct <= eligible.keys():
                    raise ValueError(f"{rule.name}: expected a group of distinct eligible queries")
                subject = identify(operator)
                if not inputs.issuperset(subject.values) or any(
                    p not in engine.properties(a) for a, p in premises(rule, operator)
                ):
                    continue
                sites = tuple(eligible[q] for q in members)
                key = rule, subject, sites
                if key in seen:
                    continue
                seen.add(key)
                shared = Answer(JointQuery, subject, None, (), variant=len(seen))
                alternative = engine._fusion_trial(sites, rule, shared)
                if alternative is None:
                    continue
                joint, options = alternative
                engine.state.candidates[shared] = (joint,)
                for site, option in zip(sites, options, strict=True):
                    projections.setdefault(site, []).append(option)
    if not projections:
        return graph
    return bind_projections(engine.state.publish(graph), sites_at_roots, projections)
