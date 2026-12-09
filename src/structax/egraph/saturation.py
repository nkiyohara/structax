"""Bounded equality saturation of a typed e-graph."""

from dataclasses import dataclass

from .graph import NodeLimit


@dataclass(frozen=True)
class Saturation:
    iterations: int
    reason: str


def saturate(egraph, rewrites, *, max_iterations=16, max_nodes=2000):
    if min(max_nodes, max_iterations) < 0:
        raise ValueError("negative saturation limit")
    egraph.rebuild()
    previous = egraph.node_limit
    egraph.node_limit = max_nodes if previous is None else min(previous, max_nodes)
    try:
        for count in range(1, max_iterations + 1):
            revision = egraph.revision
            snapshot = [
                (i, n) for i, c in egraph.classes.items() for n in sorted(c.nodes, key=repr)
            ]
            try:
                for i, n in snapshot:
                    for rule in rewrites:
                        egraph.active_rewrite = (rule, n)
                        egraph.active_requirements.clear()
                        rule.body(egraph, egraph.find(i), n)
            except NodeLimit:
                egraph.rebuild()
                return Saturation(count, "max_nodes")
            egraph.rebuild()
            if revision == egraph.revision:
                return Saturation(count, "fixed_point")
        return Saturation(max_iterations, "max_iterations")
    finally:
        egraph.active_rewrite = None
        egraph.active_requirements.clear()
        egraph.node_limit = previous
