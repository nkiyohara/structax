"""Initialize structural equality classes and explicit readout allowances."""

from math import prod

from ..operators import operators_in
from ..queries import DenseEntries, TensorEntries
from .goals import operand


def readout_allowance(query, limits):
    """Additional space reserved for this requested operand only."""
    if limits.max_dense_entries is None and isinstance(query, (DenseEntries, TensorEntries)):
        return min(prod(map(int, query.operator.shape)), 1_000_000)
    return 0


def saturate(engine, queries, split_guards):
    limits, rules = engine.limits, engine.rules
    for op in operators_in(queries, nested=False):
        engine.state.egraph.add(op)
    # Answer expansion separates guards from the operators matched by reductions.
    for query in queries:
        unguarded, statuses = split_guards(query)
        if statuses:
            engine.state.egraph.add(unguarded.operator)
        if allowance := readout_allowance(query, limits):
            for op in (query.operator, unguarded.operator):
                engine.state.readout_limits[operand(op, engine.backend)] = allowance
    engine.state.egraph.saturate(rules, limits)
