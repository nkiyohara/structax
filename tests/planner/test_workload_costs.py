"""Symbolic costs of four standard workloads, without executing their plans.

The ceilings sit a few percent above the costs measured when they were set, so an
accidental extra factorization, transform or column loop fails here.
"""

import collections

import numpy as np
import pytest

import structax as stx
from structax.api import clear_plan_caches
from structax.ir.program import column_loops
from structax.operators import leaves

PD = stx.positive_definite
FACTORIZATIONS = ("cholesky", "eigh", "lu", "qr", "svd")


def covariance(n, seed):
    x = np.sort(np.random.default_rng(seed).uniform(size=n))
    return np.exp(-0.5 * ((x[:, None] - x) / 0.2) ** 2) + 0.1 * np.eye(n)


def exact_gp():
    n = 128
    k = stx.dense(covariance(n, 0), PD) + 0.1 * stx.identity(n)
    return (stx.solve(k, np.ones(n)), stx.logdet(k)), {}


def spatio_temporal_gp():
    space, time = 24, 32
    k = stx.kron(stx.dense(covariance(space, 0), PD), stx.dense(covariance(time, 1), PD))
    k = k + 0.1 * stx.identity(space * time)
    return (stx.solve(k, np.ones(space * time)), stx.logdet(k)), {}


def sparse_variational_gp():
    n, inducing = 512, 32
    prior = stx.dense(covariance(inducing, 0), PD)
    cross = stx.dense(np.random.default_rng(2).normal(size=(n, inducing)))
    q = cross @ stx.inv(prior) @ cross.H
    k = q + 0.1 * stx.identity(n)
    return (stx.solve(k, np.ones(n)), stx.logdet(k), stx.trace(q)), {}


def poisson():
    n = 100
    h = 1 / (n + 1)
    t = stx.structures.tridiagonal_toeplitz(n, diagonal=2 / h**2, off_diagonal=-1 / h**2)
    return stx.solve(stx.kron_sum(t, t), np.ones(n * n)), {
        "limits": stx.Limits(max_dense_entries=0)
    }


# Ceilings on factor, query and check flops and on the depth of the compute and the
# checks, then the exact number of each factorization and transform.
WORKLOADS = {
    "exact GP": (exact_gp, (2_980_000, 87_000, 20_800), (50, 75), {"cholesky": 1}),
    "spatio-temporal Kronecker GP": (
        spatio_temporal_gp,
        (440_000, 98_500, 68_000),
        (66, 75),
        {"eigh": 2},
    ),
    "sparse variational GP": (
        sparse_variational_gp,
        (1_165_000, 628_000, 100_500),
        (152, 262),
        {"cholesky": 2},
    ),
    "Poisson 100 x 100": (poisson, (114_500, 855_000, 392_000), (57, 78), {"dst": 4}),
}


def operations(program):
    counts = collections.Counter()

    def visit(block):
        for instruction in block.body:
            counts[instruction.op] += 1
            for child in instruction.blocks():
                visit(child)

    visit(program)
    return counts


def violations(name):
    """What the plan of this workload does outside its recorded budget."""
    build, ceilings, depths, expected = WORKLOADS[name]
    with stx.use_backend("numpy"):
        queries, options = build()
        plan = stx.plan(queries, **options)
        cost = plan.cost()
    total = sum(cost.queries.values(), cost.factor)
    answers = sum(work.flops.value for work in cost.queries.values())
    measured = {
        "factor flops": (cost.factor.flops.value, ceilings[0]),
        "query flops": (answers, ceilings[1]),
        "check flops": (cost.checks.flops.value, ceilings[2]),
        "depth": (total.depth.value, depths[0]),
        "check depth": (cost.checks.depth.value, depths[1]),
    }
    found = [f"{key}: {value} > {top}" for key, (value, top) in measured.items() if value > top]
    # A ceiling far above the cost no longer detects anything.
    found += [
        f"{key}: {value} << {top}" for key, (value, top) in measured.items() if value < 0.9 * top
    ]
    if loops := column_loops(plan._program):
        found.append(f"{loops} column loops")
    counts = operations(plan._program)
    tracked = {op: counts[op] for op in (*FACTORIZATIONS, "dst", "fft") if counts[op]}
    if tracked != expected:
        found.append(f"operations: {tracked}")
    return found


@pytest.mark.parametrize("name", WORKLOADS)
def test_workload_cost(name):
    assert violations(name) == []


def test_a_lost_stencil_fails_the_gate(monkeypatch):
    """With every Toeplitz action embedded, the checks of the Poisson solve transform again."""
    clear_plan_caches()
    monkeypatch.setattr(leaves, "_STENCIL_ENTRIES", 0)
    try:
        found = violations("Poisson 100 x 100")
    finally:
        clear_plan_caches()
    assert [message.split(":")[0] for message in found] == ["check flops", "operations"]


def test_a_second_factorization_fails_the_gate(monkeypatch):
    """A workload that factors a second matrix of the same order exceeds its counts."""

    def repeated():
        (solve, logdet), options = exact_gp()
        other = stx.dense(covariance(128, 5), PD)
        return (solve, logdet, stx.logdet(other)), options

    monkeypatch.setitem(WORKLOADS, "exact GP", (repeated, *WORKLOADS["exact GP"][1:]))
    assert "operations: {'cholesky': 2}" in violations("exact GP")
