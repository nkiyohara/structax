"""Trial eligibility follows numerical behavior across renames and name collisions."""

from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest

import structax as stx
from structax import kernels as k
from structax.api import default_rules
from structax.generic.closure_apply import apply_leaf, solve_diagonal
from structax.generic.closure_diag import diagonal_by_columns, diagonal_stored
from structax.generic.protocols import entries_apply, inertia_diagonal
from structax.implicit.minimization import _minimum_certificate
from structax.ir import Builder, Value, ask
from structax.ir.program import column_loops
from structax.operators import Inverse
from structax.planner.search import search
from structax.planner.trials import _inverse_trial
from structax.queries import Apply, entries
from structax.rules import Rules, reduction


@pytest.fixture(autouse=True)
def numpy_backend():
    with stx.use_backend("numpy"):
        yield


@pytest.mark.parametrize("structured", [False, True])
def test_auto_uses_only_structured_diagonals_after_rule_renames(structured):
    matrix = stx.toeplitz(np.array([6.0, 1.0, 0.5]), stx.positive_definite, n=7)
    rhs = np.arange(1.0, 8)
    query = stx.solve(matrix, rhs, method=stx.methods.CG(rtol=1e-12))
    rules = default_rules.without("diagonalize_circulant", "diagonal_by_columns")
    rules = rules.extend(replace(diagonal_by_columns, name="basis_actions"))
    direct = next(rule for rule in rules if rule.name == "diagonal_structured")
    rules = rules.without(direct.name)
    if structured:
        rules = rules.extend(replace(direct, name="diagonal_by_columns"))
    plan = stx.plan(query, rules=rules, limits=stx.Limits(max_dense_entries=7))
    expected = "preconditioner: Diagonal (jacobi)" if structured else "no preconditioner"
    assert expected in plan.explain()
    np.testing.assert_allclose(matrix.matvec(plan.results(query).unwrap()), rhs, atol=1e-12)


def test_ordinary_diagonal_still_allows_the_column_fallback_within_limits():
    matrix = stx.toeplitz(np.array([6.0, 1.0]), n=7)
    query = stx.diagonal(matrix)
    rules = Rules((diagonal_by_columns, apply_leaf))
    limits = stx.Limits(max_dense_entries=7, max_column_loops=1)
    plan = stx.plan(query, rules=rules, limits=limits)
    assert column_loops(plan._program) == 1
    np.testing.assert_allclose(plan(query), np.full(7, 6.0))
    with pytest.raises(stx.PlanningError):
        stx.plan(query, rules=rules, limits=replace(limits, max_column_loops=0))


@reduction(Apply)
def solve_by_entry(a: Inverse, vector):
    def divide(i):
        return k.gather(vector, i) / k.gather(a.operand.values, i)

    n = a.shape[0]
    return k.map(divide, k.arange(n=n), count=n, column_loop=True)


@pytest.mark.parametrize("loop_in", ["setup", "inverse"])
def test_inverse_trial_respects_unrelated_column_loops(loop_in):
    dtype = np.dtype("float64")
    values = Value((3,), dtype)
    with Builder((values,)) as factory:
        a = stx.diag(values)
        if loop_in == "setup":
            indices = k.arange(n=3)
            matrix = stx.diag(ask(entries(a, indices, indices)))
            rules = Rules((entries_apply, apply_leaf, solve_diagonal))
        else:
            matrix = stx.diag(ask(stx.diagonal(a)))
            rules = Rules((diagonal_stored, solve_by_entry))
    engine = SimpleNamespace(rules=rules, backend="numpy", default_dtype=dtype)

    def trial(limit):
        limits = stx.Limits(max_column_loops=limit)
        return _inverse_trial(engine, matrix, factory, 3, limits, search)

    _, assembled, _ = trial(1)
    assert column_loops(assembled.program) == 1
    assert trial(0) is None


@pytest.mark.parametrize("name", ["inertia_spectral", "eigh"])
def test_algebraic_sign_counts_keep_their_eligibility_under_spectral_names(name):
    rules = Rules((replace(inertia_diagonal, name=name),))
    matrix = stx.diag(np.array([1.0, 1e-20]))
    assert _minimum_certificate(matrix, 2, 0, stx.Limits(), rules, False) == stx.Status.OK


def test_renamed_spectral_routes_still_need_resolved_eigenvalues():
    rules = replace(
        default_rules,
        rules=tuple(
            replace(rule, name=f"renamed_{rule.name}") if rule.spectral_inertia else rule
            for rule in default_rules
        ),
    )
    matrix = stx.dense(np.diag([1.0, 1e-20]))
    status = _minimum_certificate(matrix, 2, 0, stx.Limits(), rules, False)
    assert status == stx.Status.UNRESOLVED
