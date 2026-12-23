"""Independent discovery and assembled cost of a small reusable subexpression."""

import numpy as np
import pytest

import structax as stx


def _case(spelling):
    rng = np.random.default_rng(12)
    a, b = rng.normal(size=(2, 4, 4))
    xs = tuple(rng.normal(size=4) for _ in range(8))
    if spelling == "contraction":
        queries = tuple(stx.einsum("ij,jk,k->i", a, b, v) for v in xs)
    else:
        product = (
            stx.dense(a) @ stx.dense(b) if spelling == "product" else stx.einsum("ij,jk->i|k", a, b)
        )
        queries = tuple(product @ v for v in xs)
    return queries, xs, (a @ b @ np.stack(xs).T).T


@pytest.mark.parametrize("spelling", ("product", "contraction", "operator"))
@pytest.mark.parametrize("cap", (None, 329))
def test_shared_product(spelling, cap):
    with stx.use_backend("numpy"):
        queries, xs, expected = _case(spelling)
        p = stx.plan(queries, limits=stx.Limits(max_flops=cap))
        assert any(c.rule and c.rule.shares for cs in p._graph.candidates.values() for c in cs)
        assert int(p._program.work.flops) == 329
        assert sum(i.op == "matmul" for i in p._program.body) == 9
        assert (
            len(
                [
                    w
                    for w in p.factorizations
                    if w.producer and w.producer.name == "form_dense_product"
                ]
            )
            == 1
        )
        np.testing.assert_allclose(np.stack(p(queries)), expected)
        xs[2][0] = np.nan
        records = p.results(queries)
        assert [int(r.status) != 0 for r in records] == [i == 2 for i in range(8)]
        for i in range(8):
            if i != 2:
                np.testing.assert_allclose(records[i].unwrap(), expected[i])


def test_shared_product_limits_and_single_use():
    with stx.use_backend("numpy"):
        queries, _, expected = _case("product")
        single = stx.plan(queries[0])
        assert not single.factorizations
        assert sum(i.op == "matmul" for i in single._program.body) == 2
        p = stx.plan(queries, limits=stx.Limits(max_dense_entries=0))
        assert int(p._program.work.flops) == 393
        np.testing.assert_allclose(np.stack(p(queries)), expected)
        for limits in (
            stx.Limits(max_dense_entries=15, max_flops=329),
            stx.Limits(max_stored_entries=163),
        ):
            with pytest.raises(stx.PlanningError):
                stx.plan(queries, limits=limits)
        assert (
            int(
                stx.plan(
                    queries, limits=stx.Limits(max_stored_entries=164)
                )._program.work.stored_entries
            )
            == 164
        )


def test_local_fragment_substitution_and_explicit_search_outcomes():
    from structax.operators import Product
    from structax.planner.extract import select_dag
    from structax.planner.share import repeated_fragments, uses
    from structax.queries import Apply
    from structax.rules import reduction

    @reduction(Apply)
    def local(a: Product, vector):
        left, right = a.factors
        return (left.matrix @ right.matrix) @ vector

    with stx.use_backend("numpy"):
        queries, _, expected = _case("product")
        rules = stx.api.default_rules.without("apply_shared_product", "form_dense_product").extend(
            local
        )
        plan = stx.plan(queries, rules=rules)
        assert repeated_fragments(plan._graph)
        assert int(plan._program.work.flops) == 329
        np.testing.assert_allclose(np.stack(plan(queries)), expected)
        capped = stx.plan(queries, rules=rules, limits=stx.Limits(max_flops=329))
        assert int(capped._program.work.flops) == 329
        with pytest.raises(stx.PlanningError, match="max_flops"):
            stx.plan(queries, rules=rules, limits=stx.Limits(max_flops=328))
        proved = select_dag(plan._graph)
        assert proved.proved and not proved.exhausted
        records = uses(proved.assembled)
        assert any(r.operation == "matmul" and r.references[0] >= 8 for r in records)
        assert any(r.check for r in records)
        trial = select_dag(plan._graph, mode="incumbent", max_policies=1)
        assert not trial.proved and trial.exhausted and trial.policies == 1
        with pytest.raises(stx.SearchBudgetExceeded):
            select_dag(plan._graph, mode="proved", max_policies=1)


def test_latency_profile_can_stack_columns_without_coupling_status():
    profile = stx.api.HardwareProfile(
        "latency", flops_per_second=1e14, bytes_per_second=1e11, depth_seconds=1e-4
    )
    with stx.use_backend("numpy"):
        queries, xs, expected = _case("product")
        p = stx.plan(queries, limits=stx.Limits(cost_model=profile, max_dense_entries=0))
        assert any(r.name == "stacked_product" for r in p.rules_used)
        assert sum(i.op == "matmul" for i in p._program.body) == 2
        np.testing.assert_allclose(np.stack(p(queries)), expected)
        xs[3][0] = np.nan
        records = p.results(queries)
        assert [int(r.status) != 0 for r in records] == [i == 3 for i in range(8)]
        for i, r in enumerate(records):
            if i != 3:
                np.testing.assert_allclose(r.unwrap(), expected[i])


def test_fragments_follow_views_across_different_query_types():
    from structax import kernels
    from structax.operators import Product
    from structax.planner.share import repeated_fragments
    from structax.queries import DiagonalEntries, Trace
    from structax.rules import Rules, reduction

    def terms(a):
        left, right = a.factors
        return left.matrix * right.matrix.T

    @reduction(DiagonalEntries)
    def diagonal(a: Product, offset: int):
        return kernels.sum(terms(a), axis=1)

    @reduction(Trace)
    def trace(a: Product):
        return kernels.sum(terms(a))

    @reduction(Trace)
    def transposed_trace(a: Product):
        left, right = a.factors
        return kernels.sum(left.matrix.T * right.matrix)

    rng = np.random.default_rng(47)
    a, b = rng.normal(size=(2, 4, 4))
    rules = Rules((transposed_trace, trace, diagonal))
    with stx.use_backend("numpy"):
        op = stx.dense(a) @ stx.dense(b)
        queries = stx.trace(op), stx.diagonal(op)
        plan = stx.plan(queries, rules=rules)
        assert repeated_fragments(plan._graph)
        value, entries = plan(queries)
        np.testing.assert_allclose(value, np.trace(a @ b))
        np.testing.assert_allclose(entries, np.diag(a @ b))
        assert sum(i.op == "mul" for i in plan._program.body) == 1

        other = stx.dense(a.copy()) @ stx.dense(b)
        independent = stx.plan((stx.trace(op), stx.diagonal(other)), rules=rules)
        assert not repeated_fragments(independent._graph)
