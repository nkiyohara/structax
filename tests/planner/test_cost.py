"""The dominant stage uses evaluated work without changing cost displays."""

from fractions import Fraction

import jax.numpy as jnp

import structax as stx
from structax.kernels import Cost, Poly, Work


def test_dominant_uses_evaluated_flops_then_memory_and_stable_stage_order():
    n = Poly.symbol("n", 4)
    queries = {"first": Work(n**2, 3), "second": Work(16, 5)}
    cost = Cost(Work(2 * n, 100), queries, Work(16, 5), {"n": 4})
    assert cost.dominant == ("second", queries["second"])
    assert Cost(Work(16, 5), queries, Work(), {}).dominant == ("factor", Work(16, 5))
    assert Cost(Work(), {}, Work(0, 1), {}).dominant == ("checks", Work(0, 1))
    assert Cost(Work(), {}, Work(), {}).dominant is None
    assert Cost(Work(Poly.constant(0)), {}, Work(), {}).dominant is None


def test_plan_cost_exposes_the_dominant_stage():
    query = stx.solve(stx.dense(jnp.eye(16), stx.positive_definite), jnp.ones(16))
    plan = stx.plan(query)
    explanation, plain, html = plan.explain(), str(plan.cost()), plan.cost()._repr_html_()
    cost = plan.cost()
    assert cost.dominant == ("factor", cost.factor)
    assert plan.explain() == explanation
    assert str(plan.cost()) == plain
    assert plan.cost()._repr_html_() == html


def test_stage_work_matches_program_for_fractional_flops():
    diagonal = stx.diag(jnp.arange(1, 9, dtype=jnp.float32), stx.positive_definite)
    update = stx.low_rank(jnp.full((8, 2), 0.125, dtype=jnp.float32))
    query = stx.solve(diagonal + update, jnp.ones(8, dtype=jnp.float32))
    target = stx.api.HardwareProfile("fixed rates", flops_per_second=1, bytes_per_second=1)
    plan = stx.plan(query, limits=stx.Limits(max_dense_entries=64, cost_model=target))

    cost = plan.cost()
    reported = sum(cost.queries.values(), cost.factor) + cost.checks
    assert reported == plan._program.work
    assert sum((stage.work for stage in plan.telemetry), Work()) == reported
    assert dict(reported.kernel_flops)["other"] == Fraction(260, 3)
