"""The dominant stage uses evaluated work without changing cost displays."""

from fractions import Fraction

import jax.numpy as jnp
import numpy as np
import pytest

import structax as stx
from structax.ir import format_program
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
    # The Gram norm probes are charged to verification, separate from
    # the fractional Cholesky work of the retained 2 × 2 core.
    assert dict(cost.checks.kernel_flops)["other"] == 126
    assert dict(reported.kernel_flops)["other"] == 126 + 5 + Fraction(2**3, 3)


def test_iteration_and_callback_bounds_appear_in_cost_and_ir_legends():
    operator = stx.linear(lambda x: 2 * x, (4, 4), np.float64, stx.positive_definite)
    query = stx.solve(operator, np.ones(4), method=stx.methods.CG(max_iterations=6))
    plan = stx.plan(query)
    cost = plan.cost()
    (work,) = cost.queries.values()
    assert "fn iters" in str(work.flops)
    assert cost.sizes == {"fn": 16, "iters": 6}
    assert "fn = 16, iters <= 6" in str(cost)
    assert "fn = 16, iters &lt;= 6" in cost._repr_html_()
    legend = format_program(plan._program).splitlines()[0]
    assert "iters<=6" in legend and "fn=16" in legend


@pytest.mark.parametrize("name", ["fn", "iters"])
def test_cost_symbols_cannot_name_operand_dimensions(name):
    operator = stx.dense(np.eye(4))
    query = stx.apply(operator, np.ones(4))
    with pytest.raises(ValueError, match="reserved for a cost symbol"):
        stx.cost(query, names={operator: name})
    with pytest.raises(ValueError, match="reserved for a cost symbol"):
        format_program(stx.plan(query)._program, names=[name])


def test_kernel_partition_keeps_cancelling_flop_terms_like_general_subtraction():
    x = Poly.symbol("x", 4)
    cancelling = Poly(x.terms + (-x).terms, 0)
    # A zero class does not partition flops whose own terms cancel, so the
    # remainder is kept and summed work renders those terms as addition does.
    work = Work(cancelling, kernel_flops=(("apply", Poly.constant(0)),))
    assert str(Work.sum([work]).flops) == "x - x"
    assert str((Work() + work).flops) == "x - x"
    # Classes that cancel each other still route the remainder through "other".
    doubled = Poly(x.terms + x.terms, 8)
    work = Work(cancelling, kernel_flops=(("other", doubled), ("apply", -doubled)))
    assert {name: str(amount) for name, amount in work.kernel_flops} == {
        "apply": "-x - x",
        "other": "2 x",
    }
    # Classes that already partition collected flops are kept as given.
    work = Work(x + x, kernel_flops=(("apply", x), ("other", x)))
    assert {name: str(amount) for name, amount in work.kernel_flops} == {
        "apply": "x",
        "other": "x",
    }
    assert str(Work.sum([work]).flops) == "2 x"
