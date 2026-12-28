"""The dominant stage uses evaluated work without changing cost displays."""

import dataclasses
import inspect
import json
from fractions import Fraction

import jax.numpy as jnp
import numpy as np
import pytest

import structax as stx
from structax.backends.krylov.base import Recurrence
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


def _krylov_query(kind, shape, *, warm=True, **settings):
    if kind is stx.methods.Chebyshev:
        settings["interval"] = (1.0, 7.0)
    n = shape[0]
    a = stx.diag(np.linspace(1.0, 7.0, n), stx.positive_definite)
    b = np.cos(np.arange(np.prod(shape), dtype=float)).reshape(shape)
    x0 = np.zeros(shape) if warm else None
    return stx.solve(a, b, method=kind(preconditioner=None, x0=x0, **settings))


def _krylov_work(op, kind, shape, **settings):
    """The iteration's own work, without residual checks."""
    program = stx.plan(_krylov_query(kind, shape, **settings))._program
    (iteration,) = (ins for ins in program.body if ins.op == op)
    work = iteration.work
    if op == "iterative_solve":
        options = dict(iteration.static)
        if kind is stx.methods.FlexibleCG:
            assert options["history_size"] == settings.get("history_size", 30)
        else:
            assert "history_size" not in options
    return work.flops.value, work.stored_entries.value


@pytest.mark.parametrize(
    "kind, shape, settings, width",
    [
        (stx.methods.GMRES, (40,), dict(max_iterations=1, restart=64), 1),
        (stx.methods.GMRES, (40,), dict(max_iterations=5, restart=64), 5),
        (stx.methods.GMRES, (40,), dict(max_iterations=20, restart=5), 5),
        (stx.methods.GMRES, (8,), dict(max_iterations=20, restart=64), 8),
        (stx.methods.GMRES, (40, 3), dict(max_iterations=5, restart=64), 5),
        (stx.methods.GMRES, (40,), dict(max_iterations=0, restart=64), 0),
        (stx.methods.FlexibleGMRES, (40,), dict(max_iterations=5, restart=64), 5),
        (stx.methods.FlexibleGMRES, (40, 3), dict(max_iterations=20, restart=6), 6),
        (stx.methods.BlockGMRES, (40,), dict(max_iterations=5, restart=64), 5),
        (stx.methods.FlexibleCG, (40,), dict(max_iterations=5, history_size=64), 5),
        (stx.methods.FlexibleCG, (40, 3), dict(max_iterations=20, history_size=4), 4),
        (stx.methods.FlexibleCG, (8,), dict(max_iterations=20, history_size=64), 8),
        (stx.methods.FlexibleCG, (40,), dict(max_iterations=0, history_size=64), 1),
        (stx.methods.CG, (40,), dict(max_iterations=5), 1),
        (stx.methods.CG, (40, 3), dict(max_iterations=5), 1),
        (stx.methods.MINRES, (40, 3), dict(max_iterations=5), 1),
        (stx.methods.BiCGSTAB, (40, 3), dict(max_iterations=5), 1),
        (stx.methods.Chebyshev, (40, 3), dict(max_iterations=5), 1),
        (stx.methods.BlockCG, (40,), dict(max_iterations=5), 1),
        # Block solves share a basis. For BlockGMRES give the full restart capacity.
        (stx.methods.BlockCG, (100, 3), dict(max_iterations=5), 100),
        (stx.methods.BlockGMRES, (40, 3), dict(max_iterations=1, restart=4), 12),
        (stx.methods.BlockGMRES, (40, 3), dict(max_iterations=1, restart=64), 40),
        (stx.methods.BlockGMRES, (40, 3), dict(max_iterations=2, restart=4), 12),
        (stx.methods.BlockGMRES, (40, 3), dict(max_iterations=5, restart=4), 12),
        (stx.methods.BlockGMRES, (8, 3), dict(max_iterations=4, restart=4), 8),
    ],
)
def test_warm_start_cost_follows_the_allocated_krylov_width(
    monkeypatch, kind, shape, settings, width
):
    n, count = shape[0], int(np.prod(shape[1:]))
    if kind is stx.methods.BlockGMRES and len(shape) == 2:
        assert width == min(n, count * settings["restart"])
        width = min(width, count * settings["max_iterations"])
    allocated = []
    zeros = Recurrence.zeros

    def record(self, shape, like, dtype=None):
        if len(shape) == 2 and shape[1] == n:
            allocated.append(shape[0])
        return zeros(self, shape, like, dtype)

    with stx.use_backend("numpy"):
        flops, stored = _krylov_work("iterative_solve", kind, shape, **settings)
        # A cold solve without iterations fixes the product's work and the common workspace.
        base_flops, base_stored = _krylov_work(
            "conjugate_gradient", stx.methods.CG, shape, warm=False, max_iterations=0
        )
        monkeypatch.setattr(Recurrence, "zeros", record)
        stx.results(_krylov_query(kind, shape, **settings))

    # GMRES adds the next basis vector. The fixed recurrences allocate no basis.
    assert max(allocated, default=0) <= width + 1
    assert width <= 1 or width in allocated

    assert stored == base_stored + (4 * width + 20) * n * count
    per_step = {stx.methods.BiCGSTAB: 2, stx.methods.FlexibleCG: 1, stx.methods.Chebyshev: 1}.get(
        kind, 4
    )
    products = per_step * settings["max_iterations"] + (2 if kind is stx.methods.Chebyshev else 3)
    product = base_flops / count - 6 * n
    assert flops == products * count * (product + (30 + 16 * width) * n)


@pytest.mark.parametrize("kind", [stx.methods.GMRES, stx.methods.FlexibleGMRES])
def test_equivalent_restarts_have_equal_cost_and_admission(kind):
    b = np.ones(64)
    a = stx.diag(b, stx.positive_definite)
    limits = stx.Limits(max_stored_entries=12_000)

    def query(restart, iterations):
        method = kind(
            x0=np.zeros_like(b), max_iterations=iterations, preconditioner=None, restart=restart
        )
        return stx.solve(a, b, method=method)

    with stx.use_backend("numpy"):
        for iterations, restart in ((1, 1), (5, 5), (0, 1)):
            exact, longer = (stx.cost(query(r, iterations)).total for r in (restart, 64))
            assert longer.stored_entries == exact.stored_entries
            assert longer.flops == exact.flops
        for restart in (1, 64):
            result = stx.results(query(restart, 1), limits=limits)
            assert result.ok
            np.testing.assert_array_equal(result.value, b)
        # Forty vectors are really held here, so the same limit still refuses the plan.
        with pytest.raises(stx.PlanningError, match="stored"):
            stx.results(query(40, 40), limits=limits)


def test_block_gmres_limit_covers_its_uncapped_workspace():
    # A long enough run still needs all forty directions.
    query = _krylov_query(stx.methods.BlockGMRES, (40, 3), max_iterations=14, restart=64)
    with stx.use_backend("numpy"), pytest.raises(stx.PlanningError, match="stored"):
        stx.plan(query, limits=stx.Limits(max_stored_entries=12_000))


def test_multiple_right_hand_sides_scale_warm_and_cold_gmres_alike():
    settings = dict(max_iterations=5, restart=5)
    with stx.use_backend("numpy"):
        for op, warm in (("iterative_solve", True), ("gmres", False)):
            one, _ = _krylov_work(op, stx.methods.GMRES, (64,), warm=warm, **settings)
            three, _ = _krylov_work(op, stx.methods.GMRES, (64, 3), warm=warm, **settings)
            assert three == 3 * one


def _log_determinant(label):
    return lambda d: {label: stx.logdet(stx.diag(d, stx.positive_definite))}


def _amounts(cost):
    return [
        (work.flops, work.stored_entries, work.depth)
        for work in (cost.factor, *cost.queries.values(), cost.checks, cost.total)
    ]


def _unlabelled(text, label):
    return " ".join(text.replace(label, "label").split())


@pytest.mark.parametrize("n", [0, 1, 5])
def test_batch_cost_is_independent_of_the_output_key(n):
    d = np.arange(1.0, 4 * n + 1).reshape(n, 4)
    costs, texts, values = [], [], []
    with stx.use_backend("numpy"):
        for label in ("ordinary", "Hessian output"):
            build = _log_determinant(label)
            query = stx.batch(build, d)
            cost = stx.cost(query)
            assert list(cost.queries) == [label]
            compiled = stx.compute(lambda d, build=build: stx.batch(build, d))
            assert compiled.cost(d) == cost
            costs.append(_amounts(cost))
            texts.append(
                [_unlabelled(text, label) for text in (stx.explain(query), compiled.explain(d))]
            )
            with stx.api.record_plans() as recording:
                result = stx.compute(query)
            assert list(result) == [label]
            values.append(result[label])
            (call,) = recording.calls
            assert call.batch_shape == (n,)
            assert _amounts(call.cost) == costs[-1]
    assert costs[0] == costs[1]
    assert texts[0] == texts[1]
    np.testing.assert_array_equal(values[0], values[1])
    np.testing.assert_allclose(values[0], np.log(d).sum(axis=1), rtol=1e-14)
    total = costs[1][-1]
    assert (total[0] == 0 and total[1] == 0) if n == 0 else total[0] > 0


def test_batched_hessian_charges_its_output_once_with_a_colliding_key():
    d = jnp.arange(1.0, 13.0).reshape(3, 4)
    scale = jnp.arange(1.0, 5.0)[None]
    size = d.size + scale.size

    def build(label):
        def queries(d, scale):
            return {
                label: stx.logdet(stx.diag(d, stx.positive_definite)),
                "scale": stx.logdet(stx.diag(scale, stx.positive_definite)),
            }

        return queries

    with stx.use_backend("jax"):
        plain, colliding = (
            stx.batch(build(label), d, scale) for label in ("ordinary", "Hessian output")
        )
        assert plain.shape == (3,)
        for optimize in ("forward", "joint"):
            costs = [
                stx.cost(query, derivative="hessian", optimize=optimize)
                for query in (plain, colliding)
            ]
            assert _amounts(costs[0]) == _amounts(costs[1])
            assert costs[0].joint == costs[1].joint
            for cost, label in zip(costs, ("ordinary", "Hessian output"), strict=True):
                assert cost.queries["Hessian output"] == Work(stored_entries=size**2)
                primal = stx.cost(stx.batch(build("ordinary"), d, scale), optimize=optimize)
                assert cost.queries[f"primal: {label}"] == primal.queries["ordinary"]
        texts = [
            stx.explain(query, derivative="hessian").replace(f"primal: {label}", "primal")
            for query, label in ((plain, "ordinary"), (colliding, "Hessian output"))
        ]
        assert all(str(size**2) in text for text in texts)


def test_batch_stage_provenance_stays_out_of_the_public_record():
    query = stx.logdet(stx.diag(np.ones(4), stx.positive_definite))
    cost = stx.plan(query).cost(derivative="hessian")
    public = Cost(cost.factor, cost.queries, cost.checks, cost.sizes, cost.joint)
    assert public == cost
    assert repr(public) == repr(cost)
    assert "unscaled" not in repr(cost) + str(cost) + cost._repr_html_()


COST_FIELDS = ["factor", "queries", "checks", "sizes", "joint"]


def test_public_cost_constructor_and_fields_are_stable():
    assert list(inspect.signature(Cost).parameters) == COST_FIELDS
    assert [field.name for field in dataclasses.fields(Cost)] == COST_FIELDS


@pytest.mark.parametrize("derivative", [None, "hessian"])
def test_public_cost_record_converts_to_json(derivative):
    query = stx.logdet(stx.diag(np.ones(4), stx.positive_definite))
    cost = stx.cost(query, derivative=derivative)
    assert type(cost) is Cost
    record = dataclasses.asdict(cost)
    assert list(json.loads(json.dumps(record))) == COST_FIELDS


def test_batch_stage_scope_survives_label_changes():
    from structax.api._batch_cost import _batch_cost
    from structax.planner.report import CostStages, StageWork

    work = Work(3, 5)
    stages = (StageWork("Hessian output", work), StageWork("renamed", work, per_lane=False))
    cost = _batch_cost(CostStages(Work(), stages, Work(), {}), (2, 3), "numpy").render()
    assert cost.queries == {"Hessian output": Work(18, 30, 6), "renamed": work}


@pytest.mark.parametrize("iterations", [0, 1, 2])
def test_block_gmres_admits_only_the_reachable_directions(iterations):
    rhs = np.arange(120.0).reshape(40, 3)
    a = stx.diag(np.ones(40))
    limits = stx.Limits(max_stored_entries=12_000)
    with stx.use_backend("numpy"):
        costs = []
        for restart in (max(1, iterations), 64):
            method = stx.methods.BlockGMRES(
                restart=restart,
                max_iterations=iterations,
                x0=np.zeros_like(rhs),
                preconditioner=None,
            )
            query = stx.solve(a, rhs, method=method)
            costs.append(stx.cost(query).total)
            result = stx.results(query, limits=limits)
            if iterations:
                np.testing.assert_allclose(result.unwrap(), rhs, atol=1e-12)
            else:
                assert not result.ok
        assert costs[0] == costs[1]
