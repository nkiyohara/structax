from dataclasses import dataclass, replace
from fractions import Fraction

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import structax as stx
from structax import kernels
from structax.ir import Builder, Value
from structax.ir.trace import fragment
from structax.limits import ExecutionCost


def test_target_changes_the_exact_solve_with_the_same_problem_and_limits():
    n = 8
    rng = np.random.default_rng(11)
    diagonal = jnp.arange(1.0, n + 1)
    update = jnp.array(rng.normal(size=(n, 2)))
    rhs = jnp.array(rng.normal(size=n))
    matrix = stx.diag(diagonal, stx.positive_definite) + stx.low_rank(update)
    query = stx.solve(matrix, rhs)
    profile = stx.api.HardwareProfile(
        "high latency", flops_per_second=1e12, bytes_per_second=1e12, instruction_seconds=1e-4
    )
    limits = stx.Limits(max_dense_entries=n * n, cost_model=profile)
    portable = stx.plan(query, limits=replace(limits, cost_model=None))
    targeted = stx.plan(query, limits=limits)
    assert "woodbury" in portable.explain(brief=True)
    assert "woodbury" not in targeted.explain(brief=True)
    assert "cholesky" in targeted.explain(brief=True)
    assert "objective  high latency: estimated" in targeted.explain()
    assert "objective  " not in portable.explain()
    assert stx.plan(query, limits=replace(limits, cost_model=replace(profile))) is targeted
    assert targeted._program.work.flops > portable._program.work.flops

    capped = stx.plan(query, limits=replace(limits, max_flops=int(portable._program.work.flops)))
    assert capped._program.work.flops <= portable._program.work.flops
    assert "woodbury" in capped.explain(brief=True)
    expected = np.linalg.solve(np.diag(diagonal) + update @ update.T, rhs)
    for plan in (portable, targeted, capped):
        result = plan.results(query)
        assert result.ok
        np.testing.assert_allclose(result.value, expected, rtol=1e-5)

    def solve(b):
        return targeted(stx.solve(matrix, b))

    solution, tangent = jax.jit(lambda b: jax.jvp(solve, (b,), (b,)))(rhs)
    np.testing.assert_allclose(solution, expected, rtol=1e-5)
    np.testing.assert_allclose(tangent, expected, rtol=1e-5)


@dataclass(frozen=True)
class _Events:
    name = "events"

    def price(self, cost):
        return cost.instructions


def test_each_region_invocation_is_charged_for_the_numeric_body():
    def map_rows(v):
        return kernels.map(lambda row: kernels.map(lambda x: -x, row, count=3), v, count=2)

    x = Value((2, 3), np.dtype("float32"))
    with Builder((x,)) as b:
        y = map_rows(x)
    _, _, _, seconds = fragment(b.body, (y,), (), (), np.float32, _Events())
    # One outer map, two inner maps and six scalar negations.
    assert seconds == 9


def test_logical_operand_bytes_follow_dtype():
    for dtype in (np.float32, np.float64, np.complex128):
        x = Value((7,), np.dtype(dtype))
        with Builder((x,)) as b:
            y = -x
        profile = stx.api.HardwareProfile("bytes", flops_per_second=10, bytes_per_second=1)
        _, work, _, seconds = fragment(b.body, (y,), (), (), dtype, profile)
        assert seconds == Fraction(int(work.flops), 10) + 2 * 7 * np.dtype(dtype).itemsize


def test_static_numpy_profile_rates_and_estimates():
    profile = stx.api.HardwareProfile(
        "numpy rates", flops_per_second=np.float32(1.5), bytes_per_second=np.int32(32)
    )
    assert type(profile.flops_per_second) is float
    assert profile.price(ExecutionCost(3, 32, 2)) == 3

    class Model:
        name = "custom"

        def price(self, cost):
            return np.float32(0.125)

    x = Value((), np.dtype("float32"))
    with Builder((x,)) as b:
        y = -x
    assert fragment(b.body, (y,), (), (), np.float32, Model())[-1] == Fraction(1, 8)


def test_target_metadata_distinguishes_settings_with_the_same_display_name():
    query = stx.trace(stx.diag(np.ones(4, dtype=np.float32)))

    @dataclass(frozen=True)
    class Target:
        rate: int
        name = "custom"

        def price(self, cost):
            return Fraction(cost.instructions, self.rate)

    summaries = [
        stx.serialization.plan_summary(stx.plan(query, limits=stx.Limits(cost_model=Target(rate))))
        for rate in (10, 20)
    ]
    assert summaries[0]["limits"]["cost_model"] != summaries[1]["limits"]["cost_model"]
    assert summaries[0]["fingerprint"] != summaries[1]["fingerprint"]

    class PlainModel:
        name = "opaque"

        def price(self, cost):
            return cost.instructions

    plan = stx.plan(query, limits=stx.Limits(cost_model=PlainModel()))
    assert plan.results(query).ok
    with pytest.raises(stx.Unsupported, match="frozen dataclass"):
        stx.serialization.plan_summary(plan)


@pytest.mark.parametrize(
    "setting,value",
    [
        ("flops_per_second", 0),
        ("bytes_per_second", np.inf),
        ("instruction_seconds", -1),
        ("flops_per_second", True),
        ("instruction_seconds", np.bool_(False)),
    ],
)
def test_profile_requires_valid_calibration(setting, value):
    rates = {"flops_per_second": 10, "bytes_per_second": 20}
    rates[setting] = value
    with pytest.raises(ValueError):
        stx.api.HardwareProfile("invalid", **rates)


def test_adding_a_feasible_memory_cap_keeps_an_exact_plan():
    x = np.random.default_rng(0).standard_normal((4, 4, 4))
    matrices = np.eye(4) + x @ x.swapaxes(-1, -2)
    a, b, c, d = (stx.dense(jnp.asarray(m), stx.positive_definite) for m in matrices)
    query = stx.logdet(stx.kron(a, b) + stx.kron(c, d))
    uncapped = stx.plan(query, limits=stx.Limits(max_dense_entries=256))
    cap = int(uncapped._program.work.stored_entries)
    capped = stx.plan(query, limits=stx.Limits(max_dense_entries=256, max_stored_entries=cap))
    assert capped._program.work.stored_entries <= cap
    first, second, third, fourth = matrices
    expected = np.linalg.slogdet(np.kron(first, second) + np.kron(third, fourth))[1]
    for plan in (uncapped, capped):
        np.testing.assert_allclose(plan(query, errors="raise"), expected, rtol=1e-6)


@pytest.mark.parametrize(
    "field", ["search_budget", "max_flops", "max_dense_entries", "max_stored_entries"]
)
def test_resource_limits_are_serializable_nonnegative_integers(field):
    setting = stx.Limits(**{field: np.int64(64)})
    assert type(getattr(setting, field)) is int
    summary = stx.serialization.plan_summary(
        stx.plan(stx.trace(stx.diag(np.ones(2))), limits=setting)
    )
    assert summary["limits"][field] == 64
    for invalid in (True, -1, np.nan, np.inf, 2.5):
        with pytest.raises(ValueError, match=field):
            stx.Limits(**{field: invalid})


def test_record_pricing_supports_custom_models():
    from structax.ir.trace import estimated_seconds
    from structax.limits import HardwareProfile

    cost = ExecutionCost(24, 64, 3, depth=2)
    profile = HardwareProfile("cpu", flops_per_second=12.0, bytes_per_second=64.0)
    assert profile.price(cost) == 3

    class ByTraffic:
        name = "traffic"

        def price(self, work):
            return work.operand_bytes

    target = stx.Limits(cost_model=ByTraffic()).cost_model
    assert estimated_seconds(target, 24, 64, 3) == 64


def test_cost_model_requires_the_execution_cost_protocol():
    class ScalarModel:
        name = "scalar"

        def estimate(self, flops, operand_bytes, instructions):
            return 0

    with pytest.raises(TypeError, match="price"):
        stx.Limits(cost_model=ScalarModel())


@pytest.mark.parametrize("value", [True, np.bool_(False), "2", None, -1, np.nan, np.inf])
def test_all_planning_passes_reject_invalid_prices(value):
    from structax.planner.contraction import price

    class Invalid:
        name = "invalid"

        def price(self, cost):
            return value

    with pytest.raises(ValueError, match="finite, nonnegative"):
        price(1, 1, 1, stx.Limits(cost_model=Invalid()))
