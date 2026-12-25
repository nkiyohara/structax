"""Depth, device calibration and explicit tuning contracts."""

from dataclasses import FrozenInstanceError, replace

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from scipy.stats import spearmanr

import structax as stx
from structax import kernels as k
from structax.ir import Builder, Value
from structax.ir.trace import target_time
from structax.kernels.scans import semiseparable_associative_scan, semiseparable_scan
from structax.limits import ExecutionCost
from structax.planner.autotune import measure


def scan_work(operation, count):
    state = Value((1, 1), np.dtype("float32"))
    rows = Value((k.Poly.symbol("n", count), 1, 1), state.dtype)
    with Builder((state, rows)) as builder:
        operation(lambda carry, x: (carry + x, carry + x), state, rows)
    return next(
        ins.work for ins in builder.body if ins.op in (operation.__name__, f"_{operation.__name__}")
    )


@pytest.mark.parametrize("n", [1, 3, 8, 63, 64])
def test_scan_depth_and_parallel_ranking(n):
    sequential = scan_work(semiseparable_scan, n)
    parallel = scan_work(semiseparable_associative_scan, n)
    assert sequential.depth == n
    assert parallel.depth == np.ceil(np.log2(n))
    assert "n" in str(sequential.depth)
    if n > 1:
        assert "log₂(n)" in str(parallel.depth)
    profile = stx.api.HardwareProfile(
        "parallel", flops_per_second=1e15, bytes_per_second=1e15, depth_seconds=1
    )

    def price(w):
        return profile.price(ExecutionCost(float(w.flops), 0, 1, depth=float(w.depth)))

    assert price(parallel) < price(sequential)
    assert (parallel + sequential).depth == parallel.depth + sequential.depth
    assert k.Work().depth == 0


def test_map_and_batched_kernels_preserve_depth_and_class_partition():
    array = Value((8, 4, 4), np.dtype("float32"))
    with Builder((array,)) as builder:
        value = k.map(lambda x: x @ x, array, count=8)
        result = k.map(lambda x: -x, value, count=8)
    program = builder.finish(result)
    maps = [i for i in program.body if i.op == "map"]
    assert [i.work.depth for i in maps] == [1, 1]
    assert dict(maps[0].work.kernel_flops)["gemm"] == 8 * 4**3
    assert sum(v for _, v in program.work.kernel_flops) == program.work.flops
    with Builder((array,)) as batched:
        product = array @ array
    assert batched.finish(product).work.depth == 1


def test_target_class_rates_are_immutable_and_canonical():
    profile = stx.api.HardwareProfile(
        "classes",
        flops_per_second=1,
        bytes_per_second=10,
        depth_seconds=0.5,
        kernel_rates=(("gemv", 2), ("gemm", 10)),
    )
    same = replace(profile, kernel_rates=(("gemm", 10), ("gemv", 2)))
    assert profile == same and hash(profile) == hash(same)
    assert (
        profile.price(ExecutionCost(12, 10, 1, depth=2, kernel_flops=(("gemm", 10), ("gemv", 2))))
        == 4
    )
    with pytest.raises(FrozenInstanceError):
        profile.depth_seconds = 0
    for rates in ((("gemm", 0),), (("gemm", 1), ("gemm", 2)), (("fft", np.inf),)):
        with pytest.raises(ValueError):
            replace(profile, kernel_rates=rates)


@pytest.mark.parametrize("backend", ["numpy", "jax", "torch"])
def test_explicit_cpu_calibration(backend):
    if backend == "torch":
        pytest.importorskip("torch")
    profile = stx.api.calibrate_hardware(
        backend=backend, device="cpu", dtype=np.float32, size=16, repeats=2
    )
    assert profile.device is not None and "cpu" in profile.device.lower()
    assert profile.dtype == "float32"
    assert {name for name, _ in profile.kernel_rates} == {
        "gemm",
        "gemv",
        "fft",
        "trsm",
        "elementwise",
    }
    assert all(np.isfinite(rate) and rate > 0 for _, rate in profile.kernel_rates)
    assert profile.depth_seconds > 0
    assert hash(profile)


@pytest.mark.torch
def test_calibration_device_objects_and_active_default():
    torch = pytest.importorskip("torch")

    # A meta default distinguishes inheritance from an explicit CPU override on CPU-only CI.
    with torch.device("meta"):
        default = stx.api.calibrate_hardware(backend="torch", size=8, repeats=1)
        explicit = stx.api.calibrate_hardware(
            backend="torch", device=torch.device("cpu"), size=8, repeats=1
        )
    assert (default.device, explicit.device) == ("meta", "cpu")
    with jax.default_device(jax.devices("cpu")[0]):
        profile = stx.api.calibrate_hardware(backend="jax", size=8, repeats=1)
    assert profile.device == str(jax.devices("cpu")[0])
    stx.api.calibrate_hardware(backend="jax", device=jax.devices("cpu")[0], size=8, repeats=1)
    with pytest.raises(ValueError, match="NumPy"):
        stx.api.calibrate_hardware(backend="numpy", device="cuda", size=8)


@pytest.mark.torch
def test_torch_cuda_calibration_and_tuning():
    torch = pytest.importorskip("torch")

    if not torch.cuda.is_available():
        pytest.skip("CUDA is unavailable or disabled for this CPU test run")
    profile = stx.api.calibrate_hardware(backend="torch", device="cuda:0", size=16, repeats=2)
    assert profile.device == "cuda:0"
    with stx.use_backend("torch"), torch.device("cuda:0"):
        default = stx.api.calibrate_hardware(backend="torch", size=16, repeats=1)
        assert default.device == "cuda:0"
        q = stx.solve(stx.diag(torch.arange(1.0, 9.0)), torch.ones(8))
        p = stx.plan(q, tune=stx.api.Tuning(repeats=2), limits=stx.Limits(cost_model=profile))
        assert p(q).is_cuda
        assert p.tuning.device == "cuda:0"


@pytest.mark.parametrize("backend", ["numpy", "jax", "torch"])
def test_tuning_selects_measured_fastest_feasible_policy(backend, record_property):
    if backend == "torch":
        torch = pytest.importorskip("torch")
    with stx.use_backend(backend):
        values = np.arange(1, 9, dtype=np.float32)
        update = np.ones((8, 2), dtype=np.float32) / 8
        rhs = np.ones(8, dtype=np.float32)
        if backend == "jax":
            values, update, rhs = map(jnp.asarray, (values, update, rhs))
        elif backend == "torch":
            values, update, rhs = map(torch.as_tensor, (values, update, rhs))
        query = stx.solve(stx.diag(values, stx.positive_definite) + stx.low_rank(update), rhs)
        target = stx.api.calibrate_hardware(
            backend=backend, device="cpu", dtype=np.float32, size=16, repeats=2
        )
        limits = stx.Limits(
            max_dense_entries=64, max_stored_entries=10000, max_flops=10000, cost_model=target
        )
        static = stx.plan(query, limits=limits)
        tuned = stx.plan(query, limits=limits, tune=stx.api.Tuning(candidates=3, repeats=3))
        assert stx.plan(query, limits=limits) is static
        assert static.tuning is None
        measurements = tuned.tuning.candidates
        assert len(measurements) >= 2
        best = min(measurements, key=lambda entry: entry.seconds)
        record_property("backend", backend)
        record_property("candidate_seconds", [entry.seconds for entry in measurements])
        record_property("selected", best.index)
        assert best.index == tuned.tuning.selected
        assert tuple(r.name for r in tuned.rules_used) == best.rules
        assert all(
            t.work.flops <= limits.max_flops and t.work.stored_entries <= limits.max_stored_entries
            for t in measurements
        )
        expected = np.linalg.solve(np.diag(np.arange(1, 9)) + np.ones((8, 8)) / 32, np.ones(8))
        np.testing.assert_allclose(tuned(query, errors="raise"), expected, rtol=1e-5)
        stages = tuned.telemetry
        assert {"plan", "factor", "checks", "execute"} <= {stage.stage for stage in stages}
        assert any(stage.stage.startswith("solve") for stage in stages)
        assert stages[-1].seconds == best.seconds
        assert sum((t.work for t in static.telemetry), k.Work()) == static._program.work
        assert "depth" in str(tuned.cost()) and "Depth" in tuned.cost()._repr_html_()
        if backend == "jax":
            function = jax.jit(lambda b: tuned(stx.apply(query.operator, b)))
            np.testing.assert_allclose(function(rhs), expected, rtol=1e-5)


def test_automatic_calibration_and_tracing_rejection():
    with stx.use_backend("numpy"):
        query = stx.solve(stx.diag(np.array([2.0, 4.0])), np.ones(2))
        tuned = stx.plan(query, tune=stx.api.Tuning(repeats=1, candidates=1))
        assert isinstance(tuned.tuning.cost_model, stx.api.HardwareProfile)
        assert tuned.tuning.cost_model.device == "cpu"
    with pytest.raises(ValueError, match="concrete"):
        jax.jit(
            lambda b: stx.plan(stx.solve(stx.diag(b), b), tune=stx.api.Tuning())(
                stx.solve(stx.diag(b), b)
            )
        )(jnp.ones(2))


@pytest.mark.torch
def test_torch_meta_inputs_are_rejected_before_timing(monkeypatch):
    torch = pytest.importorskip("torch")
    from structax.planner import autotune

    def no_clock():
        raise AssertionError("tuning started without data")

    inputs = torch.empty(3, device="meta")
    query = stx.solve(stx.diag(inputs), inputs)
    assert stx.plan(query).cost() is not None
    monkeypatch.setattr(autotune, "perf_counter", no_clock)
    with pytest.raises(ValueError, match="concrete"):
        stx.plan(query, tune=stx.api.Tuning())


def test_infeasible_candidates_are_never_executed(monkeypatch):
    def forbidden(*args, **kwargs):
        raise AssertionError("infeasible work was executed")

    from structax.api import Plan

    monkeypatch.setattr(Plan, "_primal", forbidden)
    with stx.use_backend("numpy"), pytest.raises(stx.PlanningError):
        stx.plan(
            stx.solve(stx.diag(np.ones(8)), np.ones(8)),
            tune=stx.api.Tuning(),
            limits=stx.Limits(max_flops=0, max_stored_entries=0),
        )


def test_fft_calibration_prices_the_transform_it_executes(monkeypatch):
    from structax.api import calibrate

    transforms = []

    def clock(operation, **kwargs):
        result = operation()
        if np.iscomplexobj(result):
            transforms.append(result.shape)
            return 5.0
        return 1.0

    monkeypatch.setattr(calibrate, "measure", clock)
    size = 24
    with stx.use_backend("numpy"):
        target = stx.api.calibrate_hardware(backend="numpy", size=size)
        assert transforms == [(size**2,)]
        x = Value(transforms[0], np.dtype("float64"))
        with Builder((x,)) as builder:
            result = k.fft(x)
        work = builder.finish(result).work
    rate = dict(target.kernel_rates)["fft"]
    assert rate * (5.0 - target.depth_seconds) == pytest.approx(float(work.flops))


@pytest.mark.slow
def test_calibrated_cost_rank_correlation(record_property):
    predicted, observed = [], []
    with stx.use_backend("numpy"):
        target = stx.api.calibrate_hardware(backend="numpy", device="cpu", size=128, repeats=5)
        cases = []
        for family in ("diagonal", "circulant"):
            for size in (128, 8192, 131072):
                if family == "diagonal":
                    operator = stx.diag(np.linspace(1.0, 2.0, size))
                else:
                    column = np.zeros(size)
                    column[0], column[1], column[-1] = 3.0, -0.25, -0.25
                    operator = stx.circulant(column, stx.positive_definite)
                q = stx.solve(operator, np.ones(size))
                p = stx.plan(q, limits=stx.Limits(cost_model=target))
                cases.append(f"{family}-{size}")
                predicted.append(float(target_time(target, p._program.body, p._program.work)))
                expected = (
                    1 / np.linspace(1.0, 2.0, size)
                    if family == "diagonal"
                    else np.full(size, 1 / column.sum())
                )
                np.testing.assert_allclose(p(q), expected, rtol=1e-12)
                observed.append(measure(lambda: p(q), repeats=9, count=3))
    record_property("cases", cases)
    correlation = float(spearmanr(predicted, observed).statistic)
    record_property("spearman", correlation)
    record_property("predicted_seconds", predicted)
    record_property("measured_seconds", observed)
    print(f"Spearman={correlation:.3f}; predicted={predicted}; measured={observed}")
    assert correlation >= 0.75


def test_cyclic_reduction_depth_grows_logarithmically_and_prices_below_sweep():
    from structax.methods import CyclicReduction
    from structax.structures import block_tridiagonal

    target = stx.api.HardwareProfile(
        "parallel steps", flops_per_second=1e30, bytes_per_second=1e30, depth_seconds=1
    )
    depths = {"sweep": [], "parallel": []}
    with stx.use_backend("numpy"):
        for size in (8, 32):
            side = np.full((size - 1, 1, 1), -0.1)
            operator = block_tridiagonal(np.full((size, 1, 1), 2.0), side, upper=side)
            prices = []
            for name, method in (("sweep", None), ("parallel", CyclicReduction())):
                query = stx.solve(operator, np.ones(size), method=method)
                plan = stx.plan(query, limits=stx.Limits(max_dense_entries=0))
                work = plan._program.work
                depths[name].append(float(work.depth))
                prices.append(target_time(target, plan._program.body, work))
                assert plan.results(query).ok
            assert prices[1] < prices[0]
    assert depths["sweep"][1] > 2 * depths["sweep"][0]
    assert depths["parallel"][1] < 2 * depths["parallel"][0]


def test_iteration_depth_counts_local_work_even_for_identity_action():
    rhs = Value((4, 3), np.dtype("float32"))
    with Builder((rhs,)) as builder:
        k.conjugate_gradient(lambda v: v, rhs, rtol=1e-5, atol=0.0, max_iterations=8)
    instruction = next(i for i in builder.body if i.op == "conjugate_gradient")
    assert instruction.work.depth == 9


def test_static_planning_never_reads_clock_or_calibrates(monkeypatch):

    def forbidden(*args, **kwargs):
        raise AssertionError("static planning attempted measurement")

    monkeypatch.setattr("structax.planner.autotune.perf_counter", forbidden)
    monkeypatch.setattr("structax.api.entry.calibrate_hardware", forbidden)
    with stx.use_backend("numpy"):
        first = stx.solve(stx.diag(np.ones(17)), np.ones(17))
        second = stx.solve(stx.diag(np.full(17, 2.0)), np.zeros(17))
        assert stx.plan(first, tune=None) is stx.plan(second, tune=None)


def test_tuning_refuses_failed_results_and_invalid_controls():
    with stx.use_backend("numpy"):
        query = stx.solve(stx.diag(np.zeros(4)), np.ones(4))
        profile = stx.api.HardwareProfile("test", flops_per_second=1e9, bytes_per_second=1e9)
        with pytest.raises(ValueError, match="returned OK"):
            stx.plan(
                query, tune=stx.api.Tuning(candidates=1), limits=stx.Limits(cost_model=profile)
            )
        for options in ({"candidates": 0}, {"repeats": True}):
            with pytest.raises(ValueError, match="integer"):
                stx.plan(query, tune=stx.api.Tuning(**options))
