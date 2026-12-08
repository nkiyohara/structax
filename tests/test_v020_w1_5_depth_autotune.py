"""Depth, device calibration, explicit tuning and versioned publication contracts."""

import importlib.util
import json
from dataclasses import FrozenInstanceError, replace
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from scipy.stats import spearmanr

import structax as sx
from structax import kernels as k
from structax.ir import Builder, Value
from structax.ir.trace import target_time
from structax.kernels.scans import semiseparable_associative_scan, semiseparable_scan
from structax.planner.autotune import measure

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "version_docs.py"
spec = importlib.util.spec_from_file_location("version_docs", SCRIPT)
version_docs = importlib.util.module_from_spec(spec)
spec.loader.exec_module(version_docs)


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
    profile = sx.TargetProfile(
        "parallel", flops_per_second=1e15, bytes_per_second=1e15, depth_seconds=1
    )

    def price(w):
        return profile.estimate(float(w.flops), 0, 1, depth=float(w.depth))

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
    profile = sx.TargetProfile(
        "classes",
        flops_per_second=1,
        bytes_per_second=10,
        depth_seconds=0.5,
        kernel_rates=(("gemv", 2), ("gemm", 10)),
    )
    same = replace(profile, kernel_rates=(("gemm", 10), ("gemv", 2)))
    assert profile == same and hash(profile) == hash(same)
    assert profile.estimate(12, 10, 1, depth=2, kernel_flops=(("gemm", 10), ("gemv", 2))) == 4
    with pytest.raises(FrozenInstanceError):
        profile.depth_seconds = 0
    for rates in ((("gemm", 0),), (("gemm", 1), ("gemm", 2)), (("fft", np.inf),)):
        with pytest.raises(ValueError):
            replace(profile, kernel_rates=rates)


@pytest.mark.parametrize("backend", ["numpy", "jax", "torch"])
def test_explicit_cpu_calibration(backend):
    if backend == "torch":
        pytest.importorskip("torch")
    profile = sx.calibrate_target(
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


def test_calibration_device_objects_and_active_default(monkeypatch):
    torch = pytest.importorskip("torch")

    seen = []
    original = torch.as_tensor

    def capture(*args, **kwargs):
        seen.append(kwargs["device"])
        return original(*args, **kwargs)

    monkeypatch.setattr(torch, "as_tensor", capture)
    with torch.device("cpu"):
        sx.calibrate_target(backend="torch", size=8, repeats=1)
    sx.calibrate_target(backend="torch", device=torch.device("cpu"), size=8, repeats=1)
    assert seen == [torch.device("cpu"), torch.device("cpu")]
    with jax.default_device(jax.devices("cpu")[0]):
        profile = sx.calibrate_target(backend="jax", size=8, repeats=1)
    assert profile.device == str(jax.devices("cpu")[0])
    sx.calibrate_target(backend="jax", device=jax.devices("cpu")[0], size=8, repeats=1)
    with pytest.raises(ValueError, match="NumPy"):
        sx.calibrate_target(backend="numpy", device="cuda", size=8)


def test_torch_cuda_calibration_and_tuning():
    torch = pytest.importorskip("torch")

    if not torch.cuda.is_available():
        pytest.skip("CUDA is unavailable or disabled for this CPU test run")
    profile = sx.calibrate_target(backend="torch", device="cuda:0", size=16, repeats=2)
    assert profile.device == "cuda:0"
    with sx.use_backend("torch"), torch.device("cuda:0"):
        default = sx.calibrate_target(backend="torch", size=16, repeats=1)
        assert default.device == "cuda:0"
        q = sx.solve(sx.diag(torch.arange(1.0, 9.0)), torch.ones(8))
        p = sx.plan(q, tune=True, tune_repeats=2, limits=sx.Limits(target=profile))
        assert p(q).value.is_cuda
        assert p.tuning.device == "cuda:0"


@pytest.mark.parametrize("backend", ["numpy", "jax", "torch"])
def test_tuning_selects_measured_fastest_feasible_policy(backend, record_property):
    if backend == "torch":
        torch = pytest.importorskip("torch")
    with sx.use_backend(backend):
        values = np.arange(1, 9, dtype=np.float32)
        update = np.ones((8, 2), dtype=np.float32) / 8
        rhs = np.ones(8, dtype=np.float32)
        if backend == "jax":
            values, update, rhs = map(jnp.asarray, (values, update, rhs))
        elif backend == "torch":
            values, update, rhs = map(torch.as_tensor, (values, update, rhs))
        query = sx.solve(sx.diag(values, sx.positive_definite) + sx.low_rank(update), rhs)
        target = sx.calibrate_target(
            backend=backend, device="cpu", dtype=np.float32, size=16, repeats=2
        )
        limits = sx.Limits(form=64, memory=10000, flops=10000, target=target)
        static = sx.plan(query, limits=limits)
        tuned = sx.plan(query, limits=limits, tune=True, tune_candidates=3, tune_repeats=3)
        assert sx.plan(query, limits=limits) is static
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
            t.work.flops <= limits.flops and t.work.memory <= limits.memory for t in measurements
        )
        expected = np.linalg.solve(np.diag(np.arange(1, 9)) + np.ones((8, 8)) / 32, np.ones(8))
        np.testing.assert_allclose(tuned(query).unwrap(), expected, rtol=1e-5)
        stages = tuned.telemetry
        assert {"plan", "factor", "check", "execute"} <= {stage.stage for stage in stages}
        assert any(stage.stage.startswith("solve") for stage in stages)
        assert stages[-1].seconds == best.seconds
        assert sum((t.work for t in static.telemetry), k.Work()) == static.program.work
        assert "depth" in str(tuned.cost()) and "Depth" in tuned.cost()._repr_html_()
        if backend == "jax":
            function = jax.jit(lambda b: tuned(sx.apply(query.operator, b)).value)
            np.testing.assert_allclose(function(rhs), expected, rtol=1e-5)


def test_automatic_calibration_and_tracing_rejection():
    with sx.use_backend("numpy"):
        query = sx.solve(sx.diag(np.array([2.0, 4.0])), np.ones(2))
        tuned = sx.plan(query, tune=True, tune_repeats=1, tune_candidates=1)
        assert isinstance(tuned.tuning.target, sx.TargetProfile)
        assert tuned.tuning.target.device == "cpu"
    with pytest.raises(ValueError, match="concrete"):
        jax.jit(
            lambda b: sx.plan(sx.solve(sx.diag(b), b), tune=True)(sx.solve(sx.diag(b), b)).value
        )(jnp.ones(2))


def test_infeasible_candidates_are_never_executed(monkeypatch):
    def forbidden(*args, **kwargs):
        raise AssertionError("infeasible work was executed")

    monkeypatch.setattr(sx.Plan, "_primal", forbidden)
    with sx.use_backend("numpy"), pytest.raises(sx.PlanningError):
        sx.plan(
            sx.solve(sx.diag(np.ones(8)), np.ones(8)),
            tune=True,
            limits=sx.Limits(flops=0, memory=0),
        )


def test_calibrated_cost_rank_correlation(record_property):
    predicted, observed = [], []
    with sx.use_backend("numpy"):
        target = sx.calibrate_target(backend="numpy", device="cpu", size=128, repeats=5)
        cases = []
        for family in ("diagonal", "circulant"):
            for size in (128, 8192, 131072):
                if family == "diagonal":
                    operator = sx.diag(np.linspace(1.0, 2.0, size))
                else:
                    column = np.zeros(size)
                    column[0], column[1], column[-1] = 3.0, -0.25, -0.25
                    operator = sx.circulant(column, sx.positive_definite)
                q = sx.solve(operator, np.ones(size))
                p = sx.plan(q, limits=sx.Limits(target=target))
                cases.append(f"{family}-{size}")
                predicted.append(float(target_time(target, p.program.body, p.program.work)))
                observed.append(measure(lambda: p(q).value, repeats=5))
    record_property("cases", cases)
    correlation = float(spearmanr(predicted, observed).statistic)
    record_property("spearman", correlation)
    record_property("predicted_seconds", predicted)
    record_property("measured_seconds", observed)
    print(f"Spearman={correlation:.3f}; predicted={predicted}; measured={observed}")
    assert correlation >= 0.75


def build(tmp_path, text):
    site = tmp_path / "build"
    site.mkdir(exist_ok=True)
    (site / "index.html").write_text(text)
    return site


def test_docs_main_only_updates_dev(tmp_path):
    output = tmp_path / "published"
    manifest = version_docs.assemble(build(tmp_path, "development"), output, ref="refs/heads/main")
    assert (output / "dev/index.html").read_text() == "development"
    assert not (output / "latest").exists()
    assert manifest["versions"][0]["version"] == "dev"
    assert "url=dev/" in (output / "index.html").read_text()
    with pytest.raises(ValueError, match="only"):
        version_docs.assemble(build(tmp_path, "invalid"), output, ref="main", version="0.2")


def test_docs_releases_backfill_preserve_and_freeze(tmp_path):
    output = tmp_path / "published"
    for ref, text in (
        ("v0.2.0", "release two"),
        ("main", "development"),
        ("v0.1.0", "release one"),
    ):
        version_docs.assemble(build(tmp_path, text), output, ref=ref)
    assert (output / "0.1/index.html").read_text() == "release one"
    assert (output / "0.2/index.html").read_text() == "release two"
    assert (output / "latest/index.html").read_text() == "release two"
    assert (output / "dev/index.html").read_text() == "development"
    assert "url=latest/" in (output / "index.html").read_text()
    manifest = json.loads((output / "versions.json").read_text())
    assert manifest["latest"] == "0.2"
    assert {v["version"] for v in manifest["versions"]} == {"0.1", "0.2", "dev"}
    version_docs.assemble(build(tmp_path, "patch"), output, ref="v0.2.1", version="0.2")
    assert (output / "latest/index.html").read_text() == "patch"
    with pytest.raises(ValueError, match="newer"):
        version_docs.assemble(build(tmp_path, "old"), output, ref="v0.2.0")


@pytest.mark.parametrize(
    "ref,version",
    [
        ("topic", None),
        ("refs/heads/v0.2.0", None),
        ("refs/tags/main", None),
        ("v0.2.0-rc1", None),
        ("v0.2.0", "../outside"),
        ("main", "latest"),
    ],
)
def test_docs_reject_invalid_destinations(ref, version):
    with pytest.raises(ValueError):
        version_docs.destination(ref, version)


def test_switcher_resolves_nested_pages_and_falls_back(tmp_path):
    import shutil
    import subprocess

    node = shutil.which("node")
    if node is None:
        pytest.skip("Node is needed to exercise the browser version selector")
    script = Path(__file__).resolve().parents[1] / "docs/javascripts/versions.js"
    harness = tmp_path / "switcher.cjs"
    harness.write_text(r"""
const fs = require("node:fs");
const vm = require("node:vm");
const assert = require("node:assert/strict");
async function check(exists) {
  let change, selected, destination;
  const requested = [];
  const context = {
    URL, Option: function(title, value) { this.value = value; },
    document$: {subscribe: callback => callback()},
    document: {
      currentScript: {src: "https://example.org/project/0.2/javascripts/versions.js"},
      readyState: "complete", getElementById: () => selected || null,
      querySelector: () => ({append: x => {assert.equal(selected, undefined); selected = x;}}),
      createElement: () => ({add: () => {}, setAttribute: () => {},
                             addEventListener: (_, cb) => {change = cb;}}),
    },
    window: {location: {pathname: "/project/0.2/guide/nested/", hash: "#section",
                         assign: x => {destination = x;}}},
    fetch: async (url, options) => {
      requested.push(url.href);
      return options ? {ok: exists} : {ok: true, json: async () => ({latest: "0.2",
        versions: [{version: "0.1", title: "0.1"}, {version: "0.2", title: "0.2"}]})};
    },
  };
  vm.runInNewContext(fs.readFileSync(process.argv[2], "utf8"), context);
  await new Promise(resolve => setImmediate(resolve));
  assert.equal(requested[0], "https://example.org/project/versions.json");
  selected.value = "0.1";
  await change();
  assert.equal(destination, exists
    ? "https://example.org/project/0.1/guide/nested/#section"
    : "https://example.org/project/0.1/");
}
check(true).then(() => check(false)).catch(error => {console.error(error); process.exit(1);});
""")
    subprocess.run([node, str(harness), str(script)], check=True, capture_output=True, text=True)


def test_cyclic_reduction_depth_grows_logarithmically_and_prices_below_sweep():
    from structax.structures.block_banded import CyclicReduction, block_tridiagonal

    target = sx.TargetProfile(
        "parallel steps", flops_per_second=1e30, bytes_per_second=1e30, depth_seconds=1
    )
    depths = {"sweep": [], "parallel": []}
    with sx.use_backend("numpy"):
        for size in (8, 32):
            side = np.full((size - 1, 1, 1), -0.1)
            operator = block_tridiagonal(side, np.full((size, 1, 1), 2.0), side)
            prices = []
            for name, method in (("sweep", None), ("parallel", CyclicReduction())):
                query = sx.solve(operator, np.ones(size), method=method)
                plan = sx.plan(query, limits=sx.Limits(form=0))
                work = plan.program.work
                depths[name].append(float(work.depth))
                prices.append(target_time(target, plan.program.body, work))
                assert plan(query).ok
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
    from structax import api

    def forbidden(*args, **kwargs):
        raise AssertionError("static planning attempted measurement")

    monkeypatch.setattr(api, "perf_counter", forbidden)
    monkeypatch.setattr(api, "calibrate_target", forbidden)
    with sx.use_backend("numpy"):
        first = sx.solve(sx.diag(np.ones(17)), np.ones(17))
        second = sx.solve(sx.diag(np.full(17, 2.0)), np.zeros(17))
        assert sx.plan(first, tune=False) is sx.plan(second, tune=False)


def test_tuning_refuses_failed_results_and_invalid_controls():
    with sx.use_backend("numpy"):
        query = sx.solve(sx.diag(np.zeros(4)), np.ones(4))
        profile = sx.TargetProfile("test", flops_per_second=1e9, bytes_per_second=1e9)
        with pytest.raises(ValueError, match="returned OK"):
            sx.plan(query, tune=True, tune_candidates=1, limits=sx.Limits(target=profile))
        for options in ({"tune_candidates": 0}, {"tune_repeats": True}):
            with pytest.raises(ValueError, match="integer"):
                sx.plan(query, tune=True, **options)
