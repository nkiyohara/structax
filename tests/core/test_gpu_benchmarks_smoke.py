"""CPU parity controls for the CUDA benchmark algorithms."""

import json
import re
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from scipy.linalg import hadamard


@pytest.fixture
def bench(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2]))
    from benchmarks import gpu_strong_baselines

    return gpu_strong_baselines


def test_algorithm_lines(bench):
    assert bench.loc(bench.spectral) == 6
    assert bench.loc(bench.noisy) == 3
    assert bench.loc(bench.pcg) == 41
    assert bench.loc(bench.kalman) == 3
    assert bench.loc(bench.associative) == 39
    assert bench.loc(bench.gp_grad) == 9
    assert bench.loc(bench.gp_woodbury_grad) == 11


@pytest.mark.parametrize("case", ["product", "sum", "filter", "stream", "grad"])
@pytest.mark.parametrize("backend", ["jax", pytest.param("torch", marks=pytest.mark.torch)])
def test_small_cases(bench, case, backend):
    xp = jnp if backend == "jax" else pytest.importorskip("torch")
    host = bench.inputs(case, small=True)
    expected = jax.tree.leaves(bench.reference(case, host))
    with jax.enable_x64():
        args = tuple(xp.asarray(x) for x in host)
        for method in bench.CASES[case]:
            extra = ()
            if method is bench.pcg:
                # A complete orthogonal probe basis makes the tiny trace exact.
                extra = (xp.asarray(hadamard(len(host[-1])).astype(float)),)
            for verify in (True, False) if method is bench.CASES[case][0] else (True,):
                actual = bench.bind(method, xp, verify)(*args, *extra)
                for value, target in zip(jax.tree.leaves(actual), expected, strict=True):
                    np.testing.assert_allclose(np.asarray(value), target, rtol=1e-9, atol=1e-10)


@pytest.mark.parametrize("case", ["product", "sum"])
def test_structured_plan(bench, case):
    with jax.enable_x64():
        plan = bench.CASES[case][0].explain(*bench.inputs(case))
    assert "separate_eigen_axes" in plan and "eigh" in plan
    assert "verify_residuals=True" in plan
    if case == "product":
        assert "woodbury" in plan
    else:
        assert "materialize_dense" not in plan


def test_published_measurements(bench):
    root = Path(bench.__file__).resolve().parents[1]
    raw = root / "benchmarks/results/rtx3090.jsonl"
    guide = (root / "docs/guide/benchmarks.md").read_text()
    pages = [(root / name).read_text() for name in ("README.md", "docs/index.md")]
    expected = set()
    for case, methods in bench.CASES.items():
        for mode in ("jax", "eager"):
            expected.add((mode, case, 0, False))
            for index in range(len(methods)):
                expected.add((mode, case, index, True if index == 0 else None))
        baseline = 2 if case == "filter" else 1
        pair = f"| {bench.loc(methods[0])} / {bench.loc(methods[baseline])} |"
        assert all(pair in page for page in pages)

    commits = set()
    for line in raw.read_text().splitlines():
        row = json.loads(line)
        index = row["index"]
        method = bench.CASES[row["case"]][index]
        assert row["loc"] == bench.loc(method)
        assert re.fullmatch(r"[0-9a-f]{40}", row["commit"])
        assert isinstance(row["structax_version"], str) and row["structax_version"]
        commits.add(row["commit"])
        if row["mode"] == "inductor":
            continue
        expected.remove((row["mode"], row["case"], index, row["verify_residuals"]))
        assert np.isfinite(row["warm_ms"]) and row["warm_ms"] > 0
        assert row["errors"][0] < 1e-9
        if len(row["errors"]) == 2:
            assert row["errors"][1] < (0.01 if method is bench.pcg else 1e-9)
        if len(row["errors"]) > 2:
            assert all(err < 1e-9 for err in row["errors"])
        timing = f"| {row['warm_ms']:.3f} | {row['first_ms']:.1f} |"
        assert any(
            timing in text and text.endswith(f"| {row['loc']} |") for text in guide.splitlines()
        )
    assert not expected
    assert len(commits) == 1
    commit = next(iter(commits))
    assert commit in guide
    assert all("#rtx-3090-benchmarks" in page for page in pages)


def test_grad_accuracy_does_not_mask_nan(bench):
    with jax.enable_x64():
        args = tuple(jnp.asarray(x) for x in bench.inputs("grad", small=True))
        val, (grad_d, grad_u) = bench.bind(bench.gp_grad, jnp, True)(*args)
        clean = bench.accuracy("grad", args, (val, (grad_d, grad_u)), jnp)
        assert clean[0] < 1e-9 and clean[1] < 1e-9
        corrupted_u = grad_u.at[0, 0].set(jnp.nan)
        bad = bench.accuracy("grad", args, (val, (grad_d, corrupted_u)), jnp)
        assert np.isnan(bad[1]) and not (bad[1] < 1e-9)
    runs = [
        dict(warm_ms=1.0, first_ms=10.0, peak_mib=5.0, errors=[0.0, 1e-16]),
        dict(warm_ms=2.0, first_ms=11.0, peak_mib=6.0, errors=[0.0, float("nan")]),
    ]
    summary = bench.summarize(runs)
    assert np.isnan(summary["errors"][1])


def _check_cpu_scaling(front_pages, guide, figure, record):
    """The front pages, the guide and the figure state the times in `record`."""
    from benchmarks.figure import scaling_figure

    assert record["dtype"] == "float64" and record["rank"] == 50
    assert record["repeat"] == {"structax": 5, "dense": 2}
    assert re.fullmatch(r"[0-9a-f]{40}", record["commit"]) and record["commit"] in guide
    assert f"JAX {record['jax_version']} and Python {record['python_version']}" in guide
    assert f"one core of an {record['cpu_model'].removesuffix(' 24-Core Processor')}" in guide
    structax, dense = record["seconds"]["structax"], record["seconds"]["dense"]
    for page in front_pages:
        prose = re.sub(r"[${}]", "", " ".join(page.split()))
        assert f"took {structax['1000000']:.2g} s at n = 1,000,000" in prose
        assert f"compared with {dense['16000']:.2g} s for dense JAX at n = 16,000" in prose
    for n in {*structax, *dense}:
        cells = [f"{1e3 * t[n]:,.1f}" if n in t else "not timed" for t in (structax, dense)]
        assert f"| {int(n):,} | {cells[0]} | {cells[1]} |" in guide
    assert figure == scaling_figure(record["seconds"])


def _cpu_scaling_sources(bench):
    root = Path(bench.__file__).resolve().parents[1]
    front_pages = [(root / name).read_text() for name in ("README.md", "docs/index.md")]
    guide = (root / "docs/guide/benchmarks.md").read_text()
    figure = (root / "docs/figures/scaling.svg").read_text()
    record = json.loads((root / "benchmarks/results/cpu_scaling.json").read_text())
    return front_pages, guide, figure, record


def test_cpu_scaling_measurements(bench):
    _check_cpu_scaling(*_cpu_scaling_sources(bench))


@pytest.mark.parametrize(("method", "n"), [("structax", "1000000"), ("dense", "16000")])
def test_cpu_scaling_rejects_other_times(bench, method, n):
    front_pages, guide, figure, record = _cpu_scaling_sources(bench)
    record["seconds"][method][n] *= 1.5
    with pytest.raises(AssertionError):
        _check_cpu_scaling(front_pages, guide, figure, record)


@pytest.mark.parametrize("stale", ["front page", "guide", "figure"])
def test_cpu_scaling_rejects_a_stale_source(bench, stale):
    front_pages, guide, figure, record = _cpu_scaling_sources(bench)
    seconds = record["seconds"]["dense"]["16000"]
    if stale == "front page":
        front_pages[1] = front_pages[1].replace(f"with {seconds:.2g} s", "with 22 s")
    elif stale == "guide":
        guide = guide.replace(f"{1e3 * seconds:,.1f}", "22,000.0")
    else:
        figure = figure.replace(f"{seconds:.2g} s at n = 16,000", "22 s at n = 16,000")
    with pytest.raises(AssertionError):
        _check_cpu_scaling(front_pages, guide, figure, record)


def test_process_summary(bench):
    runs = [
        dict(warm_ms=warm, first_ms=cold, peak_mib=peak, errors=[error, 0])
        for warm, cold, peak, error in [(1, 10, 9, 0.1), (7, 4, 6, 0.3), (8, 30, 7, 0.2)]
    ]
    result = bench.summarize(runs)
    assert result["processes"] == 3
    assert result["warm_ms"] == 7 and result["first_ms"] == 10
    assert result["peak_mib"] == 9 and result["errors"] == [0.3, 0]
    assert result["samples"] == runs


def _load_rtx3090_measurements(root):
    raw = root / "benchmarks/results/rtx3090.jsonl"
    times, firsts, errors = {}, {}, {}
    for line in raw.read_text().splitlines():
        row = json.loads(line)
        assert row["processes"] == len(row["samples"]) == 5
        if row["mode"] == "inductor":
            continue
        for key in ("warm_ms", "first_ms"):
            assert row[key] == sorted(sample[key] for sample in row["samples"])[2]
        slot = (row["case"], row["mode"], row["index"], row["verify_residuals"])
        times[slot] = row["warm_ms"]
        firsts[slot] = row["first_ms"]
        errors[slot] = row["errors"]
    return times, firsts, errors


def test_headline_timings_and_labels(bench):
    root = Path(bench.__file__).resolve().parents[1]
    raw = root / "benchmarks/results/rtx3090.jsonl"
    times = {}
    labels = {
        "product": "Kronecker product",
        "sum": "Kronecker sum",
        "filter": "Four-state Kalman filter",
        "stream": "Online Gaussian",
        "grad": "Diagonal + rank-20 GP NLL",
    }
    for line in raw.read_text().splitlines():
        row = json.loads(line)
        assert row["processes"] == len(row["samples"]) == 5
        if row["mode"] == "inductor":
            continue
        for key in ("warm_ms", "first_ms"):
            assert row[key] == sorted(sample[key] for sample in row["samples"])[2]
        times[row["case"], row["mode"], row["index"], row["verify_residuals"]] = row["warm_ms"]
    guide = (root / "docs/guide/benchmarks.md").read_text()
    section = guide.split("#### Warm timing summary\n")[1].split("\n### ")[0]
    assert (
        "Structax default / Structax with residual verification off / hand-written baseline"
        in " ".join(section.split())
    )
    matched = 0
    for case, methods in bench.CASES.items():
        index = 2 if case == "filter" else 1
        cells = []
        for mode in ("jax", "eager"):
            keys = [(0, True), (0, False), (index, None)]
            cells.append(" / ".join(f"{times[case, mode, i, v]:.3f}" for i, v in keys))
        cells.append(f"{bench.loc(methods[0])} / {bench.loc(methods[index])}")
        rows = [line for line in section.splitlines() if line.startswith(f"| {labels[case]}")]
        assert len(rows) == 1 and rows[0].endswith("| " + " | ".join(cells) + " |")
        matched += 1
    assert matched == 5
    # The guide alone states the unchecked Kronecker overhead.
    kron_off = sorted(
        100 * (times[c, "jax", 0, False] / times[c, "jax", 1, None] - 1) for c in ("product", "sum")
    )
    unchecked = f"{kron_off[0]:.1f}–{kron_off[1]:.1f}% longer with `verify_residuals=False`"
    assert re.search(rf"(?<!\d){re.escape(unchecked)}", " ".join(section.split()))


def _first_call_paragraph(root):
    """The paragraph of the guide that states the first-call latency of every workload."""
    guide = (root / "docs/guide/benchmarks.md").read_text()
    section = guide.split("#### Warm timing summary\n")[1].split("\n### ")[0]
    (paragraph,) = (p for p in section.split("\n\n") if p.startswith("Median first-call latency"))
    return paragraph


def _check_front_page_performance(section, times, firsts, errors, bench, guide=None):
    """Check a front page's performance section against the measurements.

    `guide` is the paragraph that states the first-call latency, when `section` links to
    it instead of stating it.
    """
    header = (
        "| Workload | Structax default (ms) | Same method by hand (ms) "
        "| General alternative (ms) | JAX LOC |"
    )
    assert section.splitlines().count(header) == 1
    labels = {
        "product": "Kronecker product",
        "sum": "Kronecker sum",
        "filter": "Four-state Kalman filter",
        "stream": "Online Gaussian",
        "grad": "Diagonal + rank-20 GP NLL",
    }
    spec_label = {
        "product": "Woodbury",
        "sum": "Two eigh",
        "filter": "Parallel scan",
        "stream": "Potter update",
        "grad": "Woodbury + AD",
    }
    general_index = {"product": 2, "sum": None, "filter": 1, "stream": 2, "grad": None}
    gen_label = {
        "product": "PCG + SLQ",
        "sum": None,
        "filter": "Sequential scan",
        "stream": "Full rebuild",
        "grad": None,
    }
    none_label = {"sum": "not timed", "grad": "not run (80 GB dense)"}
    matched = 0
    for case, methods in bench.CASES.items():
        spec_idx = 2 if case == "filter" else 1
        rows = [line for line in section.splitlines() if line.startswith(f"| {labels[case]}")]
        assert len(rows) == 1
        cells = [cell.strip() for cell in rows[0].strip().strip("|").split("|")]
        assert len(cells) == 5
        assert cells[1] == f"{times[case, 'jax', 0, True]:.3f}"
        assert cells[2] == f"{times[case, 'jax', spec_idx, None]:.3f} ({spec_label[case]})"
        gen_idx = general_index[case]
        if gen_idx is None:
            assert cells[3] == none_label[case] and "\N{EM DASH}" not in cells[3]
        else:
            assert cells[3] == f"{times[case, 'jax', gen_idx, None]:.3f} ({gen_label[case]})"
        assert cells[4] == f"{bench.loc(methods[0])} / {bench.loc(methods[spec_idx])}"
        matched += 1
    assert matched == 5

    prose = " ".join(section.split())
    kron_default = sorted(
        100 * (times[c, "jax", 0, True] / times[c, "jax", 1, None] - 1) for c in ("product", "sum")
    )
    kd_fmt = ".0f" if kron_default[1] >= 10 else ".1f"
    kd_range = f"{kron_default[0]:{kd_fmt}}–{kron_default[1]:{kd_fmt}}%"
    assert re.search(
        rf"On the two Kronecker workloads, Structax took "
        rf"(?<!\d){re.escape(kd_range)} longer "
        rf"than hand-written exact implementations with default residual checks "
        rf"\(`verify_residuals=True`\)",
        prose,
    )

    pcg_speedup = times["product", "jax", 2, None] / times["product", "jax", 0, True]
    slq_err_pct = 100 * errors["product", "jax", 2, None][1]
    filter_speedup = times["filter", "jax", 1, None] / times["filter", "jax", 0, True]
    stream_speedup = times["stream", "jax", 2, None] / times["stream", "jax", 0, True]
    assert re.search(rf"(?<!\d){re.escape(f'{pcg_speedup:.1f}× faster')} than PCG \+ SLQ", prose)
    assert re.search(rf"(?<!\d){re.escape(f'{slq_err_pct:.4f}% SLQ error')}", prose)
    assert re.search(
        rf"(?<!\d){re.escape(f'{filter_speedup:.1f}× faster')} than a sequential scan", prose
    )
    assert re.search(
        rf"(?<!\d){re.escape(f'{stream_speedup:.1f}× faster')} than full rebuild", prose
    )

    short_firsts = sorted(
        firsts[c, "jax", 0, True] / 1000 for c in ("product", "sum", "stream", "grad")
    )
    filter_first = firsts["filter", "jax", 0, True] / 1000
    latency = prose if guide is None else " ".join(guide.split())
    assert "first-call latency" in prose and "first-call latency" in latency
    assert re.search(
        rf"(?<!\d){re.escape(f'{short_firsts[0]:.1f}–{short_firsts[-1]:.1f} s')}", latency
    )
    assert re.search(rf"(?<!\d){re.escape(f'{filter_first:.1f} s')}", latency)
    assert re.search(r"(?<!\d)1\.1 s\b", prose) and re.search(r"(?<!\d)35 s\b", prose)


def _legacy_v05_front_page_fixture(bench):
    times = {
        ("product", "jax", 0, True): 15.193,
        ("product", "jax", 0, False): 13.927,
        ("product", "jax", 1, None): 13.161,
        ("product", "jax", 2, None): 32.350,
        ("sum", "jax", 0, True): 14.540,
        ("sum", "jax", 0, False): 12.692,
        ("sum", "jax", 1, None): 12.395,
        ("filter", "jax", 0, True): 20.227,
        ("filter", "jax", 0, False): 21.892,
        ("filter", "jax", 1, None): 415.713,
        ("filter", "jax", 2, None): 9.734,
        ("stream", "jax", 0, True): 15.449,
        ("stream", "jax", 0, False): 15.530,
        ("stream", "jax", 1, None): 4.974,
        ("stream", "jax", 2, None): 60.372,
        ("grad", "jax", 0, True): 3.922,
        ("grad", "jax", 0, False): 3.623,
        ("grad", "jax", 1, None): 2.085,
    }
    firsts = {
        ("product", "jax", 0, True): 4350.6,
        ("sum", "jax", 0, True): 2806.2,
        ("filter", "jax", 0, True): 133735.0,
        ("stream", "jax", 0, True): 2482.4,
        ("grad", "jax", 0, True): 3682.2,
    }
    errors = {("product", "jax", 2, None): [9.11e-16, 0.0003941316965377917]}
    loc = {
        c: f"{bench.loc(m[0])} / {bench.loc(m[2 if c == 'filter' else 1])}"
        for c, m in bench.CASES.items()
    }
    section = (
        "On one CPU core, 1.1 s vs 35 s.\n\n"
        "| Workload | Structax default (ms) | Same method by hand (ms) "
        "| General alternative (ms) | JAX LOC |\n"
        "|---|---:|---:|---:|---:|\n"
        f"| Kronecker product + noise + rank 16, order 16,384 | 15.193 "
        f"| 13.161 (Woodbury) | 32.350 (PCG + SLQ) | {loc['product']} |\n"
        f"| Kronecker sum, order 16,384 | 14.540 | 12.395 (Two eigh) | not timed | {loc['sum']} |\n"
        f"| Four-state Kalman filter, 16,384 steps | 20.227 "
        f"| 9.734 (Parallel scan) | 415.713 (Sequential scan) | {loc['filter']} |\n"
        f"| Online Gaussian, 128 updates in 256 dimensions | 15.449 "
        f"| 4.974 (Potter update) | 60.372 (Full rebuild) | {loc['stream']} |\n"
        f"| Diagonal + rank-20 GP NLL + `jax.grad`, order 100,000 | 3.922 "
        f"| 2.085 (Woodbury + AD) | not run (80 GB dense) | {loc['grad']} |\n\n"
        "On the two Kronecker workloads, Structax took 15–17% longer than hand-written exact\n"
        "implementations with default residual checks (`verify_residuals=True`), and 2.4–5.8%\n"
        "longer with `verify_residuals=False`. Structax was 2.1× faster than PCG + SLQ\n"
        "(0.0394% SLQ error), 20.6× faster than a sequential scan, and 3.9× faster than full "
        "rebuild.\n\n"
        "Median default first-call latency was 2.5–4.4 s on the shorter workloads and 133.7 s "
        "on the filter.\n"
    )
    return section, times, firsts, errors


def test_front_page_performance_tables(bench):
    root = Path(bench.__file__).resolve().parents[1]
    times, firsts, errors = _load_rtx3090_measurements(root)
    for name in ("README.md", "docs/index.md"):
        section = (root / name).read_text().split("## Performance\n")[1].split("\n## ")[0]
        _check_front_page_performance(
            section, times, firsts, errors, bench, guide=_first_call_paragraph(root)
        )


@pytest.mark.parametrize(
    ("original", "corrupted"),
    [
        ("| 15.193 |", "| 15.194 |"),
        (
            "| 9.734 (Parallel scan) | 415.713 (Sequential scan) |",
            "| 415.713 (Sequential scan) | 9.734 (Parallel scan) |",
        ),
        (
            "| 9.734 (Parallel scan) | 415.713 (Sequential scan) |",
            "| 9.734 (Sequential scan) | 415.713 (Parallel scan) |",
        ),
        (
            "| Workload | Structax default (ms) | Same method by hand (ms) "
            "| General alternative (ms) | JAX LOC |",
            "| Workload | Same method by hand (ms) | Structax default (ms) "
            "| General alternative (ms) | JAX LOC |",
        ),
        ("| not timed |", "| 12.395 (Two eigh) |"),
        ("133.7 s", "13.7 s"),
        ("2.1× faster", "12.1× faster"),
        (
            "15–17% longer than hand-written exact\n"
            "implementations with default residual checks (`verify_residuals=True`), and "
            "2.4–5.8%\nlonger with `verify_residuals=False`",
            "2.4–5.8% longer than hand-written exact\n"
            "implementations with default residual checks (`verify_residuals=True`), and "
            "15–17%\nlonger with `verify_residuals=False`",
        ),
    ],
)
def test_front_page_performance_mutation_control(bench, original, corrupted):
    section, times, firsts, errors = _legacy_v05_front_page_fixture(bench)
    _check_front_page_performance(section, times, firsts, errors, bench)
    assert original in section
    with pytest.raises(AssertionError):
        _check_front_page_performance(
            section.replace(original, corrupted, 1), times, firsts, errors, bench
        )


@pytest.mark.parametrize(
    ("original", "corrupted"),
    [
        ("| 13.101 |", "| 13.102 |"),
        ("| 3.922 |", "| 3.923 |"),
        (
            "| 3.420 (Parallel scan) | 507.880 (Sequential scan) |",
            "| 507.880 (Sequential scan) | 3.420 (Parallel scan) |",
        ),
        (
            "| 3.420 (Parallel scan) | 507.880 (Sequential scan) |",
            "| 3.420 (Sequential scan) | 507.880 (Parallel scan) |",
        ),
        (
            "| Workload | Structax default (ms) | Same method by hand (ms) "
            "| General alternative (ms) | JAX LOC |",
            "| Workload | Same method by hand (ms) | Structax default (ms) "
            "| General alternative (ms) | JAX LOC |",
        ),
        ("| not timed |", "| 12.325 (Two eigh) |"),
        ("| OOM (80 GB dense) |", "| not timed |"),
        ("| not run (80 GB dense) |", "| OOM (80 GB dense) |"),
        ("4.7 s", "14.7 s"),
        ("2.0× faster", "12.0× faster"),
        (
            "0.5–0.9% longer than hand-written exact\n"
            "implementations with default residual checks (`verify_residuals=True`), and "
            "2.2–2.3%\nlonger with `verify_residuals=False`",
            "2.2–2.3% longer than hand-written exact\n"
            "implementations with default residual checks (`verify_residuals=True`), and "
            "0.5–0.9%\nlonger with `verify_residuals=False`",
        ),
    ],
)
def test_front_page_performance_current_mutation_control(bench, original, corrupted):
    root = Path(bench.__file__).resolve().parents[1]
    times, firsts, errors = _load_rtx3090_measurements(root)
    section = (root / "README.md").read_text().split("## Performance\n")[1].split("\n## ")[0]
    guide = _first_call_paragraph(root)
    _check_front_page_performance(section, times, firsts, errors, bench, guide=guide)
    target = "| not run (80 GB dense) |" if original == "| OOM (80 GB dense) |" else original
    if original.startswith("0.5–0.9%"):
        # The front pages state only the checked overhead; the guide states the other.
        target = original.split(", and ")[0]
    # Apply the v0.7 misprints and swaps to the corresponding 3c1d0ff6 measurements.
    stale = target
    for old, new in (
        ("13.101", "13.115"),
        ("13.102", "13.116"),
        ("3.922", "3.941"),
        ("3.923", "3.942"),
        ("3.420", "3.870"),
        ("507.880", "507.575"),
        ("12.325", "12.332"),
        ("4.7 s", "4.8 s"),
        ("2.2–2.3%", "1.5–2.4%"),
    ):
        target = target.replace(old, new)
        corrupted = corrupted.replace(old, new)
    # The guide states the first-call latency, and the front page everything else.
    assert (target in section) != (target in guide)
    if target != stale:
        with pytest.raises(AssertionError):
            _check_front_page_performance(
                section.replace(target, stale, 1),
                times,
                firsts,
                errors,
                bench,
                guide=guide.replace(target, stale, 1),
            )
    with pytest.raises(AssertionError):
        _check_front_page_performance(
            section.replace(target, corrupted, 1),
            times,
            firsts,
            errors,
            bench,
            guide=guide.replace(target, corrupted, 1),
        )
