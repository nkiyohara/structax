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


@pytest.mark.parametrize("case", ["product", "sum", "filter", "stream"])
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
    guide = (root / "docs/guide/frameworks-and-backends.md").read_text()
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

    for line in raw.read_text().splitlines():
        row = json.loads(line)
        index = row["index"]
        method = bench.CASES[row["case"]][index]
        assert row["loc"] == bench.loc(method)
        if row["mode"] == "inductor":
            continue
        expected.remove((row["mode"], row["case"], index, row["verify_residuals"]))
        assert np.isfinite(row["warm_ms"]) and row["warm_ms"] > 0
        assert row["errors"][0] < 1e-9
        if len(row["errors"]) == 2:
            assert row["errors"][1] < (0.01 if method is bench.pcg else 1e-9)
        timing = f"| {row['warm_ms']:.3f} | {row['first_ms']:.1f} |"
        assert any(
            timing in text and text.endswith(f"| {row['loc']} |") for text in guide.splitlines()
        )
    assert not expected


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
    }
    for line in raw.read_text().splitlines():
        row = json.loads(line)
        assert row["processes"] == len(row["samples"]) == 5
        if row["mode"] == "inductor":
            continue
        for key in ("warm_ms", "first_ms"):
            assert row[key] == sorted(sample[key] for sample in row["samples"])[2]
        times[row["case"], row["mode"], row["index"], row["verify_residuals"]] = row["warm_ms"]
    guide = (root / "docs/guide/frameworks-and-backends.md").read_text()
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
    assert matched == 4


def _check_front_page_performance(section, times, firsts, errors, bench):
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
    }
    spec_label = {
        "product": "Woodbury",
        "sum": "Two eigh",
        "filter": "Parallel scan",
        "stream": "Potter update",
    }
    general_index = {"product": 2, "sum": None, "filter": 1, "stream": 2}
    gen_label = {
        "product": "PCG + SLQ",
        "sum": None,
        "filter": "Sequential scan",
        "stream": "Full rebuild",
    }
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
            assert cells[3] == "not timed" and "\N{EM DASH}" not in cells[3]
        else:
            assert cells[3] == f"{times[case, 'jax', gen_idx, None]:.3f} ({gen_label[case]})"
        assert cells[4] == f"{bench.loc(methods[0])} / {bench.loc(methods[spec_idx])}"
        matched += 1
    assert matched == 4

    prose = " ".join(section.split())
    kron_default = sorted(
        100 * (times[c, "jax", 0, True] / times[c, "jax", 1, None] - 1) for c in ("product", "sum")
    )
    kron_off = sorted(
        100 * (times[c, "jax", 0, False] / times[c, "jax", 1, None] - 1) for c in ("product", "sum")
    )
    assert re.search(
        rf"On the two Kronecker workloads, Structax took "
        rf"(?<!\d){re.escape(f'{kron_default[0]:.0f}–{kron_default[1]:.0f}%')} longer "
        rf"than hand-written exact implementations with default residual checks "
        rf"\(`verify_residuals=True`\), and "
        rf"(?<!\d){re.escape(f'{kron_off[0]:.1f}–{kron_off[1]:.1f}%')} longer "
        rf"with `verify_residuals=False`",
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

    short_firsts = sorted(firsts[c, "jax", 0, True] / 1000 for c in ("product", "sum", "stream"))
    filter_first = firsts["filter", "jax", 0, True] / 1000
    assert "first-call latency" in prose
    assert re.search(
        rf"(?<!\d){re.escape(f'{short_firsts[0]:.1f}–{short_firsts[-1]:.1f} s')}", prose
    )
    assert re.search(rf"(?<!\d){re.escape(f'{filter_first:.1f} s')}", prose)
    assert re.search(r"(?<!\d)1\.4 s\b", prose) and re.search(r"(?<!\d)22 s\b", prose)


def test_front_page_performance_tables(bench):
    root = Path(bench.__file__).resolve().parents[1]
    times, firsts, errors = _load_rtx3090_measurements(root)
    for name in ("README.md", "docs/index.md"):
        section = (root / name).read_text().split("## Performance\n")[1].split("\n## ")[0]
        _check_front_page_performance(section, times, firsts, errors, bench)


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
    root = Path(bench.__file__).resolve().parents[1]
    times, firsts, errors = _load_rtx3090_measurements(root)
    section = (root / "README.md").read_text().split("## Performance\n")[1].split("\n## ")[0]
    assert original in section
    with pytest.raises(AssertionError):
        _check_front_page_performance(
            section.replace(original, corrupted, 1), times, firsts, errors, bench
        )
