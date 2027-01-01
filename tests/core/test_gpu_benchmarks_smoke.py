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
    # The guide states the Kronecker overhead with and without residual checks.
    summary = section.split("Median first-call latency")[0]
    assert _overheads(summary) == {v: _overhead_range(times, v) for v in (True, False)}


def _tables(text):
    """Every Markdown table in `text`, as a list of rows keyed by column heading."""
    tables, lines = [], []
    for line in [*text.splitlines(), ""]:
        if line.startswith("|"):
            lines.append([cell.strip() for cell in line.strip().strip("|").split("|")])
        elif lines:
            head, _, *body = lines
            assert len(set(head)) == len(head) and {len(row) for row in body} == {len(head)}
            tables.append([dict(zip(head, row, strict=True)) for row in body])
            lines = []
    return tables


def _overheads(text):
    """Each `a–b% longer` claim, keyed by the `verify_residuals` value that follows it."""
    claim = r"(\d[\d.]*–\d[\d.]*)% longer(?:(?!% longer).)*?`verify_residuals=(True|False)`"
    prose = " ".join(text.split())
    found = re.findall(claim, prose)
    assert len(found) == prose.count("% longer") == len(dict(map(reversed, found)))
    # The claims share one sentence, which names their workloads and their baseline.
    (sentence,) = (part for part in re.split(r"(?<=\.) (?=[A-Z])", prose) if "% longer" in part)
    assert re.findall(r"\bthe (?:two )?([^,]+) workloads\b", sentence) == ["Kronecker"]
    (baseline,) = re.findall(r"% longer than (?:the )?(.+?) implementations\b", sentence)
    assert set(baseline.split()) - {"JAX"} == {"hand-written", "exact"}
    return {verify == "True": span for span, verify in found}


def _speedups(text):
    """Each `N× faster than X` claim, keyed by the implementation it names."""
    prose = " ".join(text.split())
    claim = r"(\d[\d.]*)× faster than (?:an? |the )?(PCG \+ SLQ|sequential scan|full rebuild)\b"
    found = re.findall(claim, prose)
    assert len(found) == prose.count("× faster") == len({name for _, name in found})
    return {name: ratio for ratio, name in found}


def _overhead_range(times, verify):
    """The smallest and largest Kronecker overhead over the exact baseline, in percent."""
    low, high = sorted(
        100 * (times[c, "jax", 0, verify] / times[c, "jax", 1, None] - 1)
        for c in ("product", "sum")
    )
    digits = ".0f" if high >= 10 else ".1f"
    return f"{low:{digits}}–{high:{digits}}"


def _first_call_paragraph(root):
    """The paragraph of the guide that states the first-call latency of every workload."""
    guide = (root / "docs/guide/benchmarks.md").read_text()
    section = guide.split("#### Warm timing summary\n")[1].split("\n### ")[0]
    (paragraph,) = (p for p in section.split("\n\n") if "first-call latency" in p)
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
    overheads = _overheads(section)
    assert True in overheads
    assert overheads == {verify: _overhead_range(times, verify) for verify in overheads}

    speedups = _speedups(section)
    assert len(speedups) == 3
    for name, case, index in (
        ("PCG + SLQ", "product", 2),
        ("sequential scan", "filter", 1),
        ("full rebuild", "stream", 2),
    ):
        ratio = times[case, "jax", index, None] / times[case, "jax", 0, True]
        assert speedups[name] == f"{ratio:.1f}"
    slq_error = 100 * errors["product", "jax", 2, None][1]
    assert re.findall(r"(\d[\d.]*)% SLQ error", prose) == [f"{slq_error:.4f}"]

    short = sorted(firsts[c, "jax", 0, True] / 1000 for c in ("product", "sum", "stream", "grad"))
    filter_first = firsts["filter", "jax", 0, True] / 1000
    (latency,) = (
        part
        for part in (section if guide is None else guide).split("\n\n")
        if "first-call latency" in part
    )
    assert "first-call latency" in prose and "first-call latency" in latency
    assert re.findall(r"(\d[\d.]*–\d[\d.]*) s\b", latency) == [f"{short[0]:.1f}–{short[-1]:.1f}"]
    assert re.findall(r"(?<![\d.–])(\d[\d.]*) s\b", latency) == [f"{filter_first:.1f}"]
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


def _bump(number):
    """Change the last digit of a printed number."""
    return number[:-1] + str((int(number[-1]) + 1) % 10)


def _each_number_changed(text, pattern):
    """Copies of `text`, each with one number inside one match of `pattern` changed."""
    for match in re.finditer(pattern, text, flags=re.M | re.S):
        for number in re.finditer(r"\d+(?:\.\d+)?", match[0]):
            start, stop = match.start() + number.start(), match.start() + number.end()
            yield text[:start] + _bump(number[0]) + text[stop:]


def _swapped(text, first, second):
    assert text.count(first) == text.count(second) == 1
    return text.replace(first, "\0").replace(second, first).replace("\0", second)


@pytest.mark.parametrize("page", ["README.md", "docs/index.md"])
def test_front_page_performance_rejects_every_changed_number(bench, page):
    root = Path(bench.__file__).resolve().parents[1]
    measured = _load_rtx3090_measurements(root)
    section = (root / page).read_text().split("## Performance\n")[1].split("\n## ")[0]
    guide = _first_call_paragraph(root)
    _check_front_page_performance(section, *measured, bench, guide=guide)
    cells = r"(?<=\|) [^|\n]*\|[^|\n]*\|[^|\n]*\|[^|\n]*\|$"  # every column after the workload
    wrong = [
        *_each_number_changed(section, cells),
        *_each_number_changed(section, r"\d[\d.]*–\d[\d.]*(?=% longer)"),
        *_each_number_changed(section, r"\d[\d.]*(?=×\s+faster)"),
        *_each_number_changed(section, r"\d[\d.]*(?=%\s+SLQ\s+error)"),
        *_each_number_changed(section, r"1\.1 s(?= at)|35 s(?= for)"),
    ]
    # Five defaults, five baselines, three alternatives, one dense size and ten line counts,
    # then two overheads, three speedups, one error and two CPU times.
    assert len(wrong) == 24 + 8
    for text in wrong:
        with pytest.raises(AssertionError):
            _check_front_page_performance(text, *measured, bench, guide=guide)
    latencies = list(_each_number_changed(guide, r"\d[\d.]*(?:–\d[\d.]*)?(?= s\b)"))
    assert len(latencies) == 3
    for text in latencies:
        with pytest.raises(AssertionError):
            _check_front_page_performance(section, *measured, bench, guide=text)


@pytest.mark.parametrize("page", ["README.md", "docs/index.md"])
def test_front_page_performance_rejects_swapped_labels(bench, page):
    root = Path(bench.__file__).resolve().parents[1]
    measured = _load_rtx3090_measurements(root)
    times = measured[0]
    section = (root / page).read_text().split("## Performance\n")[1].split("\n## ")[0]
    guide = _first_call_paragraph(root)
    _check_front_page_performance(section, *measured, bench, guide=guide)
    parallel, sequential = (f"{times['filter', 'jax', i, None]:.3f}" for i in (2, 1))
    eigh = f"{times['sum', 'jax', 1, None]:.3f} (Two eigh)"
    checked, unchecked = (_overhead_range(times, verify) for verify in (True, False))
    wrong = [
        _swapped(section, f"{parallel} (Parallel scan)", f"{sequential} (Sequential scan)"),
        _swapped(section, "(Parallel scan)", "(Sequential scan)"),
        _swapped(section, "Structax default (ms)", "Same method by hand (ms)"),
        _swapped(section, "| not timed |", "| not run (80 GB dense) |"),
        section.replace("| not timed |", f"| {eigh} |"),
        section.replace("| not run (80 GB dense) |", "| not timed |"),
        section.replace("| not run (80 GB dense) |", "| OOM (80 GB dense) |"),
        section.replace(f"{checked}% longer", f"{unchecked}% longer"),
        section.replace("(`verify_residuals=True`)", "(`verify_residuals=False`)"),
        section.replace("faster than full\nrebuild", "faster than a sequential scan"),
    ]
    for text in wrong:
        assert text != section
        with pytest.raises(AssertionError):
            _check_front_page_performance(text, *measured, bench, guide=guide)
    for stale in (guide.replace("first-call", "warm"), f"{guide}\n\n{guide}"):
        with pytest.raises((AssertionError, ValueError)):
            _check_front_page_performance(section, *measured, bench, guide=stale)


@pytest.mark.parametrize("page", ["README.md", "docs/index.md"])
@pytest.mark.parametrize(
    ("original", "changed"),
    [
        ("two Kronecker workloads", "Kalman and GP workloads"),
        ("hand-written exact", "PCG + SLQ approximate"),
    ],
)
def test_front_page_overhead_names_its_workload_and_baseline(bench, page, original, changed):
    root = Path(bench.__file__).resolve().parents[1]
    measured = _load_rtx3090_measurements(root)
    section = (root / page).read_text().split("## Performance\n")[1].split("\n## ")[0]
    guide = _first_call_paragraph(root)
    _check_front_page_performance(section, *measured, bench, guide=guide)
    assert section.count(original) == 1
    with pytest.raises(AssertionError):
        _check_front_page_performance(
            section.replace(original, changed), *measured, bench, guide=guide
        )


METHODS = {
    "product": ("Structax", "Woodbury", "PCG + SLQ"),
    "sum": ("Structax", "eigh"),
    "filter": ("Structax", "Sequential", "Parallel"),
    "stream": ("Structax", "Root update", "Rebuild"),
    "grad": ("Structax", "Woodbury + AD"),
}


def _printed_error(error):
    return f"{error:.2e}".replace("e-0", "e-") if error else "0"


def _guide_sources(bench):
    root = Path(bench.__file__).resolve().parents[1]
    raw = (root / "benchmarks/results/rtx3090.jsonl").read_text()
    guide = (root / "docs/guide/benchmarks.md").read_text()
    return guide, [json.loads(line) for line in raw.splitlines()]


def _check_guide_tables(guide, rows):
    """The guide's RTX 3090 tables restate every measured field, in the recorded order."""
    _, section = guide.split("## RTX 3090 benchmarks\n")
    results = {}
    for mode, heading in (
        ("jax", "#### JAX CUDA with `jax.jit`\n"),
        ("eager", "#### PyTorch CUDA eager (legacy)\n"),
    ):
        tables = _tables(section.split(heading)[1].split("\n###")[0])
        expected = [
            {
                "Workload": row["case"],
                "Method": METHODS[row["case"]][row["index"]],
                "Verify": "n/a"
                if row["verify_residuals"] is None
                else str(row["verify_residuals"]),
                "Warm ms": f"{row['warm_ms']:.3f}",
                "First ms": f"{row['first_ms']:.1f}",
                "Peak MiB": f"{row['peak_mib']:.3f}",
                "Relative error": ", ".join(map(_printed_error, row["errors"])),
                "JAX LOC": str(row["loc"]),
            }
            for row in rows
            if row["mode"] == mode
        ]
        assert len(expected) == 18 and tables[0] == expected
        results[mode] = tables
    # A legacy capture that fails has no warm time, only the time to the failure.
    failures = [row for row in rows if row["mode"] == "inductor"]
    assert len(failures) == 5 and not any("warm_ms" in row for row in failures)
    (attempts,) = results["eager"][1:]
    assert [(row["Structax call"], row["Median time to failure (ms)"]) for row in attempts] == [
        (row["case"], f"{row['attempted_ms']:.1f}") for row in failures
    ]
    for stated, row in zip(attempts, failures, strict=True):
        cause = re.match(r"`(?:\w+\.)*(\w+)`", stated["Capture failure"])[1]
        assert cause in row["failure"]

    warm = {
        (row["case"], row["mode"], row["verify_residuals"]): row["warm_ms"]
        for row in rows
        if row["mode"] != "inductor" and row["index"] == 0
    }
    _, checks = section.split("### What residual verification checks\n")
    (ratios,) = _tables(checks.split("\n### ")[0])
    assert [list(row.values())[1:] for row in ratios] == [
        [f"{warm[case, mode, True] / warm[case, mode, False]:.3f}×" for mode in ("jax", "eager")]
        for case in METHODS
    ]


def test_guide_tables_restate_every_measurement(bench):
    guide, rows = _guide_sources(bench)
    _check_guide_tables(guide, rows)
    for row in [row for row in rows if row["mode"] != "inductor"]:
        for key in ("warm_ms", "first_ms", "peak_mib", "errors", "loc"):
            value = row[key]
            row[key] = [1.5 * max(value, default=0) + 1.0] if key == "errors" else value + 1
            with pytest.raises(AssertionError):
                _check_guide_tables(guide, rows)
            row[key] = value
    for row in [row for row in rows if row["mode"] == "inductor"]:
        for key, other in (("attempted_ms", row["attempted_ms"] + 1), ("failure", "out of memory")):
            value, row[key] = row[key], other
            with pytest.raises(AssertionError):
                _check_guide_tables(guide, rows)
            row[key] = value
    for ratio in re.findall(r"\d\.\d{3}×", guide):
        with pytest.raises(AssertionError):
            _check_guide_tables(guide.replace(f" {ratio}", f" {_bump(ratio[:-1])}×"), rows)
    _check_guide_tables(guide, rows)


def _check_disclosures(guide, rows):
    """The guide names the exact revision, hardware and versions, and no private host."""
    _, section = guide.split("## RTX 3090 benchmarks\n")
    setup, _ = section.split("### How the calls were timed\n")
    setup = " ".join(setup.split())
    (commit,) = {row["commit"] for row in rows}
    (gpu,) = {row["gpu"] for row in rows}
    (structax,) = {row["structax_version"] for row in rows}
    versions = {
        mode: {row["version"] for row in rows if (row["mode"] == "jax") == (mode == "jax")}
        for mode in ("jax", "torch")
    }
    (jax_version,), (torch_version,) = versions["jax"], versions["torch"]
    assert set(re.findall(r"\b[0-9a-f]{40}\b", section)) == {commit}
    assert gpu in setup
    assert re.findall(r"Structax (\d+\.\d+\.\d+)", setup) == [structax]
    assert re.findall(r"JAX (\d+\.\d+\.\d+)", setup) == [jax_version]
    assert re.findall(r"PyTorch (\d+\.\d+\.\d+\+\w+)", setup) == [torch_version]
    # These PyTorch timings predate the supported minimum, and every heading says so.
    (minimum,) = re.findall(r"supported minimum of (\d+\.\d+)", setup)
    assert tuple(map(int, torch_version.split(".")[:2])) < tuple(map(int, minimum.split(".")))
    labels = re.findall(r"(?:^#+ |\| )(PyTorch CUDA[^|\n]*)", section, flags=re.M)
    assert len(labels) == 3 and all("legacy" in label for label in labels)
    assert f"torch=={torch_version}" in section
    assert not re.search(r"nvidia\d|\.ac\.uk|/vol/|/home/", guide)


def test_guide_disclosures(bench):
    guide, rows = _guide_sources(bench)
    _check_disclosures(guide, rows)
    commit, torch_version = rows[0]["commit"], rows[-1]["version"]
    for original, changed in (
        (commit, commit[:-1] + "0"),
        ("NVIDIA GeForce\nRTX 3090", "NVIDIA GeForce\nRTX 4090"),
        ("reports Structax 0.7.0", "reports Structax 0.8.0"),
        ("used\nJAX 0.12.1", "used\nJAX 0.13.0"),
        (f"PyTorch {torch_version}", "PyTorch 2.15.0+cu126"),
        ("supported minimum of 2.15", "supported minimum of 2.14"),
        ("PyTorch CUDA eager (legacy)", "PyTorch CUDA eager"),
        ("PyTorch CUDA (legacy eager)", "PyTorch CUDA (eager)"),
        ("on the benchmark host", "on `nvidia5`"),
    ):
        assert original in guide
        with pytest.raises(AssertionError):
            _check_disclosures(guide.replace(original, changed, 1), rows)


def _shared_front_page_text(page):
    """The introduction and the performance section, without the markup of one renderer."""
    intro = page.split("Structax is structured linear algebra", 1)[1].split("\n## ")[0]
    performance = page.split("## Performance\n")[1].split("\n## ")[0]
    text = re.sub(
        r"<picture>.*?</picture>|!\[[^\]]*\]\([^)]*\)", "", intro + performance, flags=re.S
    )
    text = re.sub(r"\]\([^)]*\)", "]", text)
    text = text.replace("{,}", ",").replace(r"\times", "×").replace("$", "")
    return " ".join(text.split())


def test_front_pages_agree(bench):
    root = Path(bench.__file__).resolve().parents[1]
    readme, home = ((root / name).read_text() for name in ("README.md", "docs/index.md"))
    assert _shared_front_page_text(readme) == _shared_front_page_text(home)
    guide = (root / "docs/guide/benchmarks.md").read_text()
    (summary,) = _tables(guide.split("#### Warm timing summary\n")[1].split("\n### ")[0])
    (table,) = _tables(readme.split("## Performance\n")[1].split("\n## ")[0])
    assert [row["Workload"] for row in table] == [row["Problem"] for row in summary]
    for original, changed in (
        ("20 Cholesky factor", "21 Cholesky factor"),
        ("order 16,384", "order 8,192"),
        ("They omit its status checks.", ""),
    ):
        assert original in _shared_front_page_text(readme)
        changed_page = home.replace(original, changed).replace("\\times 20$", "\\times 21$")
        assert _shared_front_page_text(readme) != _shared_front_page_text(changed_page)
