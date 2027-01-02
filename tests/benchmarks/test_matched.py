"""Controls for the isolated exact benchmark runner."""

import json
import sys
from pathlib import Path

import numpy as np
import pytest


@pytest.fixture
def matched(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2]))
    from benchmarks import matched

    return matched


@pytest.mark.parametrize(
    "wrong",
    [
        np.zeros(2),
        np.ones((1, 2)),
        np.ones(2, np.float32),
        np.array([1.0, np.nan]),
        np.array([np.inf, 1.0]),
    ],
)
def test_checks_every_gradient_entry(matched, wrong):
    reference = (1.0, (np.ones(2), np.ones(2)))
    with pytest.raises(AssertionError):
        matched.check((1.0, (np.ones(2), wrong)), reference)
    with pytest.raises(AssertionError):
        matched.check((1.0, (np.ones(2),)), reference)


def test_small_cpu_report(matched, monkeypatch, tmp_path, capsys):
    path = tmp_path / "results.json"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "matched",
            "--mode",
            "jax-cpu",
            "--cases",
            "expm",
            "logdet",
            "--repeat",
            "2",
            "--small",
            "--json",
            str(path),
            "--commit",
            "a" * 40,
        ],
    )
    matched.main()
    report = json.loads(path.read_text())
    assert report["metadata"]["commit"] == "a" * 40
    assert [g["case"] for g in report["results"]] == ["expm", "logdet"]
    output = capsys.readouterr().out
    for group in report["results"]:
        rows = group["rows"]
        assert len(rows) >= 2
        assert rows[0]["method"] == "structax"
        for row in rows:
            assert len(row["samples_ms"]) == 2
            assert row["warm_ms"] == np.median(row["samples_ms"]) > 0
            assert row["structax_over_method"] == rows[0]["warm_ms"] / row["warm_ms"]
            assert row["max_abs"] < 1e-10
            assert f"| {group['case']} | {row['method']} |" in output
