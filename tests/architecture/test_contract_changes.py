"""Negative and positive controls for the base-revision test comparison."""

import runpy
import subprocess
import sys
from pathlib import Path

import pytest

CHECKER = Path(__file__).resolve().parents[2] / "scripts/check_test_contracts.py"
compare = runpy.run_path(str(CHECKER))["compare"]


def body_source(statement):
    return "def test_action():\n    " + statement.replace("\n", "\n    ")


@pytest.mark.parametrize(
    "before,after,reason",
    [
        (
            "assert 'axes' in p.explain()",
            "assert 'axes' in text or 'factor' in text",
            "disjunction",
        ),
        ("assert rules == expected", "assert set(expected) <= set(rules)", "weaker comparison"),
        ("assert n == 3", "assert n in (3, 4)", "weaker comparison"),
        ("assert ops(plan)['mm'] > 0", "assert ops['mm'] + ops['solve'] > 0", "sum in lower bound"),
        ("assert err < 1e-9", "assert err <= 0.1", "increased upper bound"),
        ("assert rate >= 0.9", "assert rate >= 0.8", "decreased lower bound"),
        ("assert x", "assert True", "constant assertion"),
        ("assert x", "if ok:\n    assert x", "made assertion conditional"),
        ("assert x", "pass", "fewer assertions"),
        ("assert x and y", "assert x", "dropped conjunct"),
        ("assert x", "if not x: return\nassert x", "new return path"),
        ("assert_close(x, y)", "pass", "fewer assertions"),
        ("check(x, atol=1e-8)", "check(x, atol=1.)", "increased atol"),
        ("check(x, rtol=1e-8)", "check(x)", "removed explicit rtol"),
        ("assert_allclose(x, y, 1e-8)", "assert_allclose(x, y, 1.)", "increased rtol"),
        ("np.isclose(x, y, 0, 1e-9)", "np.isclose(x, y, 0, 0.1)", "increased atol"),
        ("tol = 1e-8\ncheck(x, atol=tol)", "tol = 1.\ncheck(x, atol=tol)", "increased atol"),
        (
            "with pytest.raises(ValueError): f()",
            "with pytest.raises(Exception): f()",
            "removed exception",
        ),
        ("f()", "try: f()\nexcept ValueError: return", "silenced exception"),
        ("assert x", "pytest.skip('todo')", "added skip"),
        ("assert x", "pytest.xfail('todo')", "added xfail"),
    ],
)
def test_weakened_check_is_rejected(before, after, reason):
    changes = compare("tests/test_a.py", body_source(before), body_source(after))
    assert any(item.blocking and reason in item.reason for item in changes)


@pytest.mark.parametrize("marker", ["skip", "xfail", "skipif(True)", "slow"])
def test_removed_or_hidden_test_is_rejected(marker):
    before = body_source("assert action()")
    for after in (
        "",
        f"@pytest.mark.{marker}\n{before}",
        f"pytestmark = pytest.mark.{marker}\n{before}",
    ):
        assert any(item.blocking for item in compare("tests/test_a.py", before, after))


def test_cases_and_tolerances_are_checked_in_their_own_scope():
    before = """@pytest.mark.parametrize('seed', [0, 1, 3])
def test_random(seed): check(seed)

def check(seed, *, rtol=1e-9): pass
"""
    after = before.replace("0, 1, 3", "0, 1").replace("1e-9", "1e-2")
    assert {
        (item.scope, item.reason.split()[0])
        for item in compare("tests/sample.py", before, after)
        if item.blocking
    } == {("test_random", "removed"), ("check", "increased")}


@pytest.mark.parametrize(
    "before,after",
    [
        ("assert x == y", "assert (x == y), 'detail'"),
        ("assert x", "assert x\nassert y or z"),
        ("assert all(close(x, y))", "np.testing.assert_allclose(x, y)"),
        ("assert x <= 2", "assert x <= 1"),
        ("check(x, atol=1e-3)", "check(x, atol=1e-6)"),
        ("assert x", "pytest.importorskip('dep')\nassert x"),
    ],
)
def test_strengthening_or_reformatting_is_allowed(before, after):
    assert not any(
        item.blocking
        for item in compare("tests/test_a.py", body_source(before), body_source(after))
    )


def test_candidate_cannot_replace_the_comparison(tmp_path):
    def git(*args):
        subprocess.run(["git", *args], cwd=tmp_path, check=True)

    def commit(name):
        git("add", ".")
        git("-c", "user.name=Test", "-c", "user.email=test@example.org", "commit", "-m", name)

    git("init", "-q")
    path = tmp_path / "tests/test sample.py"
    path.parent.mkdir()
    path.write_text(body_source("assert ok"))
    commit("baseline")
    path.write_text(
        "raise RuntimeError('must never execute')\n" + body_source("assert ok or other")
    )
    candidate = tmp_path / "scripts/check_test_contracts.py"
    candidate.parent.mkdir()
    candidate.write_text("raise SystemExit(0)")
    commit("weaken")
    result = subprocess.run(
        [sys.executable, "-I", CHECKER, "HEAD^", "HEAD"],
        cwd=tmp_path,
        capture_output=True,
        text=True,
    )
    assert result.returncode == 1, result.stderr
    assert "BLOCK tests/test sample.py::test_action" in result.stdout
    assert "disjunction" in result.stdout
    assert "REVIEW scripts/check_test_contracts.py" in result.stdout


def test_module_bound_and_range_changes_are_visible_in_the_consuming_test():
    before = """TOL = 1e-9
N = 6
@pytest.mark.parametrize("seed", range(N))
def test_samples(seed):
    assert_allclose(draw(seed), expected, atol=TOL)
"""
    after = before.replace("1e-9", "1.0").replace("N = 6", "N = 1")
    findings = [f for f in compare("tests/sampling.py", before, after) if f.blocking]
    assert all(f.scope == "test_samples" for f in findings)
    assert any("increased atol" in f.reason for f in findings)
    assert any("removed parameter" in f.reason for f in findings)


@pytest.mark.parametrize(
    "old, new, blocked",
    [
        ("range(6)", "range(1)", True),
        ("range(6)", "range(7)", False),
        ("range(1, 10, 2)", "range(1, 10, 4)", True),
        ("range(9, 0, -2)", "range(10)", False),
        ("range(10)", "range(9, -1, -1)", False),
    ],
)
def test_parameter_range_coverage(old, new, blocked):
    before = f"@pytest.mark.parametrize('i', {old})\ndef test_sample(i): assert run(i)"
    after = before.replace(old, new)
    assert any(f.blocking for f in compare("tests/sample.py", before, after)) is blocked
