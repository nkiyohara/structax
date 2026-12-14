"""Exercise Lean implications, exact witnesses and their links to the selected SSA."""

import subprocess
from fractions import Fraction
from pathlib import Path

import numpy as np
import pytest

import structax as stx
from structax.interop import lean
from structax.interop.lean import _bounds, _checked

ROOT = Path(__file__).resolve().parents[2] / "lean"


def test_solve_and_product_implications(lean_library):
    source = ROOT.parent / "tests/fixtures/proofs/ErrorBounds.lean"
    check = subprocess.run(
        ["lake", "env", "lean", "-DwarningAsError=true", str(source)],
        cwd=ROOT,
        text=True,
        capture_output=True,
        timeout=90,
    )
    assert check.returncode == 0, check.stdout + check.stderr
    assert not check.stderr and not check.stdout


@pytest.mark.slow
@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_returned_bits_bound_the_actual_error_after_reload(dtype, lean_library, tmp_path):
    with stx.use_backend("numpy"):
        d = np.array([-3, 3], dtype)
        b = np.array([[1, 0, 2], [2, 0, 1]], dtype)
        query = stx.solve(stx.diag(d), b)
        path = tmp_path / "diagonal.json"
        stx.serialization.save_plan(stx.plan(query), path)
        restored = stx.serialization.load_plan(path)
        (obligation,) = lean.prove(restored).coverage.bounds
        checked = lean.CheckedDiagonalSolve(restored, lean_root=ROOT)
        assert checked.source == obligation.source
        assert "theorem bounded : Bounds entry status" in checked.source
        first = checked.run(query)
        assert first.fingerprint == checked.fingerprint
        (result,) = first.results
        (columns,) = first.bounds
        np.testing.assert_array_equal(result.status, [0, 0, 0])
        assert columns[1].residual_squared == columns[1].forward_squared == 0
        for j in (0, 2):
            bound = columns[j]
            assert (bound.factor_slots, bound.rhs_slot, bound.column) == ((0,), 1, j)
            assert bound.inverse_norm == Fraction(1, 3)
            # Equal absolute diagonal entries make this forward bound sharp.
            error = sum(
                (Fraction(float(result.value[i, j])) - Fraction(int(b[i, j]), int(d[i]))) ** 2
                for i in range(2)
            )
            assert error > 0
            assert bound.forward_squared == error
            assert bound.residual_squared == 9 * error
            assert 0 < bound.joint_backward < Fraction(1, 1000)

        b[0, 0] = np.inf
        with np.errstate(invalid="ignore"):
            second = checked.run(query)
        np.testing.assert_array_equal(second.results[0].status, [2, 0, 0])
        assert second.bounds[0] == (None, columns[1], columns[2])
        d[1] = 0
        b[0, 0] = 1
        assert checked.run(query).bounds == ((None, None, None),)


@pytest.mark.slow
def test_shared_bounds_require_identical_operands_and_output(lean_library, monkeypatch):
    with stx.use_backend("numpy"):
        d = np.array([3.0, 5.0])
        b = np.ones((2, 2))
        q = stx.solve(stx.diag(d), b)
        r = stx.solve(stx.diag(d), b.copy())
        queries = (q, q, r, stx.diag(d) @ b)
        plan = lean.plan(queries, outputs=(0, 1, 2), lean_root=ROOT)
        assert plan.rational_entries == 2 * b.size
        assert plan.source.count("theorem bounded :") == 2
        assert "namespace Output0_1" in plan.source and "namespace Output2" in plan.source
        calls = []
        original = _bounds.Diagonal.check

        def observe(self, slot, j, rhs, answer):
            calls.append((self.slots, slot, j))
            return original(self, slot, j, rhs, answer)

        monkeypatch.setattr(_bounds.Diagonal, "check", observe)
        run = plan.run(queries)
        assert calls == [((0,), 1, 0), ((0,), 1, 1), ((0,), 2, 0), ((0,), 2, 1)]
        first, reused, separate, ordinary = run.bounds
        assert first is reused and ordinary is None
        assert separate[0].rhs_slot == 2 and first[0].rhs_slot == 1
        assert separate[0].forward_squared == first[0].forward_squared > 0
        np.testing.assert_array_equal(run.results[3].value, d[:, None] * b)


@pytest.mark.slow
@pytest.mark.parametrize(
    ("original", "replacement", "failure"),
    [
        ("Term.expand v0", "v0", r"Shape\.matrix\.broadcast Shape\.vector"),
        ("theorem bounded :", "theorem bounded (h : False) :", "False → Bounds entry status"),
        ("bounds_of_solve checked", "bounds_of_solve", "Solves"),
        ("⟨0, by decide⟩ : Fin 1", "⟨1, by decide⟩ : Fin 1", "decide"),
    ],
    ids=["broadcast", "premise", "implication", "index"],
)
def test_lean_rejects_broken_term_or_implication(
    lean_library, monkeypatch, original, replacement, failure
):
    emit = _checked.solve_source

    def broken(layout, program):
        source = emit(layout, program)
        assert source.count(original) == 1
        return source.replace(original, replacement)

    monkeypatch.setattr(_checked, "solve_source", broken)
    with stx.use_backend("numpy"):
        q = stx.solve(stx.diag(np.array([2.0, 3.0])), np.ones((2, 2)))
        with pytest.raises(_checked.ProofRejected, match=failure):
            lean.CheckedDiagonalSolve(stx.plan(q), lean_root=ROOT)


@pytest.mark.slow
def test_diagonal_product_keeps_multiplicity_in_the_original_system(lean_library):
    with stx.use_backend("numpy"):
        left = np.array([1.1, 3.5])
        right = np.array([3.1, -1.05])
        d, e = stx.diag(left), stx.diag(right)
        b = np.array([[1.0, 2.0], [3.0, 4.0]])
        q = stx.solve(d @ e @ d, b)
        checked = lean.plan(q, lean_root=ROOT)
        assert checked.source.count("Term.protectedDiagonal") == 2
        assert "⟨[⟨0, by decide⟩, ⟨1, by decide⟩, ⟨0, by decide⟩], program.eval⟩" in checked.source
        run = checked.run(q)
        answer = run.results[0]
        np.testing.assert_array_equal(answer.status, [0, 0])
        coeff = [Fraction(x) ** 2 * Fraction(y) for x, y in zip(left, right, strict=True)]
        assert coeff[0] != Fraction(left[0] * right[0] * left[0])
        for j, bound in enumerate(run.bounds[0]):
            assert bound.factor_slots == (0, 1, 0) and bound.rhs_slot == 2
            x = [Fraction(v) for v in answer.value[:, j]]
            assert bound.residual_squared == sum(
                (a * x[i] - Fraction(b[i, j])) ** 2 for i, a in enumerate(coeff)
            )
            error = sum((x[i] - Fraction(b[i, j]) / a) ** 2 for i, a in enumerate(coeff))
            assert 0 < error <= bound.forward_squared
            assert bound.inverse_norm == 1 / min(map(abs, coeff))

        for shared, other in (([0.0, 3.5], right), (left, [0.0, 1.0])):
            a, c = stx.diag(np.array(shared)), stx.diag(np.array(other))
            singular = checked.run(stx.solve(a @ c @ a, b))
            assert singular.bounds == ((None, None),)
            np.testing.assert_array_equal(singular.results[0].status, [2, 2])


@pytest.mark.slow
@pytest.mark.parametrize(
    ("before", "after", "failure"),
    [
        (
            "[⟨0, by decide⟩, ⟨1, by decide⟩, ⟨0, by decide⟩]",
            "[⟨0, by decide⟩, ⟨1, by decide⟩]",
            "unsolved goals",
        ),
        ("if valid ⟨1, by decide⟩ then", "if valid ⟨0, by decide⟩ then", "grind"),
        (
            "[⟨0, by decide⟩, ⟨1, by decide⟩, ⟨0, by decide⟩]",
            "[⟨1, by decide⟩, ⟨0, by decide⟩, ⟨0, by decide⟩]",
            "type mismatch",
        ),
    ],
    ids=["multiplicity", "guard", "order"],
)
def test_query_factors_and_guards_are_bound_independently(
    lean_library, monkeypatch, before, after, failure
):
    emit = _checked.solve_source

    def changed(layout, program):
        source = emit(layout, program)
        assert source.count(before) == 1
        return source.replace(before, after)

    monkeypatch.setattr(_checked, "solve_source", changed)
    with stx.use_backend("numpy"):
        d, e = stx.diag(np.array([3.0])), stx.diag(np.array([2.0]))
        q = stx.solve(d @ e @ d, np.ones((1, 1)))
        with pytest.raises(_checked.ProofRejected, match=f"(?i){failure}"):
            lean.CheckedDiagonalSolve(stx.plan(q), lean_root=ROOT)


def test_bound_coverage_records_emission_and_per_root_gaps(monkeypatch):
    def forbidden(*args, **kwargs):
        pytest.fail("export must leave the Lean check and execution to the caller")

    monkeypatch.setattr(_checked, "_check", forbidden)
    monkeypatch.setattr(_checked, "run", forbidden)
    with stx.use_backend("numpy"):
        d = stx.diag(np.array([2.0, 5.0]))
        b = np.ones((2, 3))
        q = stx.solve(d, b)
        plan = stx.plan((d @ b, q))
        coverage = lean.prove(plan).coverage
        (bound,) = coverage.bounds
        (gap,) = coverage.bound_gaps
        assert coverage.roots == 2 and bound.root == 1 and gap.root == 0
        assert "no checked diagonal solve contract" in gap.reason
        assert (bound.factor_slots, bound.rhs_slot, bound.columns) == ((0,), 1, 3)
        assert "namespace Output1" in bound.source and "namespace Output0" not in bound.source
        assert "theorem bounded : Bounds entry status" in bound.source
        assert "set_option" not in bound.source
        unchecked = lean.prove(stx.plan(q, verify_residuals=False)).coverage
        assert unchecked.bounds == ()
        assert "per-column solve diagnostics" in unchecked.bound_gaps[0].reason
        randomized = stx.trace(d, method=stx.Hutchinson(3), key=np.array(1))
        stochastic = lean.prove(stx.plan(randomized)).coverage
        assert stochastic.bounds == () and stochastic.numerical
        assert stochastic.bound_gaps[0].root == 0
