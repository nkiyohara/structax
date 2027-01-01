"""Exercise Lean implications, exact witnesses and their links to the selected SSA."""

import re
import subprocess
from fractions import Fraction
from pathlib import Path

import numpy as np
import pytest
from support.denormals import flushed

import structax as stx
from structax.certification import rationals
from structax.interop import lean
from structax.interop.lean import _bounds, _checked, _rationals
from structax.result import Status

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
        checked = lean.check(restored, lean_root=ROOT)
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
            lean.check(stx.plan(q), lean_root=ROOT)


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
            lean.check(stx.plan(q), lean_root=ROOT)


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
        randomized = stx.trace(d, method=stx.methods.Hutchinson(3), key=np.array(1))
        stochastic = lean.prove(stx.plan(randomized)).coverage
        assert stochastic.bounds == () and stochastic.numerical
        assert stochastic.bound_gaps[0].root == 0


@pytest.fixture
def accepting(monkeypatch):
    """Stand in for Lean. The slow cases below run the real checker."""
    monkeypatch.setattr(_checked, "_check", lambda *args: None)


def _reference(factors, b, y):
    """Solve and measure one column from scratch, without the checker's intermediate values."""
    coeff = [Fraction(1)] * len(b)
    for values in factors:
        coeff = [c * Fraction(float(v)) for c, v in zip(coeff, values, strict=True)]
    rhs, out = ([Fraction(float(v)) for v in values] for values in (b, y))
    errors = [v - u / c for v, u, c in zip(out, rhs, coeff, strict=True)]
    ratios = []
    for c, u, v in zip(coeff, rhs, out, strict=True):
        scale = abs(c) * abs(v) + abs(u)
        ratios.append(abs(u - c * v) / scale if scale else Fraction(0))
    return coeff, rhs, out, errors, max(ratios)


def _column(factors, b, y):
    """Check an arbitrary returned column, including one no correct program returns."""
    inputs = tuple(map(np.asarray, factors))
    slots = tuple(range(len(inputs)))
    diagonal = _bounds.Diagonal.products(inputs, {slots})[slots]
    if diagonal is None:
        return None
    return diagonal.check(len(slots), 0, np.asarray(b), np.asarray(y))


@pytest.mark.parametrize("exponent", [4, 20, 200])
def test_exact_forward_error_removes_the_squared_condition_number(exponent):
    # The only residual sits in the row with the largest entry. The worst row of
    # the inverse is solved exactly, yet it scales the norm bound.
    d = np.array([1.0, 2.0**-exponent])
    b = np.array([1.0, 1.0])
    y = np.array([1 + 2.0**-52, 2.0**exponent])
    bound = _column([d], b, y)
    error = Fraction(1, 2**52)
    assert bound.row_errors == (error, 0)
    assert bound.forward_squared_exact == error**2
    condition = Fraction(2**exponent)
    assert bound.forward_squared == condition**2 * bound.forward_squared_exact

    # With the same residual in the worst row the bound is already an equality.
    y = np.array([1.0, 2.0**exponent * (1 + 2.0**-52)])
    bound = _column([d], b, y)
    assert bound.forward_squared == bound.forward_squared_exact == (error * condition) ** 2


def test_componentwise_error_sees_a_row_that_the_norms_hide():
    d, b = np.array([1.0, 2.0**-60]), np.array([1.0, 2.0**-60])
    # The second entry should be 1. Both norms are dominated by the first row.
    wrong = _column([d], b, np.array([1.0, 3.0]))
    assert wrong.joint_backward < Fraction(1, 10**12)
    assert wrong.componentwise_backward == Fraction(1, 2)
    assert wrong.row_errors == (0, 2)
    exact = _column([d], b, np.array([1.0, 1.0]))
    assert exact.componentwise_backward == exact.forward_squared_exact == 0
    # A zero denominator is 0 / 0. Any other returned value has a ratio of one.
    zero = np.zeros(2)
    assert _column([d], zero, zero).componentwise_backward == 0
    b = np.array([1.0, 0.0])
    assert _column([d], b, np.array([1.0, 2.0**-30])).componentwise_backward == 1


def _composed_perturbation(coeff, rhs, out, eta):
    """Entrywise changes within eta that make the returned column exact."""
    for c, u, v in zip(coeff, rhs, out, strict=True):
        scale = abs(c * v) + abs(u)
        t = (c * v - u) / scale if scale else Fraction(0)
        dc, du = -t * abs(c) * (1 if v >= 0 else -1), t * abs(u)
        assert (c + dc) * v == u + du
        assert abs(dc) <= eta * abs(c) and abs(du) <= eta * abs(u)
        yield abs(t)


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("uses", [1, 2, 3])
def test_tight_solve_values_match_an_independent_rational_solve(dtype, uses, accepting):
    rng = np.random.default_rng(uses)
    with stx.use_backend("numpy"):
        signs = rng.choice([-1, 1], size=(2, 7))
        d, e = (signs * 10.0 ** rng.uniform(-3, 3, size=(2, 7))).astype(dtype)
        factors = [d, e, d][:uses]
        a = stx.diag(d)
        operators = (a, stx.diag(e), a)[:uses]
        for other in operators[1:]:
            a = a @ other
        b = rng.normal(size=(7, 4)).astype(dtype)
        query = stx.solve(a, b)
        run = lean.check(stx.plan(query), lean_root=ROOT).run(query)
        np.testing.assert_array_equal(run.results[0].status, np.zeros(4))
        for j, bound in enumerate(run.bounds[0]):
            column = _reference(factors, b[:, j], run.results[0].value[:, j])
            coeff, rhs, out, errors, eta = column
            assert bound.row_errors == tuple(errors)
            assert bound.forward_squared_exact == sum(e * e for e in errors) > 0
            assert bound.forward_squared_exact <= bound.forward_squared
            condition = max(map(abs, coeff)) / min(map(abs, coeff))
            assert bound.forward_squared <= condition**2 * bound.forward_squared_exact
            assert bound.componentwise_backward == eta > 0
            assert eta <= Fraction(4 * float(np.finfo(dtype).eps))
            # The perturbation attains eta, and Lean proves that none is smaller.
            assert max(_composed_perturbation(coeff, rhs, out, eta)) == eta


def test_factor_perturbations_are_not_bounded_by_the_composed_error():
    # The square moves by 5/4 of itself when its factor moves by a half.
    e, b, y = Fraction(1), Fraction(9), Fraction(2)
    half = Fraction(1, 2)
    assert (e + half) ** 2 * y == b - half * b
    _, _, _, _, eta = _reference([[1.0], [1.0]], [9.0], [2.0])
    assert eta == Fraction(7, 11) > half
    assert eta <= (1 + half) ** 2 - 1
    # Two columns with opposite errors need opposite changes of a shared factor.
    for rhs, out in ((3.0, 1.0), (1.0, 3.0)):
        assert _reference([[1.0]], [rhs], [out])[-1] == half
    largest, smallest = (3 * half) / 1 - 1, (3 * half) / 3 - 1
    assert smallest == -half < half == largest


@pytest.mark.parametrize("bad", [0.0, -0.0, np.nan, np.inf])
def test_tight_values_are_withheld_from_failed_columns(bad, accepting):
    d, b = np.array([2.0, 4.0]), np.array([[1.0, 3.0], [1.0, 3.0]])
    with stx.use_backend("numpy"):
        query = stx.solve(stx.diag(d), b)
        checked = lean.check(stx.plan(query), lean_root=ROOT)
        assert all(c.componentwise_backward == 0 for c in checked.run(query).bounds[0])
        assert _column([np.array([2.0, bad])], b[:, 0], b[:, 0]) is None
        with np.errstate(invalid="ignore"):
            singular = checked.run(stx.solve(stx.diag(np.array([2.0, bad])), b))
        assert singular.bounds == ((None, None),)
        np.testing.assert_array_equal(singular.results[0].status, [Status.UNRESOLVED] * 2)
        if not np.isfinite(bad):
            b[1, 1] = bad
            with np.errstate(invalid="ignore"):
                partial = checked.run(stx.solve(stx.diag(d), b))
            good, failed = partial.bounds[0]
            assert good.forward_squared_exact == 0 and failed is None


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_stored_words_give_exact_values_in_either_mode(dtype):
    word, size = (np.uint32, 32) if dtype is np.float32 else (np.uint64, 64)
    info = np.finfo(dtype)
    edges = [1, 2, 2**info.nmant - 1, 2**info.nmant, 2**info.nmant + 1]
    words = np.array([0, *edges, *(2 ** (size - 1) + e for e in [0, *edges])], word)
    rng = np.random.default_rng(0)
    drawn = rng.integers(0, 2**size - 1, 400, word, endpoint=True).view(dtype)
    values = np.concatenate([words.view(dtype), np.array([1, -info.max], dtype), drawn])
    values = values[np.isfinite(values)]
    # Python converts each entry without rounding here, outside the mode.
    expected = tuple(Fraction(float(x)) for x in values)
    table = np.stack([values, -values], axis=1)
    with flushed():
        read = _rationals._fractions(values)
        strided = _rationals._fractions(table[:, 1]), _rationals._fractions(values[::-2])
    assert read == expected
    assert strided == (tuple(-x for x in expected), expected[::-2])
    with flushed():
        assert _rationals._finite(table)
    for bad in (np.nan, -np.nan, np.inf, -np.inf):
        refused = np.array([0, bad], dtype)
        assert not _rationals._finite(refused)
        with pytest.raises(ValueError, match="finite"):
            _rationals._fractions(refused)
    for other in (np.int32, np.complex64, np.float16):
        with pytest.raises(TypeError, match="float32 or float64"):
            _rationals._fractions(np.ones(2, other))


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_flushed_diagonal_solve_has_no_false_zero_residual(dtype, accepting):
    word, exponent = (np.uint32, 149) if dtype is np.float32 else (np.uint64, 1074)
    tiny = np.array([1], word).view(dtype)
    with stx.use_backend("numpy"):
        query = stx.solve(stx.diag(np.ones(1, dtype)), np.stack([tiny, 1 + tiny], axis=1))
        checked = lean.check(stx.plan(query), lean_root=ROOT)
        with flushed():
            run = checked.run(query)
            factors = _bounds.Diagonal.products((tiny,), {(0,)})
        (result,), (columns,) = run.results, run.bounds
    # The first column lost its only entry, so its relative error is one.
    np.testing.assert_array_equal(result.status, [2, 0])
    assert columns[0] is None and columns[1].residual_squared == 0
    diagonal = factors[0,]
    assert diagonal is not None and diagonal.inverse_norm == 2**exponent


def test_exact_sum_of_many_rows_matches_the_naive_sum():
    values = [Fraction(i, 2 * i + 1) for i in range(37)]
    for n in (0, 1, 2, 5, 37):
        assert _bounds._sum(values[:n]) == sum(values[:n], Fraction())


@pytest.mark.slow
@pytest.mark.parametrize(
    ("original", "replacement", "failure"),
    [
        ("theorem tight :", "theorem tight (h : False) :", "False → "),
        ("TightDiagonalBounds.of_solve checked", "TightDiagonalBounds.of_solve", "Solves"),
        (
            "SolveBounds entry status :=",
            "SolveBounds entry (fun _ _ _ => 0) :=",
            "mismatch",
        ),
    ],
    ids=["premise", "implication", "status"],
)
def test_lean_rejects_a_broken_tight_solve(
    lean_library, monkeypatch, original, replacement, failure
):
    emit = _checked.solve_source

    def broken(layout, program):
        source = emit(layout, program)
        assert source.count(original) == 1
        return source.replace(original, replacement)

    with stx.use_backend("numpy"):
        plan = stx.plan(stx.solve(stx.diag(np.array([2.0, 3.0])), np.ones((2, 2))))
        monkeypatch.setattr(_checked, "solve_source", broken)
        with pytest.raises(_checked.ProofRejected, match=f"(?i){failure}"):
            lean.check(plan, lean_root=ROOT)


@pytest.mark.slow
def test_row_wise_example(lean_library, monkeypatch):
    monkeypatch.chdir(ROOT.parent)
    page = ROOT.parent / "docs/concepts/lean-proofs.md"
    block = page.read_text().split("### Reading the bounds", 1)[1]
    example = block.split("```py\n", 1)[1].split("```", 1)[0]
    scope = {}
    exec(compile(example, str(page), "exec"), scope)
    assert scope["bound"].forward_squared > scope["bound"].forward_squared_exact > 0


ALGEBRA = tuple(
    f"Structax.ErrorBounds.{module}."
    for module in ("Composition", "ShiftedCholesky", "Stability", "TwoSided", "WoodburyCertificate")
)

# Each entry pairs an accepted term with one that drops or exchanges a premise.
ALGEBRA_PREMISES = {
    "norm for stability": (
        "‖y - x‖ ≤ 1 / S.lower * ‖b - A y‖",
        "forward_upper hx S hS le_rfl",
        "forward_upper hx N hN le_rfl",
        r"NormBounds A.*MinSingular A",
    ),
    "missing positivity": (
        "‖y - x‖ ≤ 1 / S.lower * ‖b - A y‖",
        "forward_upper hx S hS le_rfl",
        "forward_upper hx S S.nonneg le_rfl",
        r"0 ≤ S\.lower.*0 < S\.lower",
    ),
    "coercivity for singular values": (
        "‖y - x‖ ≤ 1 / C.lower * ‖b - A y‖",
        "forward_upper hx (coercivityToStability C hC.le) hC le_rfl",
        "forward_upper hx C hC le_rfl",
        r"Coercivity A.*MinSingular A",
    ),
    "another operator": (
        "‖y - x‖ ≤ 1 / S.lower * ‖b - A y‖",
        "forward_upper hx S hS le_rfl",
        "forward_upper (A := A) hx T hS le_rfl",
        r"MinSingular B.*MinSingular A",
    ),
    "upper scale for the upper side": (
        "backwardError A b y ≤ ‖b - A y‖ / (N.lower * ‖y‖ + ‖b‖)",
        "(backward_enclosure N (norm_nonneg y) ⟨le_rfl, le_rfl⟩ ⟨le_rfl, le_rfl⟩ "
        "⟨le_rfl, le_rfl⟩ hD).2",
        "(backward_enclosure N (norm_nonneg y) ⟨le_rfl, le_rfl⟩ ⟨le_rfl, le_rfl⟩ "
        "⟨le_rfl, le_rfl⟩ hD).1",
        r"mismatch",
    ),
    "update without coercivity": (
        "Coercivity (A + U ∘L U.adjoint)",
        "lowRankCoercivity C U",
        "lowRankCoercivity S U",
        r"MinSingular A.*Coercivity",
    ),
    "asymmetric Kronecker factors": (
        "Coercivity (op (K ⊗ₖ K))",
        "kronCoercivity hK hK D D hP hP",
        "kronCoercivity (A := K) (B := K) D D hP hP",
        r"Coercivity \(op K\).*IsHermitian",
    ),
}


def _algebra_source(position):
    """One definition per line group, with the same hypotheses for every term."""
    source = """import Structax
open Structax.ErrorBounds Stability TwoSided Composition Matrix
open scoped Kronecker
variable {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E] [CompleteSpace E]
variable {A B U : E →L[ℝ] E} {x y b : E} {K : Matrix (Fin 2) (Fin 2) ℝ}
set_option linter.unusedVariables false
"""
    lines = {}
    for name, (statement, *terms, _) in ALGEBRA_PREMISES.items():
        source += f"""noncomputable example (hx : A x = b) (N : NormBounds A) (hN : 0 < N.lower)
    (S : MinSingular A) (hS : 0 < S.lower) (T : MinSingular B) (C : Coercivity A)
    (hC : 0 < C.lower) (hD : 0 < N.lower * ‖y‖ + ‖b‖) (D : Coercivity (op K))
    (hP : 0 ≤ D.lower) (hK : K.IsHermitian) :
    {statement} :=
  {terms[position]}
"""
        lines[name] = source.count("\n")
    return source, lines


def _compile(source, path):
    path.write_text(source, encoding="utf-8")
    return subprocess.run(
        ["lake", "env", "lean", str(path)], cwd=ROOT, text=True, capture_output=True, timeout=180
    )


@pytest.mark.slow
def test_error_algebra_examples(lean_library):
    source = ROOT.parent / "tests/fixtures/proofs/ErrorAlgebra.lean"
    check = subprocess.run(
        ["lake", "env", "lean", "-DwarningAsError=true", str(source)],
        cwd=ROOT,
        text=True,
        capture_output=True,
        timeout=180,
    )
    assert check.returncode == 0, check.stdout + check.stderr
    assert not check.stderr and not check.stdout


@pytest.mark.slow
def test_error_algebra_rejects_exchanged_or_missing_premises(lean_library, tmp_path):
    accepted = _compile(_algebra_source(0)[0], tmp_path / "Accepted.lean")
    assert accepted.returncode == 0 and not accepted.stdout, accepted.stdout
    source, lines = _algebra_source(1)
    rejected = _compile(source, tmp_path / "Rejected.lean")
    assert rejected.returncode == 1
    errors = {
        int(line): text
        for line, text in re.findall(
            r"Rejected\.lean:(\d+):\d+: error:(.*?)(?=\n\S*Rejected\.lean:|\Z)",
            rejected.stdout,
            re.S,
        )
    }
    assert set(errors) == set(lines.values()), rejected.stdout
    for name, line in lines.items():
        assert re.search(ALGEBRA_PREMISES[name][3], errors[line], re.S | re.I), (name, errors[line])


@pytest.mark.slow
def test_error_algebra_uses_only_standard_axioms(lean_library, tmp_path):
    names = sorted(name for name in lean.theorems(lean_root=ROOT) if name.startswith(ALGEBRA))
    for module in ALGEBRA:
        assert any(name.startswith(module) for name in names), module
    # The frozen statements stay part of the same audit.
    names += ["Structax.CheckedSolve.bounds_of_solve", "Structax.CheckedProduct.bounds_of_product"]
    imports = "import Structax\nimport Lean\n"
    audit = _compile(imports + _checked._audit(*names), tmp_path / "Audit.lean")
    assert audit.returncode == 0 and not audit.stdout, audit.stdout + audit.stderr
    gap = "theorem gap : (1 : Nat) = 2 := sorry\n"
    audit = _compile(imports + gap + _checked._audit("gap"), tmp_path / "Gap.lean")
    assert audit.returncode == 1 and "unexpected dependency sorryAx" in audit.stdout


def test_exact_arithmetic_reexports_are_the_same_implementation():
    assert _rationals._fractions is rationals.fractions
    assert _rationals._finite is rationals.finite


@pytest.mark.slow
@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_checked_reload_bounds_the_error_in_returned_solve_bits(dtype, lean_library, tmp_path):
    with stx.use_backend("numpy"):
        d = np.array([-3, 3], dtype)
        b = np.array([[1, 0, 2], [2, 0, 1]], dtype)
        query = stx.solve(stx.diag(d), b)
        path = tmp_path / "diagonal.json"
        plan = stx.plan(query)
        original = lean.check(plan, lean_root=ROOT)
        stx.serialization.save_plan(plan, path)
        restored = stx.serialization.load_plan(path)
        checked = lean.check(restored, lean_root=ROOT)
        assert checked.source == original.source
        assert checked.fingerprint == original.fingerprint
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
            assert bound.forward_squared_exact == bound.forward_squared == error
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
def test_checked_bounds_cover_only_the_requested_solve(lean_library, monkeypatch):
    with stx.use_backend("numpy"):
        d = stx.diag(np.array([2.0, 5.0]))
        b = np.ones((2, 3))
        q = stx.solve(d, b)
        queries = (d @ b, q)
        plan = stx.plan(queries)
        with monkeypatch.context() as patch:
            patch.setattr(_checked, "run", lambda *args: pytest.fail("checking executed the plan"))
            checked = lean.check(plan, outputs=(1,), lean_root=ROOT)
        assert checked.outputs == (1,) and checked.guarantees == (lean.Guarantee.BOUND,)
        assert "namespace Output1" in checked.source and "namespace Output0" not in checked.source
        assert "theorem bounded : Bounds entry status" in checked.source
        assert "set_option" not in checked.source
        run = checked.run(queries)
        assert run.bound_established == (None, (True, True, True))
        for j, bound in enumerate(run.bounds[1]):
            assert (bound.factor_slots, bound.rhs_slot, bound.column) == ((0,), 1, j)

        monkeypatch.setattr(_checked, "_check", lambda *args: pytest.fail("reached Lean"))
        with pytest.raises(stx.Unsupported, match="Output 0 has no checked diagonal solve"):
            lean.check(plan, lean_root=ROOT)
        with pytest.raises(stx.Unsupported, match="runtime checks"):
            lean.check(stx.plan(q, verify_residuals=False), lean_root=ROOT)
        randomized = stx.trace(d, method=stx.methods.Hutchinson(3), key=np.array(1))
        with pytest.raises(stx.Unsupported, match="Output 0"):
            lean.check(stx.plan(randomized), lean_root=ROOT)
        with pytest.raises(stx.Unsupported, match="Output 0"):
            lean.plan(randomized, lean_root=ROOT)
