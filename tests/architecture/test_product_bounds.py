"""A conditional product bound requires the right query, arithmetic and observed values."""

from dataclasses import replace
from fractions import Fraction
from pathlib import Path

import numpy as np
import pytest

import structax as stx
from structax.generic.closure_diag import diagonal_outer
from structax.interop import lean
from structax.interop.lean import _checked, _dispatch, _observations
from structax.ir import ask, run
from structax.operators import Product
from structax.queries import DiagonalEntries

ROOT = Path(__file__).resolve().parents[2] / "lean"


def _inverse_product(d, e):
    return stx.diagonal(stx.inv(stx.diag(d) @ stx.diag(e)))


def _exact(values):
    return tuple(Fraction(float(v)) for v in values)


@pytest.mark.slow
@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_product_of_two_rounded_values_after_reload(dtype, lean_library, tmp_path):
    with stx.use_backend("numpy"):
        d, e = np.array([-3, 7], dtype), np.array([5, 9], dtype)
        query = _inverse_product(d, e)
        path = tmp_path / "product.json"
        stx.serialization.save_plan(stx.plan(query), path)
        plan = stx.serialization.load_plan(path)
        (obligation,) = lean.prove(plan).coverage.bounds
        assert isinstance(obligation, lean.ProductObligation)
        assert obligation.factor_slots == (0, 1) and obligation.inverse == (True, True)
        checked = lean.check(plan, lean_root=ROOT)
        assert checked.source == obligation.source
        assert checked.rational_entries == 5 * d.size
        answer = checked.run(query)
        ((bound,),) = answer.bounds
        (result,) = answer.results
        assert answer.fingerprint == checked.fingerprint
        assert result.ok and result.value.dtype == dtype
        np.testing.assert_array_equal(result.value, (1 / e) * (1 / d))
        assert isinstance(bound, lean.ProductBound)
        a, b = bound.operands
        assert (a.index, b.index, bound.index) == obligation.instructions
        assert [plan._program.body[i].op for i in obligation.instructions] == ["div", "div", "mul"]
        assert (a.operands[0].index, b.operands[0].index) == (0, 1)
        for operand, values in ((a, e), (b, d)):
            assert operand.operation == "reciprocal"
            exact = [1 / x for x in _exact(values)]
            error = max(abs(x - y) for x, y in zip(exact, _exact(1 / values), strict=True))
            assert operand.error == operand.local_error == error > 0
            assert operand.norm_upper == max(map(abs, exact))
        observed = _exact(result.value)
        rounded = [x * y for x, y in zip(_exact(1 / d), _exact(1 / e), strict=True)]
        exact = [1 / (x * y) for x, y in zip(_exact(d), _exact(e), strict=True)]
        local = max(abs(x - y) for x, y in zip(observed, rounded, strict=True))
        assert bound.local_error == local > 0
        linear = a.error * b.norm_upper + a.norm_upper * b.error
        assert bound.error - local - linear == a.error * b.error > 0
        assert max(abs(x - y) for x, y in zip(observed, exact, strict=True)) <= bound.error
        assert max(map(abs, exact)) <= bound.norm_upper

        d[:] = [2, 4]
        e[:] = [4, 8]
        assert checked.run(query).bounds[0][0].error == 0
        # An underflowed zero is finite. The exact product is still positive.
        d[0] = e[0] = np.ldexp(1.0, np.finfo(dtype).maxexp - 2)
        with np.errstate(under="ignore"):
            tiny = checked.run(query)
        assert tiny.results[0].value[0] == 0
        true_error = 1 / Fraction(float(d[0])) ** 2
        assert tiny.bounds[0][0].local_error == tiny.bounds[0][0].error == true_error > 0
        e[0] = 4
        for invalid in (0, np.nan, np.inf, np.nextafter(dtype(0), dtype(1))):
            d[0] = invalid
            with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
                failed = checked.run(query)
            assert failed.bounds == ((None,),)
            assert failed.results[0].status == stx.Status.UNRESOLVED
            assert np.isnan(failed.results[0].value).all()


@pytest.mark.slow
def test_mixed_outputs_share_observations_but_keep_every_edge(lean_library, monkeypatch):
    with stx.use_backend("numpy"):
        d, e = np.array([3.0, 7.0]), np.array([5.0, 9.0])
        b = np.ones((2, 2))
        a, c = stx.diag(d), stx.diag(e)
        q = _inverse_product(d, e)
        queries = (
            stx.solve(a, b),
            q,
            _inverse_product(d, d),
            q,
            stx.diagonal(a @ c),
            stx.diagonal(stx.inv(a @ c @ a)),
            a @ b,
        )
        plan = stx.plan(queries)
        checked = lean.check(plan, lean_root=ROOT, outputs=range(6))
        assert "namespace Output1_3" in checked.source
        assert checked.rational_entries == b.size + 9 * d.size
        measured = []
        original = _observations._measure

        def count(step, *args):
            measured.append(step)
            return original(step, *args)

        monkeypatch.setattr(_observations, "_measure", count)
        run = checked.run(queries)
        assert len(measured) == len(set(measured)) == 9
        solve, product, (square,), repeated, (direct,), (nested,), other = run.bounds
        assert other is None and product is repeated
        assert solve[0].factor_slots == (0,) and solve[0].rhs_slot == 1
        left, right = product[0].operands
        assert (left.operands[0].index, right.operands[0].index) == (2, 0)
        assert square.operands[0] is square.operands[1] is right
        assert (
            square.error == square.local_error + 2 * right.norm_upper * right.error + right.error**2
        )
        assert direct.error == 0 and direct.norm_upper == 63
        assert nested.operands[0].operands == (right, left) and nested.operands[1] is right
        actual = _exact(run.results[5].value)
        expected = [Fraction(1, 45), Fraction(1, 441)]
        assert max(abs(x - y) for x, y in zip(actual, expected, strict=True)) <= nested.error
        np.testing.assert_array_equal(run.results[6].value, d[:, None] * b)

        e[1] = 0
        b[0, 1] = np.nan
        with np.errstate(divide="ignore", invalid="ignore"):
            later = checked.run(queries)
        assert later.bounds[0] == (solve[0], None)
        assert later.bounds[1] == later.bounds[3] == later.bounds[5] == (None,)
        assert later.bounds[2] == (square,) and later.bounds[4][0].error == 0
        assert later.bounds[6] is None
        np.testing.assert_array_equal(later.results[4].value, [15, 0])


def _drop_factor(query: DiagonalEntries):
    assert isinstance(query.operator, Product)
    return ask(stx.diagonal(query.operator.factors[0]))


@pytest.mark.slow
def test_cheaper_product_missing_a_factor_is_rejected(lean_library):
    with stx.use_backend("numpy"):
        # The shortcut agrees on these values. It lacks the required second witness.
        query = _inverse_product(np.ones(2), np.array([3.0, 7.0]))
        bad = replace(diagonal_outer, name="drop_factor", body=_drop_factor)
        selected = lean.plan(query, lean_root=ROOT, rules=stx.api.default_rules.extend(bad))
        refused, accepted = selected.report.attempts
        assert refused.rules[0] == bad.name and refused.outcome == "unsupported"
        assert "observed multiplication" in refused.reason
        assert refused.forward_flops < accepted.forward_flops
        assert accepted.rules[0] == diagonal_outer.name and accepted.outcome == "accepted"
        assert selected.report.optimal and selected.rational_entries == 10
        other = _inverse_product(np.array([2.0, 4.0]), np.array([4.0, 8.0]))
        checked = selected.run(other)
        assert checked.bounds[0][0].error == 0
        np.testing.assert_array_equal(checked.results[0].value, [0.125, 0.03125])


@pytest.mark.slow
def test_missing_or_changed_observations_cannot_pass(lean_library, monkeypatch):
    with stx.use_backend("numpy"):
        query = _inverse_product(np.array([3.0]), np.array([5.0]))
        checked = lean.check(stx.plan(query), lean_root=ROOT)
        product = checked.run(query).bounds[0][0]

        def missing(program, arrays, backend, *, observe):
            def drop(ins, result):
                if ins.op != "div":
                    observe(ins, result)

            return run(program, arrays, backend, observe=drop)

        def stale(program, arrays, backend, *, observe):
            (record,) = run(program, arrays, backend, observe=observe)
            return (replace(record, value=record.value * 2),)

        for execute in (missing, stale):
            monkeypatch.setattr(_checked, "run", execute)
            failed = checked.run(query)
            assert failed.bounds == ((None,),)
            assert failed.results[0].status == stx.Status.UNRESOLVED
            assert np.isnan(failed.results[0].value).all()

        def wrong_dtype(program, arrays, backend, *, observe):
            (record,) = run(program, arrays, backend, observe=observe)
            return (replace(record, value=record.value.astype(np.float32)),)

        monkeypatch.setattr(_checked, "run", wrong_dtype)
        exact = _inverse_product(np.array([2.0]), np.array([4.0]))
        with pytest.raises(ValueError, match="product output type"):
            checked.run(exact)

        assert isinstance(checked, _dispatch.Issued)
        execution = checked._execution
        assert isinstance(execution, _checked._CheckedProgram)
        root, step = execution._products[0]
        changed = replace(step, index=product.index + 1)
        object.__setattr__(execution, "_products", ((root, changed),))
        with pytest.raises(ValueError, match="changed"):
            checked.run(query)


@pytest.mark.slow
@pytest.mark.parametrize("part", ["operand", "witness", "premise"])
def test_lean_requires_original_product_and_observation_sites(lean_library, monkeypatch, part):
    original = _checked.product_source

    def changed(*args):
        source, step = original(*args)
        left, right = step.operands
        if part == "operand":
            before, after = f"v{left.index} v{right.index}", f"v{left.index} v{left.index}"
        elif part == "witness":
            before, after = f".mul ⟨{step.index},", f".mul ⟨{left.index},"
        else:
            before, after = "theorem bounded :", "theorem bounded (h : False) :"
        assert source.count(before) == 1
        return source.replace(before, after), step

    monkeypatch.setattr(_checked, "product_source", changed)
    with stx.use_backend("numpy"):
        q = _inverse_product(np.array([3.0]), np.array([5.0]))
        failure = "False → Bounds query program status" if part == "premise" else "rfl"
        with pytest.raises(_checked.ProofRejected, match=failure):
            lean.check(stx.plan(q), lean_root=ROOT)


@pytest.mark.parametrize("part", ["slice", "mask", "finite", "unit"])
def test_unbound_product_is_refused_before_lean(monkeypatch, part):
    with stx.use_backend("numpy"):
        q = _inverse_product(np.array([3.0, 7.0]), np.array([5.0, 9.0]))
        plan = stx.plan(q)
        p = plan._program
        body = list(p.body)
        op = {"slice": "getitem", "mask": "ne", "finite": "isfinite", "unit": "div"}[part]
        matches = [i for i, ins in enumerate(body) if ins.op == op]
        index = matches[-1] if part == "finite" else matches[0]
        ins = body[index]
        if part == "slice":
            altered = replace(ins, static=(("index", (("slice", None, None, -1),)),))
        elif part == "mask":
            altered = replace(ins, inputs=(p.inputs[1], ins.inputs[1]))
        elif part == "finite":
            altered = replace(ins, inputs=(p.inputs[0],))
        else:
            altered = replace(ins, inputs=(p.inputs[0], ins.inputs[1]))
        body[index] = altered
        program = replace(p, body=tuple(body))
        changed = replace(plan, _assembled=replace(plan._assembled, program=program))
        monkeypatch.setattr(
            _checked, "_check", lambda *a: pytest.fail("unbound proof reached Lean")
        )
        with pytest.raises(stx.Unsupported):
            lean.check(changed, lean_root=ROOT)


def test_product_gaps_and_correlated_probes_stay_explicit():
    with stx.use_backend("numpy"):
        q = _inverse_product(np.array([3.0]), np.array([5.0]))
        disabled = stx.plan(q, verify_residuals=False)
        coverage = lean.prove(disabled).coverage
        assert not coverage.bounds and "runtime checks" in coverage.bound_gaps[0].reason
        with pytest.raises(stx.Unsupported, match="runtime checks"):
            lean.check(disabled, lean_root=ROOT)
        x = stx.dense(np.eye(4))
        trace = stx.trace(x, method=stx.methods.XTrace(4), key=np.array(0))
        coverage = lean.prove(stx.plan(trace)).coverage
        assert coverage.numerical and coverage.bounds == () and coverage.bound_gaps[0].root == 0
        with pytest.raises(stx.Unsupported, match="Output 0"):
            lean.plan(trace, lean_root=ROOT)


@pytest.mark.slow
def test_product_example(lean_library, monkeypatch):
    monkeypatch.chdir(ROOT.parent)
    page = ROOT.parent / "docs/concepts/lean-proofs.md"
    block = page.read_text().split("### Products of rounded factors", 1)[1]
    example = block.split("```py\n", 1)[1].split("```", 1)[0]
    scope = {}
    exec(compile(example, str(page), "exec"), scope)
    assert isinstance(scope["bound"], lean.ProductBound)
    assert scope["bound"].error > 0


@pytest.mark.slow
def test_surrogate_residual_cannot_certify_the_original_solve(lean_library, monkeypatch):
    with stx.use_backend("numpy"):
        a = stx.diag(np.array([2.0, 4.0])) @ stx.diag(np.array([2.0, 2.0]))
        b = np.eye(2)
        query = stx.solve(a, b)
        checked = lean.check(stx.plan(query), lean_root=ROOT)

        def compressed(program, arrays, backend):
            (record,) = run(program, arrays, backend)
            substitute = np.array([4.0, 4.0])
            answer = b / substitute[:, None]
            np.testing.assert_array_equal(substitute[:, None] * answer, b)
            metrics = dict(record.diagnostics)
            for name in ("residual_norm", "backward_error"):
                metrics[name] = np.zeros(2)
            return (replace(record, value=answer, diagnostics=tuple(metrics.items())),)

        monkeypatch.setattr(_checked, "run", compressed)
        result = checked.run(query)
        good, bad = result.bounds[0]
        assert good.forward_squared == 0 and bad is None
        np.testing.assert_array_equal(result.results[0].status, [0, 2])
        np.testing.assert_array_equal(result.results[0].value, [[0.25, np.nan], [0, np.nan]])


@pytest.fixture
def accepting(monkeypatch):
    """Stand in for Lean. The slow cases run the real checker."""
    monkeypatch.setattr(_checked, "_check", lambda *args: None)


def _direct(vectors, inverse, returned):
    """The largest row error of the query, with no intermediate rounding."""
    errors = []
    for i, y in enumerate(_exact(returned)):
        value = Fraction(1)
        for vector, inverted in zip(vectors, inverse, strict=True):
            entry = Fraction(float(vector[i]))
            value = value / entry if inverted else value * entry
        errors.append(abs(y - value))
    return max(errors)


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_direct_error_removes_the_cross_row_blowup(dtype, accepting):
    with stx.use_backend("numpy"):
        # Each reciprocal is large in a different row. Every product is moderate.
        d, e = np.array([3e-6, 7e6], dtype), np.array([7e6, 3e-6], dtype)
        query = _inverse_product(d, e)
        run = lean.check(stx.plan(query), lean_root=ROOT).run(query)
        ((bound,),) = run.bounds
        (result,) = run.results
        assert result.ok
        assert bound.direct_error == _direct((d, e), (True, True), result.value) > 0
        assert bound.direct_error < Fraction(float(np.finfo(dtype).eps))
        # The propagated bound multiplies the two norms and says nothing useful here.
        assert bound.error > 10**10 * bound.direct_error
        # It still attributes the error to each instruction, and only to those.
        assert [o.local_error > 0 for o in bound.operands] == [True, True]
        assert [o.direct_error for o in bound.operands] == [None, None]
        total = bound.enclosures[2]
        assert (total.exact, total.upper) == (bound.direct_error, bound.error)


def test_direct_error_reads_multiplicity_and_inverse_flags_from_the_query(accepting):
    rng = np.random.default_rng(3)
    with stx.use_backend("numpy"):
        d, e = rng.uniform(1, 9, size=(2, 5)) * rng.choice([-1, 1], size=(2, 5))
        a, c = stx.diag(d), stx.diag(e)
        queries = (
            stx.diagonal(a @ c),
            stx.diagonal(stx.inv(a @ c @ a)),
            stx.diagonal(a @ stx.inv(c)),
            _inverse_product(d, d),
        )
        vectors = ((d, e), (d, e, d), (d, e), (d, d))
        inverse = ((False, False), (True, True, True), (False, True), (True, True))
        checked = lean.check(stx.plan(queries), lean_root=ROOT)
        run = checked.run(queries)
        for values, flags, result, (bound,) in zip(
            vectors, inverse, run.results, run.bounds, strict=True
        ):
            assert bound.direct_error == _direct(values, flags, result.value)
            assert 0 < bound.direct_error <= bound.error
        # A finite underflow is an error of the output, and both values say so.
        d[0] = e[0] = 2.0**1000
        with np.errstate(over="ignore", under="ignore"):
            tiny = checked.run(queries).bounds[3][0]
        assert tiny.direct_error >= Fraction(1, 2**2000)
        # A zero divisor fails every output that inverts it, and no other.
        e[0] = 0
        with np.errstate(divide="ignore", invalid="ignore", under="ignore"):
            failed = checked.run(queries)
        assert [entry is None for (entry,) in failed.bounds] == [False, True, True, False]
        assert failed.bounds[0][0].direct_error == _direct(
            (d, e), (False, False), failed.results[0].value
        )


def test_direct_error_is_withheld_from_a_changed_output(accepting, monkeypatch):
    with stx.use_backend("numpy"):
        query = _inverse_product(np.array([3.0]), np.array([5.0]))
        checked = lean.check(stx.plan(query), lean_root=ROOT)
        assert checked.run(query).bounds[0][0].direct_error > 0

        def nudged(program, arrays, backend, *, observe):
            (record,) = run(program, arrays, backend, observe=observe)
            return (replace(record, value=np.nextafter(record.value, 1)),)

        monkeypatch.setattr(_checked, "run", nudged)
        assert checked.run(query).bounds == ((None,),)


@pytest.mark.slow
@pytest.mark.parametrize(
    ("original", "replacement", "failure"),
    [
        ("theorem tight :", "theorem tight (h : False) :", "False → "),
        ("TightDiagonalBounds.of_product checked", "TightDiagonalBounds.of_product", "Implements"),
        ("program.read program.budget status :=", "0 program.budget status :=", "mismatch|failed"),
    ],
    ids=["premise", "implication", "output"],
)
def test_lean_rejects_a_broken_direct_comparison(
    lean_library, monkeypatch, original, replacement, failure
):
    emit = _checked.product_source

    def broken(*args):
        source, step = emit(*args)
        assert source.count(original) == 1
        return source.replace(original, replacement), step

    with stx.use_backend("numpy"):
        plan = stx.plan(_inverse_product(np.array([3.0]), np.array([5.0])))
        monkeypatch.setattr(_checked, "product_source", broken)
        with pytest.raises(_checked.ProofRejected, match=f"(?i){failure}"):
            lean.check(plan, lean_root=ROOT)


@pytest.mark.slow
@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_checked_reload_tracks_both_rounded_reciprocals(dtype, lean_library, tmp_path):
    with stx.use_backend("numpy"):
        d, e = np.array([-3, 7], dtype), np.array([5, 9], dtype)
        query = _inverse_product(d, e)
        path = tmp_path / "product.json"
        original = stx.plan(query)
        before = lean.check(original, lean_root=ROOT)
        stx.serialization.save_plan(original, path)
        plan = stx.serialization.load_plan(path)
        checked = lean.check(plan, lean_root=ROOT)
        assert checked.source == before.source and checked.fingerprint == before.fingerprint
        assert "theorem bounded : Bounds query program status" in checked.source
        assert checked.rational_entries == 5 * d.size
        answer = checked.run(query)
        ((bound,),) = answer.bounds
        (result,) = answer.results
        assert answer.fingerprint == checked.fingerprint
        assert result.ok and result.value.dtype == dtype
        np.testing.assert_array_equal(result.value, (1 / e) * (1 / d))
        assert isinstance(bound, lean.ProductBound)
        a, b = bound.operands
        body = checked.program().body
        sites = tuple(i for i, ins in enumerate(body) if ins.op in ("div", "mul"))
        assert (a.index, b.index, bound.index) == sites
        assert [body[i].op for i in sites] == ["div", "div", "mul"]
        assert (a.operands[0].index, b.operands[0].index) == (0, 1)
        for operand, values in ((a, e), (b, d)):
            assert operand.operation == "reciprocal"
            exact = [1 / x for x in _exact(values)]
            error = max(abs(x - y) for x, y in zip(exact, _exact(1 / values), strict=True))
            assert operand.error == operand.local_error == error > 0
            assert operand.norm_upper == max(map(abs, exact))
        observed = _exact(result.value)
        rounded = [x * y for x, y in zip(_exact(1 / d), _exact(1 / e), strict=True)]
        exact = [1 / (x * y) for x, y in zip(_exact(d), _exact(e), strict=True)]
        local = max(abs(x - y) for x, y in zip(observed, rounded, strict=True))
        assert bound.local_error == local > 0
        linear = a.error * b.norm_upper + a.norm_upper * b.error
        assert bound.error - local - linear == a.error * b.error > 0
        actual = max(abs(x - y) for x, y in zip(observed, exact, strict=True))
        assert actual == bound.direct_error <= bound.error
        assert max(map(abs, exact)) <= bound.norm_upper

        d[:] = [2, 4]
        e[:] = [4, 8]
        assert checked.run(query).bounds[0][0].error == 0
        # An underflowed zero is finite. The exact product is still positive.
        d[0] = e[0] = np.ldexp(1.0, np.finfo(dtype).maxexp - 2)
        with np.errstate(under="ignore"):
            tiny = checked.run(query)
        assert tiny.results[0].value[0] == 0
        true_error = 1 / Fraction(float(d[0])) ** 2
        assert tiny.bounds[0][0].local_error == tiny.bounds[0][0].error == true_error > 0
        e[0] = 4
        for invalid in (0, np.nan, np.inf, np.nextafter(dtype(0), dtype(1))):
            d[0] = invalid
            with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
                failed = checked.run(query)
            assert failed.bounds == ((None,),)
            assert failed.results[0].status == stx.Status.UNRESOLVED
            assert np.isnan(failed.results[0].value).all()


def test_checked_product_requires_runtime_checks_and_refuses_correlated_probes(monkeypatch):
    monkeypatch.setattr(_checked, "_check", lambda *args: pytest.fail("reached Lean"))
    with stx.use_backend("numpy"):
        q = _inverse_product(np.array([3.0]), np.array([5.0]))
        with pytest.raises(stx.Unsupported, match="runtime checks"):
            lean.check(stx.plan(q, verify_residuals=False), lean_root=ROOT)
        trace = stx.trace(stx.dense(np.eye(4)), method=stx.methods.XTrace(4), key=np.array(0))
        with pytest.raises(stx.Unsupported, match="Output 0"):
            lean.check(stx.plan(trace), lean_root=ROOT)
        with pytest.raises(stx.Unsupported, match="Output 0"):
            lean.plan(trace, lean_root=ROOT)
