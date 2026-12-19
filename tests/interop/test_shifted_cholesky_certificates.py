"""Two-sided errors of dense and banded positive definite solves from a shifted factor.

The slow cases run Lean. The others replace its process and concern the runtime half: what
one call reads, what it certifies and which columns it refuses. The exact solutions come
from rational elimination on the original arrays, independent of the code under test.
"""

import subprocess
import tracemalloc
from contextlib import contextmanager
from copy import deepcopy
from dataclasses import fields, replace
from fractions import Fraction
from pathlib import Path

import numpy as np
import pytest

import structax as stx
from structax.backends import by_name
from structax.errors import Unsupported
from structax.interop import lean
from structax.interop.lean import (
    Dyadic,
    DyadicCertificate,
    Guarantee,
    TcbTier,
    Verdict,
    _checked,
    _dyadic,
    _planning,
    _shifted_cholesky,
)
from structax.ir.layout import InputLayout
from structax.operators import Banded
from structax.planner.verification import ProofRejected
from structax.result import Status

LEAN = Path(__file__).resolve().parents[2] / "lean"
F = Fraction
KINDS = ("dense", "banded")


@pytest.fixture(autouse=True)
def numpy_backend():
    with stx.use_backend("numpy"):
        yield


@pytest.fixture
def accepted(monkeypatch):
    """Stand in for a Lean process that accepts each proof it is given."""
    sources = []
    monkeypatch.setattr(_checked, "_check", lambda source, *rest: sources.append(source))
    return sources


@pytest.fixture
def unreachable(monkeypatch):
    monkeypatch.setattr(_checked, "_check", lambda *args: pytest.fail("the request reached Lean"))


def _matrix(kind, n=6, dtype=np.float64, least=0.5):
    """A symmetric matrix whose smallest eigenvalue is close to `least`."""
    rng = np.random.default_rng(n)
    if kind == "dense":
        q = np.linalg.qr(rng.normal(size=(n, n)))[0]
        a = q @ np.diag(np.geomspace(least, 3, n)) @ q.T
    else:
        a = sum(np.diag(rng.uniform(-1, 1, n - p), -p) for p in (1, 2))
        a = a + a.T
        a = a + (least - np.linalg.eigvalsh(a)[0]) * np.eye(n)
    a = np.tril(a.astype(dtype))
    return a + np.tril(a, -1).T


def _rhs(n=6, m=3, dtype=np.float64):
    return np.random.default_rng(m).normal(size=(n, m)).astype(dtype)


def _query(kind, a, b):
    if kind == "dense":
        return stx.solve(stx.dense(a, stx.positive_definite), b)
    offsets = (0, -1, 1, -2, 2)
    bands = tuple(np.diagonal(a, k).copy() for k in offsets)
    return stx.solve(stx.banded(bands, offsets, stx.positive_definite), b)


def _check(query, **options):
    return lean.check(stx.plan(query), lean_root=LEAN, **options)


def _system(query):
    return _shifted_cholesky._system(stx.plan(query)._layout)


def _certify(query, value):
    """The runtime half alone, on the arrays of a query and any returned matrix."""
    layout, arrays = _planning.separate_inputs(query)
    return _shifted_cholesky._certify_columns(_shifted_cholesky._system(layout), arrays, value)


def _exact(array):
    return [[F(float(x)) for x in row] for row in array]


def _solutions(a, b):
    rows = [u + v for u, v in zip(_exact(a), _exact(b), strict=True)]
    n = len(rows)
    for k in range(n):
        pivot = next(i for i in range(k, n) if rows[i][k])
        rows[k], rows[pivot] = rows[pivot], rows[k]
        rows[k] = [v / rows[k][k] for v in rows[k]]
        for i in range(n):
            if i != k and rows[i][k]:
                rows[i] = [v - rows[i][k] * w for v, w in zip(rows[i], rows[k], strict=True)]
    return list(zip(*(row[n:] for row in rows), strict=True))


def _squared_error(column, x):
    return sum((F(float(v)) - w) ** 2 for v, w in zip(column, x, strict=True))


def _corrupt(monkeypatch, change, *, succeed=False):
    """Change what the kernels return. With `succeed`, every status also reports success."""
    execute = _shifted_cholesky.run

    def run(program, inputs, backend):
        # Records past the query hold shared factors.
        record, *rest = execute(program, inputs, backend)
        value, status = record.value.copy(), record.status.copy()
        change(value)
        if succeed:
            status[...] = Status.OK
        return (replace(record, value=value, status=status), *rest)

    monkeypatch.setattr(_shifted_cholesky, "run", run)


def _assert_nothing(run, columns=3):
    """No column has a bound, a value or a successful status."""
    result = run.results[0]
    assert run.bounds == ((None,) * columns,)
    assert np.all(result.status != Status.OK) and np.isnan(result.value).all()


# What a call certifies


@pytest.mark.parametrize("least", [0.5, 1e-3])
@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("kind", KINDS)
def test_both_sides_bracket_the_exact_error(kind, dtype, least, accepted):
    a, b = _matrix(kind, dtype=dtype, least=least), _rhs(dtype=dtype)
    query = _query(kind, a, b)
    run = _check(query).run(query)
    (result,), (bounds,) = run.results, run.bounds
    assert result.value.dtype == dtype
    assert run.bound_established == ((True,) * 3,)
    norm, margins = np.linalg.norm(a.astype(np.float64), 2), set()
    for j, (errors, x) in enumerate(zip(bounds, _solutions(a, b), strict=True)):
        assert type(errors) is lean.SolveErrors and errors.column == j
        square = _squared_error(result.value[:, j], x)
        assert 0 < errors.forward.lower**2 <= square <= errors.forward.upper**2
        margins.add(round(float(errors.residual.upper / errors.forward.upper), 12))
        y, r = result.value[:, j].astype(np.float64), float(errors.residual.upper)
        backward = r / (norm * np.linalg.norm(y) + np.linalg.norm(b[:, j].astype(np.float64)))
        assert float(errors.backward.lower) <= backward * (1 + 1e-9)
        assert backward <= float(errors.backward.upper) * (1 + 1e-9)
        for side in fields(errors)[1:]:
            enclosure = getattr(errors, side.name)
            assert enclosure.tcb_tier is TcbTier.INDEPENDENTLY_CHECKED
            assert {type(enclosure.lower), type(enclosure.upper)} == {Fraction}
    # One margin serves all columns. It is close to the smallest eigenvalue and below it.
    (margin,) = margins
    smallest = np.linalg.eigvalsh(a.astype(np.float64))[0]
    assert 0.8 * smallest < margin < smallest * (1 + 1e-6)


@pytest.mark.parametrize("kind", KINDS)
def test_an_exact_answer_has_a_zero_error(kind, accepted):
    a = 4 * np.eye(5) - np.eye(5, k=1) - np.eye(5, k=-1)
    # The second column has a zero right-hand side, where the scale of the error vanishes.
    x = np.stack([np.arange(5.0), np.zeros(5)], axis=1)
    bounds = _certify(_query(kind, a, a @ x), x)
    for errors in bounds:
        for side in (errors.residual, errors.forward, errors.backward):
            assert side.lower == side.upper == 0 and side.decide(F(0)) is Verdict.PASS


@pytest.mark.parametrize("kind", KINDS)
def test_request_selects_a_bound_without_exact_agreement(kind, accepted):
    query = _query(kind, _matrix(kind), _rhs())
    plan = stx.plan(query)
    for checked in (
        lean.check(plan, lean_root=LEAN),
        lean.plan(query, lean_root=LEAN),
    ):
        assert checked.guarantees == (Guarantee.BOUND,) and checked.bound_available == (True,)
        assert "tier IndependentlyChecked" in checked.explain()
        assert "no exact agreement of the program" in checked.explain()
        assert "``checked" in checked.source and checked.run(query).bounds[0][0] is not None
    assert checked.rational_entries == 18 and "Exact rational checks" in checked.explain()
    accepted.clear()
    for attempt in (
        lambda: lean.check(plan, lean_root=LEAN, require="exact"),
        lambda: lean.plan(query, lean_root=LEAN, require="exact"),
    ):
        with pytest.raises(Unsupported, match="no proof of exact agreement"):
            attempt()
    assert not accepted


def test_the_statement_names_the_slots_of_the_query(accepted):
    a, b = _matrix("banded"), _rhs()
    bands = {k: np.diagonal(a, k).copy() for k in (-2, 0, 2)}
    query = stx.solve(stx.banded(tuple(bands.values()), tuple(bands), stx.positive_definite), b)
    source = _check(query).source
    # The band at distance one is missing on both sides.
    assert "def low (x : Inputs) (p i : ℕ) : ℕ :=\n  ((([some 1, none, some 0]" in source
    assert "def up (x : Inputs) (p i : ℕ) : ℕ :=\n  ((([some 1, none, some 2]" in source
    assert "stored binary64 6 2 (low x) (up x)" in source and "x 3 i j" in source
    single = _check(_query("dense", _matrix("dense", dtype=np.float32), _rhs(dtype=np.float32)))
    assert "dense binary32 6 6 (x 0)" in single.source and "binary64" not in single.source


@pytest.mark.parametrize("exponent", [-1060, -400, 400, 1000])
@pytest.mark.parametrize("kind", KINDS)
def test_extreme_scales_keep_a_positive_margin(kind, exponent):
    a = np.round(8 * _matrix(kind)) / 8 + 2 * np.eye(6)
    x = np.arange(6.0)[:, None]
    scaled = np.ldexp(a, exponent)
    assert np.array_equal(np.ldexp(scaled, -exponent), a)
    (errors,) = _certify(_query(kind, scaled, np.ldexp(a @ x, exponent)), x)
    assert errors.forward.upper == errors.residual.upper == 0


# The float factor and its success flag prove nothing


FORGERIES = {
    "zero factor": lambda a, shift, lower: (shift, 0 * lower),
    "factor of the unshifted matrix": lambda a, shift, lower: (shift, _band_factor(a, 0)),
    "factor of another matrix": lambda a, shift, lower: (shift, _band_factor(2 * a, 0.1)),
    "negative shift": lambda a, shift, lower: (Dyadic.of(-1.0), _band_factor(a, -1)),
}


def _band_factor(a, shift):
    lower = np.linalg.cholesky(a - shift * np.eye(len(a)))
    band = np.zeros_like(a)
    for p in range(len(a)):
        band[p, : len(a) - p] = np.diagonal(lower, -p)
    # The matrices of these tests have two bands below the diagonal.
    return band


@pytest.mark.parametrize("forgery", FORGERIES)
@pytest.mark.parametrize("kind", KINDS)
def test_a_wrong_factor_certifies_nothing_despite_a_success_flag(
    kind, forgery, accepted, monkeypatch
):
    a, b = _matrix(kind), _rhs()
    query = _query(kind, a, b)
    checked = _check(query)
    assert checked.run(query).bound_established == ((True,) * 3,)
    propose = _shifted_cholesky._propose

    def forged(stored):
        shift, lower = propose(stored)
        shift, lower = FORGERIES[forgery](a, shift, lower)
        return shift, lower[: len(stored.rows)]

    monkeypatch.setattr(_shifted_cholesky, "_propose", forged)
    # The solver itself succeeds, and its answer is accurate.
    assert np.all(stx.plan(query).results(query).status == Status.OK)
    run = checked.run(query)
    _assert_nothing(run)
    assert np.all(run.results[0].status == Status.UNRESOLVED)


@pytest.mark.parametrize("kind", KINDS)
def test_an_overstated_shift_never_raises_the_margin(kind, accepted, monkeypatch):
    """The defect grows with the claim, so the margin stays below the smallest eigenvalue."""
    a, b = _matrix(kind), _rhs()
    query = _query(kind, a, b)
    propose = _shifted_cholesky._propose
    monkeypatch.setattr(
        _shifted_cholesky, "_propose", lambda stored: (Dyadic.of(1.0), propose(stored)[1])
    )
    run = _check(query).run(query)
    value, (bounds,) = run.results[0].value, run.bounds
    for j, (errors, x) in enumerate(zip(bounds, _solutions(a, b), strict=True)):
        square = _squared_error(value[:, j], x)
        assert 0 < errors.forward.lower**2 <= square <= errors.forward.upper**2
        margin = float(errors.residual.upper / errors.forward.upper)
        assert margin < np.linalg.eigvalsh(a)[0] * (1 + 1e-9) < 1


SINGULAR = {
    "singular": np.ones((3, 3)),
    "indefinite": np.array([[1.0, 2.0, 0.0], [2.0, 1.0, 0.0], [0.0, 0.0, 1.0]]),
    "negative": -np.eye(3),
    "zero": np.zeros((3, 3)),
    "hidden": np.diag([1.0, -(2.0**-60), 1.0]),
}


@pytest.mark.parametrize("case", SINGULAR)
@pytest.mark.parametrize("kind", KINDS)
def test_no_shift_exists_for_a_matrix_that_is_not_definite(kind, case, accepted, monkeypatch):
    a, x = SINGULAR[case], np.ones((3, 1))
    query = _query(kind, a, a @ x)
    _corrupt(monkeypatch, lambda answer: np.copyto(answer, x), succeed=True)
    # The status reports success and the residual of the answer is exactly zero.
    run = _check(query).run(query)
    _assert_nothing(run, 1)
    assert run.results[0].status[0] == Status.UNRESOLVED
    # A claimed factor has no positive margin either, whatever the shift is.
    for shift in (2.0**-70, 0.5, 4.0):
        for factor in (np.zeros((3, 3)), np.eye(3), np.tril(np.ones((3, 3)))):
            certificate = DyadicCertificate.shifted_cholesky(a, factor, shift)
            assert certificate.stability.coercivity <= 0


# The coefficient is the one that the query stores


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("size", ["visible", "subnormal"])
@pytest.mark.parametrize("kind", KINDS)
def test_an_asymmetric_matrix_is_refused(kind, size, dtype, accepted, monkeypatch):
    a, b = _matrix(kind, dtype=dtype), _rhs(dtype=dtype)
    a[1, 0] = a[0, 1] = 0
    symmetric = _query(kind, a, b)
    assert _check(symmetric).run(symmetric).bound_established == ((True,) * 3,)
    # The factorization reads the lower triangle only.
    a[0, 1] = np.finfo(dtype).smallest_subnormal if size == "subnormal" else 1e-3
    query = _query(kind, a, b)
    _corrupt(monkeypatch, lambda answer: None, succeed=True)
    run = _check(query).run(query)
    _assert_nothing(run)
    assert np.all(run.results[0].status == Status.UNRESOLVED)


@pytest.mark.parametrize("kind", KINDS)
def test_zeros_of_opposite_sign_are_symmetric(kind, accepted):
    a = _matrix(kind)
    a[1, 0], a[0, 1] = 0.0, -0.0
    query = _query(kind, a, _rhs())
    assert _check(query).run(query).bound_established == ((True,) * 3,)


@contextmanager
def _flushing():
    torch = pytest.importorskip("torch")
    if not torch.set_flush_denormal(True):
        pytest.skip("This processor cannot flush subnormal numbers")
    try:
        yield
    finally:
        torch.set_flush_denormal(False)


@pytest.mark.torch
@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("kind", KINDS)
def test_a_processor_that_flushes_changes_no_verdict(kind, dtype):
    tiny = np.finfo(dtype).smallest_subnormal
    a, x = 2 * np.eye(6, dtype=dtype), np.ones((6, 1), dtype)
    b = a @ x
    b[0, 0] = 0
    x[0, 0] = tiny
    lopsided = a.copy()
    lopsided[0, 1] = tiny
    with _flushing():
        assert tiny * np.ones(1, dtype)[0] == 0
        (errors,) = _certify(_query(kind, a, b), x)
        refused = _certify(_query(kind, lopsided, b), x)
    assert refused == (None,)
    # The only residual is that of the subnormal entry.
    exact = 2 * F(1, 2 ** (149 if dtype == np.float32 else 1074))
    assert errors.residual.lower == errors.residual.upper == exact
    assert 0 < errors.forward.lower <= exact / 2 <= errors.forward.upper


@pytest.mark.parametrize("value", [np.nan, np.inf])
@pytest.mark.parametrize("kind", KINDS)
def test_a_matrix_that_is_not_finite_fails_every_column(kind, value, accepted, monkeypatch):
    a = _matrix(kind)
    a[2, 2] = value
    query = _query(kind, a, _rhs())
    _corrupt(monkeypatch, lambda answer: np.copyto(answer, 1), succeed=True)
    _assert_nothing(_check(query).run(query))


@pytest.mark.parametrize("kind", KINDS)
def test_the_residual_of_the_shifted_system_is_no_substitute(kind, accepted, monkeypatch):
    # `ShiftedCholesky.shifted_residual_alone` states this for one equation.
    a, b = _matrix(kind), _rhs()
    query = _query(kind, a, b)
    seen = []
    propose = _shifted_cholesky._propose

    def observed(stored):
        seen.append(propose(stored))
        return seen[-1]

    monkeypatch.setattr(_shifted_cholesky, "_propose", observed)
    assert _check(query).run(query).bound_established == ((True,) * 3,)
    shift, _ = seen[0]
    moved = a - float(shift.fraction) * np.eye(6)
    wrong = np.linalg.solve(moved, b)
    assert np.abs(moved @ wrong - b).max() < 1e-12
    _corrupt(monkeypatch, lambda answer: np.copyto(answer, wrong))
    run = _check(query).run(query)
    _assert_nothing(run)
    # The dyadic certificate brackets the large error of that answer.
    factor = np.linalg.cholesky(moved)
    certificate = DyadicCertificate.shifted_cholesky(a, factor, shift)
    for j, (errors, x) in enumerate(
        zip(certificate.solve_errors(b, wrong), _solutions(a, b), strict=True)
    ):
        residual, forward = errors.enclosures
        assert residual.lower > F(1, 100)
        assert forward.lower**2 <= _squared_error(wrong[:, j], x) <= forward.upper**2


# Columns fail alone


@pytest.mark.parametrize("value", [1e-3, np.inf, np.nan])
@pytest.mark.parametrize("kind", KINDS)
def test_a_corrupted_column_is_caught_alone_despite_a_success_flag(
    kind, value, accepted, monkeypatch
):
    query = _query(kind, _matrix(kind), _rhs())
    expected = _check(query).run(query)

    def change(answer):
        answer[3, 1] += value

    _corrupt(monkeypatch, change)
    run = _check(query).run(query)
    result = run.results[0]
    assert run.bounds[0][1] is None and run.bound_established == ((True, False, True),)
    np.testing.assert_array_equal(result.status, [Status.OK, Status.UNRESOLVED, Status.OK])
    assert np.isnan(result.value[:, 1]).all() and np.isnan(result.diagnostics.backward_error[1])
    for j in (0, 2):
        assert run.bounds[0][j] == expected.bounds[0][j]
        np.testing.assert_array_equal(result.value[:, j], expected.results[0].value[:, j])


@pytest.mark.parametrize("kind", KINDS)
def test_a_failed_column_is_not_upgraded_and_does_not_spread(kind, accepted):
    a, b = _matrix(kind), _rhs()
    healthy = _query(kind, a, b)
    expected = _check(healthy).run(healthy)
    broken = b.copy()
    broken[2, 1] = np.nan
    query = _query(kind, a, broken)
    run = _check(query).run(query)
    assert run.bound_established == ((True, False, True),)
    # The kernel's own failure code survives.
    np.testing.assert_array_equal(run.results[0].status, stx.plan(query).results(query).status)
    assert run.results[0].status[1] != Status.OK
    assert [run.bounds[0][j] for j in (0, 2)] == [expected.bounds[0][j] for j in (0, 2)]


@pytest.mark.parametrize("kind", KINDS)
def test_a_success_flag_cannot_exchange_columns(kind, accepted, monkeypatch):
    query = _query(kind, _matrix(kind), _rhs())

    def change(answer):
        answer[:, [0, 1]] = answer[:, [1, 0]]

    _corrupt(monkeypatch, change)
    assert _check(query).run(query).bound_established == ((False, False, True),)


# Evidence belongs to one call


@pytest.mark.parametrize("changed", ["a", "b"])
@pytest.mark.parametrize("kind", KINDS)
def test_each_call_measures_its_own_inputs(kind, changed, accepted):
    arrays = {"a": _matrix(kind), "b": _rhs()}
    first = _query(kind, **arrays)
    checked = _check(first)
    before = checked.run(first)
    other = {**arrays, changed: 2 * arrays[changed]}
    query = _query(kind, **other)
    after = checked.run(query)
    assert after.bounds != before.bounds
    for j, x in enumerate(_solutions(**other)):
        errors = after.bounds[0][j]
        square = _squared_error(after.results[0].value[:, j], x)
        assert errors.forward.lower**2 <= square <= errors.forward.upper**2
    # The earlier answer fails as an answer to the changed system.
    assert _certify(query, before.results[0].value) == (None,) * 3
    with pytest.raises(ValueError, match="differs from the checked"):
        checked.run(_query(kind, arrays["a"], arrays["b"][:, :2]))


@pytest.mark.parametrize("kind", KINDS)
def test_a_kernel_cannot_change_what_its_answer_is_compared_with(kind, accepted, monkeypatch):
    query = _query(kind, _matrix(kind), _rhs())
    execute = _shifted_cholesky.run

    def run(program, inputs, backend):
        records = execute(program, inputs, backend)
        for array in inputs:
            array[...] = 0
        return (replace(records[0], value=0 * records[0].value), *records[1:])

    monkeypatch.setattr(_shifted_cholesky, "run", run)
    # Zero solves the overwritten system and not the original one.
    _assert_nothing(_check(query).run(query))


def test_witnesses_are_bound_to_their_arrays():
    a, b = _matrix("dense"), _rhs()
    x = np.linalg.solve(a, b)
    factor = np.linalg.cholesky(a - 0.25 * np.eye(6))
    certificate = DyadicCertificate.shifted_cholesky(a, factor, 0.25)
    column = certificate.solve_errors(b, x)[0]
    column.verify(a, b[:, 0], x[:, 0])
    other = _matrix("banded")
    for wrong in ((other, b[:, 0], x[:, 0]), (a, b[:, 1], x[:, 0]), (a, b[:, 0], x[:, 1])):
        with pytest.raises(ValueError, match="differs from the one"):
            column.verify(*wrong)
    with pytest.raises(ValueError, match="rejected this witness"):
        DyadicCertificate.shifted_cholesky(a, factor, 0.25, defect=0)
    larger = certificate._witness._replace(shift=Dyadic.of(0.375))
    object.__setattr__(certificate, "_witness", larger)
    with pytest.raises(ValueError, match="rejected this witness"):
        certificate.solve_errors(b, x)


def _evidence(monkeypatch, query):
    """The arrays, witness and scale of the first column of one call."""
    seen = []
    propose = _shifted_cholesky._Scale.propose

    def observed(arrays, solve, norm):
        scale = propose(arrays, solve, norm)
        seen.append((arrays, solve, scale))
        return scale

    monkeypatch.setattr(_shifted_cholesky._Scale, "propose", observed)
    value = stx.plan(query).results(query).value
    assert None not in _certify(query, value)
    return seen[0]


def _unit(x, step):
    return Dyadic(x.man + step, x.exp)


TIGHTER = {
    "column": lambda s: s._replace(column=6),
    "norm_lower": lambda s: s._replace(norm_lower=_unit(s.norm_lower, 2)),
    "answer lower": lambda s: s._replace(answer=(_unit(s.answer[0], 2), s.answer[1])),
    "answer upper": lambda s: s._replace(answer=(s.answer[0], _unit(s.answer[1], -2))),
    "rhs lower": lambda s: s._replace(rhs=(_unit(s.rhs[0], 2), s.rhs[1])),
    "rhs upper": lambda s: s._replace(rhs=(s.rhs[0], _unit(s.rhs[1], -2))),
    "lower": lambda s: s._replace(lower=_unit(s.lower, 2)),
    "upper": lambda s: s._replace(upper=_unit(s.upper, -2)),
}


@pytest.mark.parametrize("part", TIGHTER)
def test_a_scale_that_claims_too_much_is_rejected(part, monkeypatch):
    query = _query("banded", _matrix("banded"), _rhs())
    arrays, solve, scale = _evidence(monkeypatch, query)
    assert scale.accepts(arrays, solve)
    assert not TIGHTER[part](scale).accepts(arrays, solve)
    monkeypatch.setattr(_shifted_cholesky._Scale, "propose", lambda *given: TIGHTER[part](scale))
    with pytest.raises(ValueError, match="rejected its own proposal"):
        _certify(query, stx.plan(query).results(query).value)


def test_a_changed_program_is_refused(accepted):
    query = _query("dense", _matrix("dense"), _rhs())
    checked = _check(query)
    program = checked._execution._program
    object.__setattr__(checked._execution, "_program", replace(program, results=()))
    with pytest.raises(ValueError, match="changed"):
        checked.run(query)


def test_saved_evidence_belongs_to_one_query(accepted, tmp_path):
    query = _query("dense", _matrix("dense"), _rhs())
    _check(query).save_evidence(tmp_path / "evidence.json")
    assert _check(query, evidence=tmp_path / "evidence.json").fingerprint
    with pytest.raises(ValueError, match="evidence differs"):
        _check(_query("banded", _matrix("banded"), _rhs()), evidence=tmp_path / "evidence.json")


# The size limit and formation


def _tridiagonal(n, m=1):
    bands = np.full(n, 4.0), np.full(n - 1, -1.0), np.full(n - 1, -1.0)
    return stx.solve(stx.banded(bands, (0, -1, 1), stx.positive_definite), np.ones((n, m)))


LARGE = {
    "order": lambda: _tridiagonal(_shifted_cholesky.MAX_ORDER + 1),
    "products": lambda: _query("dense", 2 * np.eye(200), np.ones((200, 1))),
    "columns": lambda: _tridiagonal(1024, 1024),
}


@pytest.mark.parametrize("case", LARGE)
def test_a_system_beyond_the_limit_has_diagnostic_evidence_only(case, unreachable, monkeypatch):
    query = LARGE[case]()
    plan = stx.plan(query)
    monkeypatch.setattr(_planning, "select_verified", lambda *a, **k: pytest.fail("searched"))
    for require in ("bound", "exact"):
        for attempt in (
            lambda require=require: lean.check(plan, lean_root=LEAN, require=require),
            lambda require=require: lean.plan(query, lean_root=LEAN, require=require),
        ):
            with pytest.raises(Unsupported, match="only Diagnostic evidence.*beyond the exact"):
                attempt()
    # Neither class can be used to get around the refusal.
    options = {"lean_root": LEAN, "timeout": 1}
    with pytest.raises(Unsupported, match="exact checks cover an order"):
        _shifted_cholesky.CheckedDefiniteSolve(plan._layout, plan._program, (0,), **options)
    with pytest.raises(NotImplementedError):
        _shifted_cholesky.LargeDefiniteSolve(plan._layout, plan._program, (0,), **options)


def test_the_limit_is_exact(accepted, monkeypatch):
    query = _query("banded", _matrix("banded"), _rhs())
    # 6 · 3 · 4 / 2 products for the defect and 3 · 6 · 5 for the residuals.
    assert _system(query).products == 36 + 90
    assert _system(_query("dense", _matrix("dense"), _rhs())).products == 6 * 6 * 7 // 2 + 198
    monkeypatch.setattr(_shifted_cholesky, "MAX_PRODUCTS", 126)
    assert _check(query).run(query).bound_established == ((True,) * 3,)
    monkeypatch.setattr(_shifted_cholesky, "MAX_PRODUCTS", 125)
    with pytest.raises(Unsupported, match="only Diagnostic evidence"):
        _check(query)


def test_a_banded_system_is_never_formed(accepted):
    n = 2000
    query = _tridiagonal(n, 2)
    checked = lean.plan(query, lean_root=LEAN, limits=stx.Limits(max_dense_entries=0))
    tracemalloc.start()
    try:
        run = checked.run(query)
        _, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    assert run.bound_established == ((True, True),)
    assert peak < n * n * 8 / 2


# Queries outside the contract


def _refused():
    a, b = _matrix("dense"), _rhs()
    definite = stx.positive_definite
    bands = np.full(6, 4.0), np.ones(5), np.ones(5)
    return {
        "promise": (stx.solve(stx.dense(a), b), "promise positive_definite"),
        "vector": (stx.solve(stx.dense(a, definite), b[:, 0]), "matrix RHS"),
        "complex": (stx.solve(stx.dense(a + 0j, definite), b + 0j), "real inputs"),
        "mixed": (stx.solve(stx.dense(a, definite), b.astype(np.float32)), "one dtype"),
        "one side": (stx.solve(stx.banded(bands[:2], (0, -1), definite), b), "both of its sides"),
        "no diagonal": (
            stx.solve(stx.banded(bands[1:], (-1, 1), definite), b),
            "both of its sides",
        ),
        "product": (stx.dense(a, definite) @ b, "plain NumPy solve"),
    }


@pytest.mark.parametrize("case", _refused())
def test_other_queries_have_no_bound(case, unreachable):
    query, reason = _refused()[case]
    layout, _ = _planning.separate_inputs(query)
    for checker in (_shifted_cholesky.CheckedDefiniteSolve, _shifted_cholesky.LargeDefiniteSolve):
        with pytest.raises(Unsupported, match=reason):
            checker._admits(layout, (0,))
    with pytest.raises(Unsupported):
        lean.plan(query, lean_root=LEAN)


# Records that only a changed plan or a raw operator can hold. Lean never sees one.


class Loose(int):
    """An integer that equals its value and hashes as an object of its own."""

    def __hash__(self):
        return id(self)


def _layers(offsets):
    """Bands of a 4 × 4 matrix that differ, so that dropping one changes the matrix."""
    sizes = {0: 2.0, 1: 2.0**-50}
    return tuple(
        np.full(4 - abs(k), 0.0 if i > 2 else sizes[abs(k)]) for i, k in enumerate(offsets)
    )


@pytest.mark.parametrize("kind", [int, Loose])
def test_repeated_offsets_are_refused_before_lean(kind, unreachable):
    """The operator adds both bands at one offset. A record by offset would keep the last."""
    offsets = (0, kind(1), kind(-1), 1, -1)
    raw = Banded(_layers(offsets), offsets)
    query = stx.solve(stx.assume(raw, stx.positive_definite), np.ones((4, 2)))
    for attempt in (
        lambda: lean.check(stx.plan(query), lean_root=LEAN),
        lambda: lean.plan(query, lean_root=LEAN),
    ):
        with pytest.raises(Unsupported, match="distinct integer offsets"):
            attempt()


def test_public_bands_have_plain_distinct_offsets():
    offsets = (0, Loose(1), Loose(-1), 1, -1)
    with pytest.raises(ValueError, match="distinct offset"):
        stx.banded(_layers(offsets), offsets, stx.positive_definite)
    matrix = stx.banded(_layers(offsets[:3]), offsets[:3], stx.positive_definite)
    assert [type(k) for k in matrix.offsets] == [int] * 3 and matrix.offsets == (0, 1, -1)


def _altered(kind, change):
    """The plan of one query with a change to its stored coefficient or right-hand side."""
    plan = stx.plan(_query(kind, _matrix(kind), _rhs()))
    q = plan._layout.tree
    a, b = change(q.operator.operand, q.vector)
    tree = replace(q, operator=replace(q.operator, operand=a), vector=b)
    # A copy, since plans are shared. Construction would already read the layout.
    plan = replace(plan)
    object.__setattr__(plan, "_layout", InputLayout(tree, plan._layout.backend))
    return plan


def _offsets(*offsets):
    return lambda a, b: (replace(a, offsets=offsets), b)


def _band(i, **fields):
    def change(a, b):
        bands = list(a.bands)
        bands[i] = replace(bands[i], **fields)
        return replace(a, bands=tuple(bands)), b

    return change


# The stored offsets are 0, -1, 1, -2 and 2, in the slots 0 to 4. The right-hand side is slot 5.
MALFORMED = {
    "bool offset": ("banded", _offsets(0, -1, True, -2, 2), "distinct integer offsets"),
    "NumPy offset": ("banded", _offsets(0, -1, np.int64(1), -2, 2), "distinct integer offsets"),
    "offset outside": ("banded", _offsets(0, -1, 1, -6, 6), "distinct integer offsets"),
    "missing band": ("banded", _offsets(0, -1, 1, -2, 2, 3), "one band for"),
    "short band": ("banded", _band(3, shape=(3,)), "length"),
    "matrix band": ("banded", _band(3, shape=(4, 1)), "length"),
    "rectangular": (
        "dense",
        lambda a, b: (replace(a, matrix=replace(a.matrix, shape=(6, 5))), b),
        "square",
    ),
    "text slot": ("banded", _band(1, index="1"), "input slots"),
    "bool slot": ("banded", _band(1, index=True), "input slots"),
    "repeated slot": ("banded", _band(1, index=0), "input slots"),
    "missing slot": ("banded", _band(1, index=9), "input slots"),
    "negative slot": ("banded", _band(0, index=-1), "input slots"),
    "repeated right-hand side": (
        "dense",
        lambda a, b: (a, replace(b, index=0)),
        "input slots",
    ),
    # NumPy reads None as float64, and None then equals that dtype.
    "band without dtype": ("banded", _band(1, dtype=None), "one dtype"),
    "right-hand side without dtype": (
        "dense",
        lambda a, b: (a, replace(b, dtype=None)),
        "one dtype",
    ),
}


@pytest.mark.parametrize("case", MALFORMED)
def test_a_malformed_layout_is_refused_before_lean(case, unreachable):
    kind, change, reason = MALFORMED[case]
    plan = _altered(kind, change)
    for checker in (_shifted_cholesky.CheckedDefiniteSolve, _shifted_cholesky.LargeDefiniteSolve):
        with pytest.raises(Unsupported, match=reason):
            checker._admits(plan._layout, (0,))
    with pytest.raises(Unsupported, match=reason):
        lean.check(plan, lean_root=LEAN)


def _first(**fields):
    return lambda p: replace(p, results=(replace(p.results[0], **fields), *p.results[1:]))


def _metrics(change):
    return lambda p: _first(diagnostics=tuple(change(dict(p.results[0].diagnostics)).items()))(p)


def _unbound(value):
    return replace(value, guards=())


PROGRAMS = {
    "no result": lambda p: replace(p, results=()),
    "shared factor first": lambda p: replace(p, results=p.results[::-1]),
    "no diagnostics": _first(diagnostics=()),
    "no backward error": _metrics(lambda m: {k: m[k] for k in m if k != "backward_error"}),
    "renamed diagnostic": _metrics(
        lambda m: {"error" if k == "backward_error" else k: v for k, v in m.items()}
    ),
    "diagnostic of another shape": lambda p: _metrics(
        lambda m: {**m, "backward_error": p.results[0].value}
    )(p),
    "tuple value": lambda p: _first(value=(p.results[0].value,))(p),
    "coefficient as value": lambda p: _first(value=p.inputs[0])(p),
    "diagnostic as status": lambda p: _first(status=dict(p.results[0].diagnostics)["rhs_norm"])(p),
    "unbound value": lambda p: _first(value=_unbound(p.results[0].value))(p),
    "unbound status": lambda p: _first(status=_unbound(p.results[0].status))(p),
    "extra input": lambda p: replace(p, inputs=(*p.inputs, _unbound(p.inputs[0]))),
    "exchanged inputs": lambda p: replace(p, inputs=p.inputs[::-1]),
}


@pytest.mark.parametrize("case", PROGRAMS)
@pytest.mark.parametrize("kind", KINDS)
def test_a_malformed_program_is_refused_before_lean(kind, case, unreachable):
    plan = stx.plan(_query(kind, _matrix(kind), _rhs()))
    program = PROGRAMS[case](plan._program)
    wrong = replace(plan, _assembled=replace(plan._assembled, program=program))
    with pytest.raises(Unsupported, match="checked program"):
        lean.check(wrong, lean_root=LEAN)


@pytest.mark.parametrize("failing", [True, False], ids=["failing", "benign"])
@pytest.mark.parametrize("kind", KINDS)
def test_a_dead_instruction_is_refused_before_lean(kind, failing, unreachable):
    """No proof reads the program, but each call would run an instruction no result needs."""
    query = _query(kind, _matrix(kind), _rhs())
    plan = stx.plan(query)
    program = plan._program
    ins = next(i for i in program.body if i.op == "all") if failing else program.body[0]
    static = (("axis", (5,)),) if failing else ins.static
    dead = replace(ins, static=static, outputs=tuple(replace(v) for v in ins.outputs))
    program = replace(program, body=(*program.body, dead))
    wrong = replace(plan, _assembled=replace(plan._assembled, program=program))
    if failing:
        with pytest.raises(np.exceptions.AxisError):
            _shifted_cholesky.run(program, _planning.separate_inputs(query)[1], by_name("numpy"))
    with pytest.raises(Unsupported, match="must feed one of its results"):
        lean.check(wrong, lean_root=LEAN)


def _set(record, name, value):
    object.__setattr__(record, name, value)


# Construction would already read these fields, so the finished program is changed in place.
SPOILED = {
    "fractional size": lambda p: _set(p.results[0].value, "shape", (6.5, 3)),
    "text size": lambda p: _set(p.results[0].status, "shape", ("bad",)),
    "no size": lambda p: _set(p.results[0].status, "shape", (None,)),
    "no shape": lambda p: _set(p.results[0].status, "shape", None),
    "fractional input size": lambda p: _set(p.inputs[-1], "shape", (6.5, 3)),
    "diagnostic without dtype": lambda p: _set(p.results[0].diagnostics[0][1], "dtype", None),
    "value without dtype": lambda p: _set(p.results[0].value, "dtype", None),
    "input without dtype": lambda p: _set(p.inputs[0], "dtype", None),
    "diagnostic without value": lambda p: _set(p.results[0], "diagnostics", (("rhs_norm",),)),
    "diagnostics without pairs": lambda p: _set(p.results[0], "diagnostics", (None,)),
    "no diagnostics record": lambda p: _set(p.results[0], "diagnostics", None),
    "list as value": lambda p: _set(p.results[0], "value", []),
}


@pytest.mark.parametrize("case", SPOILED)
@pytest.mark.parametrize("kind", KINDS)
def test_a_spoiled_record_is_refused_before_lean(kind, case, unreachable):
    plan = stx.plan(_query(kind, _matrix(kind), _rhs()))
    program = deepcopy(plan._program)
    wrong = replace(plan, _assembled=replace(plan._assembled, program=program))
    SPOILED[case](program)
    with pytest.raises(Unsupported, match="checked program"):
        lean.check(wrong, lean_root=LEAN)


class Flag(str):
    """Text that claims to be the weaker contract, whatever it says."""

    def __eq__(self, other):
        return other == "bound"

    def __hash__(self):
        return hash("bound")


@pytest.mark.parametrize("kind", KINDS)
def test_a_text_subclass_cannot_name_the_contract(kind, unreachable):
    query = _query(kind, _matrix(kind), _rhs())
    for attempt in (
        lambda: lean.check(stx.plan(query), lean_root=LEAN, require=Flag("exact")),
        lambda: lean.plan(query, lean_root=LEAN, require=Flag("exact")),
    ):
        with pytest.raises(ValueError, match='require must be "bound" or "exact"'):
            attempt()


# Lean


@pytest.mark.slow
@pytest.mark.parametrize("kind", KINDS)
def test_lean_accepts_the_bound_of_the_selected_program(kind, lean_library):
    query = _query(kind, _matrix(kind), _rhs())
    checked = lean.plan(query, lean_root=LEAN, timeout=600)
    assert checked.guarantees == (Guarantee.BOUND,)
    assert checked.run(query).bound_established == ((True,) * 3,)


# Each change drops or exchanges one premise of the emitted theorem.
MUTATIONS = {
    "symmetry": (
        "(mirror : mirrorCheck binary64 6 2 (low x) (up x)",
        "(mirror : mirrorCheck binary64 6 2 (low x) (low x)",
    ),
    "margin": ("norm (σ - δ) (w j)", "norm σ (w j)"),
    "right-hand side": (
        "(low x) (fun i => x 5 i j) (fun i => y i j) norm (σ",
        "(low x) (fun i => x 4 i j) (fun i => y i j) norm (σ",
    ),
    "width": ("defectCheck binary64 6 2", "defectCheck binary64 6 1"),
}


@pytest.mark.slow
@pytest.mark.parametrize("case", MUTATIONS)
def test_lean_rejects_a_statement_without_its_premise(case, lean_library, monkeypatch):
    emit = _shifted_cholesky._source
    before, after = MUTATIONS[case]

    def mutated(system):
        source, required = emit(system)
        assert source.count(before) == 1
        return source.replace(before, after), required

    monkeypatch.setattr(_shifted_cholesky, "_source", mutated)
    with pytest.raises(ProofRejected):
        _check(_query("banded", _matrix("banded"), _rhs()), timeout=600)


def _instance(arrays, solve, scale, up):
    """Literal bits and witnesses of one column, with the four checks of the theorem."""
    matrix, b, y = arrays
    f, n, width = matrix.format, len(b.rows[0]), len(matrix.rows) - 1
    number = _dyadic._number
    w = ", ".join(map(number, solve.bounds))
    parts = (scale.norm_lower, *scale.answer, *scale.rhs, scale.lower, scale.upper)
    s = f"⟨{scale.column}, {', '.join(map(number, parts))}⟩"
    factor = ", ".join(f"[{', '.join(map(number, row))}]" for row in solve.shifted.factor)
    return f"""import Structax.ErrorBounds.ShiftedCholesky
open Structax.ErrorBounds.Dyadic Structax.ErrorBounds.ShiftedCholesky
def low : ℕ → ℕ → ℕ := {_dyadic._patterns(matrix)}
def up : ℕ → ℕ → ℕ := {_dyadic._patterns(matrix._replace(rows=up))}
def b : ℕ → ℕ := {_dyadic._patterns(b)}
def y : ℕ → ℕ := {_dyadic._patterns(y)}
def l : ℕ → ℕ → Number := fun p j => (([{factor}] : List (List Number)).getD p []).getD j 0
def σ : Number := {number(solve.shifted.shift)}
def δ : Number := {number(solve.shifted.defect)}
def norm : Number := {number(solve.norm)}
def w : Bounds := ⟨{w}⟩
def s : Scale := {s}
def mirror : Bool := mirrorCheck {f} {n} {width} low up
def shift : Bool := defectCheck {f} {n} {width} low l σ δ
def column : Bool := columnCheck {f} {n} {width} low b y norm (σ - δ) w
def scale : Bool := backwardCheck {f} {n} {width} low b y norm w s
"""


@pytest.mark.slow
@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_the_kernel_agrees_with_every_check_of_one_call(dtype, lean_library, monkeypatch, tmp_path):
    query = _query("banded", _matrix("banded", dtype=dtype), _rhs(dtype=dtype))
    arrays, solve, scale = _evidence(monkeypatch, query)
    mirrored = arrays[0].rows
    # One more unit in the last place of one entry above the diagonal.
    lopsided = (mirrored[0], (mirrored[1][0] + 1, *mirrored[1][1:]), *mirrored[2:])
    cases = [
        (scale, mirrored, "mirror = true ∧ shift = true ∧ column = true ∧ scale = true"),
        (scale, lopsided, "mirror = false"),
        *((change(scale), mirrored, "scale = false") for change in TIGHTER.values()),
    ]
    header, body = "", ""
    for i, (claimed, up, goal) in enumerate(cases):
        lines = _instance(arrays, solve, claimed, up).splitlines(keepends=True)
        header = "".join(lines[:2])
        body += f"namespace Case{i}\n{''.join(lines[2:])}"
        body += f"example : {goal} := by decide +kernel\nend Case{i}\n"
    path = tmp_path / "Instances.lean"
    path.write_text(header + body, encoding="utf-8")
    result = subprocess.run(
        ["lake", "env", "lean", "-DwarningAsError=true", str(path)],
        cwd=LEAN,
        text=True,
        capture_output=True,
        timeout=600,
    )
    assert result.returncode == 0 and not result.stdout, result.stdout + result.stderr


@pytest.mark.slow
def test_the_documented_example_has_a_bound(lean_library, monkeypatch):
    monkeypatch.chdir(LEAN.parent)
    page = LEAN.parent / "docs/concepts/lean-proofs.md"
    section = page.read_text(encoding="utf-8").split("### Bounding the errors of a definite", 1)[1]
    scope = {}
    exec(compile(section.split("```py\n", 1)[1].split("```", 1)[0], str(page), "exec"), scope)
    assert scope["run"].bound_established == ((True, True),)
