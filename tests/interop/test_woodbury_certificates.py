"""Two-sided errors of a solve with a positive diagonal plus a Gram, D + U Uᵀ.

The slow cases run Lean. The others replace its process and concern the runtime half: what
one call reads, what it certifies and which columns it refuses. The exact solutions come
from rational elimination on the original arrays, independent of the code under test.
"""

import tracemalloc
from contextlib import contextmanager
from dataclasses import fields, replace
from fractions import Fraction
from pathlib import Path

import numpy as np
import pytest

import structax as stx
from structax.errors import PlanningError, Unsupported
from structax.interop import lean
from structax.interop.lean import (
    Budget,
    Enclosure,
    Guarantee,
    TcbTier,
    Verdict,
    _bounds,
    _checked,
    _gram,
    _planning,
)
from structax.planner.verification import ProofRejected
from structax.result import Status

LEAN = Path(__file__).resolve().parents[2] / "lean"
LIMIT = stx.Limits(max_dense_entries=4)
F = Fraction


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


def _arrays(n=6, r=2, m=3, dtype=np.float64, spread=0):
    rng = np.random.default_rng(n + 10 * r + spread)
    d = np.geomspace(10.0**-spread, 1, n).astype(dtype)
    return d, rng.normal(size=(n, r)).astype(dtype), rng.normal(size=(n, m)).astype(dtype)


def _query(d, u, b):
    return stx.solve(stx.diag(d) + stx.low_rank(u), b)


def _check(query, **options):
    return lean.check(stx.plan(query, limits=LIMIT), lean_root=LEAN, **options)


def _exact(array):
    return [[F(float(x)) for x in row] for row in array]


def _solutions(d, u, b):
    """Solve by elimination on the exact entries of D + U Uᵀ, which only a test may form."""
    n, rows, rhs = len(d), _exact(u), _exact(b)
    a = [
        [sum(x * y for x, y in zip(rows[i], rows[j], strict=True)) for j in range(n)] + rhs[i]
        for i in range(n)
    ]
    for i in range(n):
        a[i][i] += F(float(d[i]))
    for k in range(n):
        pivot = next(i for i in range(k, n) if a[i][k])
        a[k], a[pivot] = a[pivot], a[k]
        a[k] = [v / a[k][k] for v in a[k]]
        for i in range(n):
            if i != k and a[i][k]:
                a[i] = [v - a[i][k] * w for v, w in zip(a[i], a[k], strict=True)]
    return list(zip(*(row[n:] for row in a), strict=True))


def _squared_error(column, x):
    return sum((F(float(v)) - w) ** 2 for v, w in zip(column, x, strict=True))


def _corrupt(monkeypatch, change):
    """Change what the kernels return. The status and every float diagnostic still pass."""
    execute = _gram.run

    def run(program, inputs, backend):
        # Records past the query hold shared factors.
        record, *rest = execute(program, inputs, backend)
        value = record.value.copy()
        change(value)
        return (replace(record, value=value), *rest)

    monkeypatch.setattr(_gram, "run", run)


# What a call certifies


@pytest.mark.parametrize("spread", [0, 6])
@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_both_sides_bracket_the_exact_error(dtype, spread, accepted):
    d, u, b = _arrays(dtype=dtype, spread=spread)
    query = _query(d, u, b)
    run = _check(query).run(query)
    (result,), (bounds,) = run.results, run.bounds
    assert result.value.dtype == dtype
    assert run.bound_established == ((True,) * 3,)
    for j, (errors, x) in enumerate(zip(bounds, _solutions(d, u, b), strict=True)):
        assert type(errors) is lean.SolveErrors and errors.column == j
        square = _squared_error(result.value[:, j], x)
        assert 0 < errors.forward.lower**2 <= square <= errors.forward.upper**2
        # The factor of the upper side is the smallest entry of D, with no estimate.
        assert errors.forward.upper == errors.residual.upper / F(float(min(d)))
        for side in fields(errors)[1:]:
            enclosure = getattr(errors, side.name)
            assert enclosure.tcb_tier is TcbTier.INDEPENDENTLY_CHECKED
            assert {type(enclosure.lower), type(enclosure.upper)} == {Fraction}


def test_a_transposed_factor_has_the_same_evidence(accepted):
    d, u, b = _arrays()
    plain = _query(d, u, b)
    stored = u.T.copy()
    a = stx.diag(d) + stx.dense(stored).T @ stx.dense(stored)
    query = stx.solve(a, b)
    first, second = _check(plain).run(plain), _check(query).run(query)
    for (result, errors), x in zip(
        ((second.results[0].value[:, j], second.bounds[0][j]) for j in range(3)),
        _solutions(d, u, b),
        strict=True,
    ):
        assert errors.forward.lower**2 <= _squared_error(result, x) <= errors.forward.upper**2
    assert first.bound_established == second.bound_established == ((True,) * 3,)
    assert "(.inl rfl)" in accepted[0] and "(.inr rfl)" in accepted[1]


def test_an_exact_answer_has_a_zero_error(accepted):
    # A is the identity plus a matrix of ones, and (1, 1, 1) solves it for (4, 4, 4).
    query = _query(np.ones(3), np.ones((3, 1)), np.full((3, 1), 4.0))
    ((errors,),) = _check(query).run(query).bounds
    assert (errors.forward.lower, errors.forward.upper) == (0, 0)
    assert errors.backward.upper == 0 and errors.forward.decide(F(0)) is Verdict.PASS


def test_request_selects_the_contract(accepted):
    d, u, b = _arrays()
    query = _query(d, u, b)
    plan = stx.plan(query, limits=LIMIT)
    bound = lean.check(plan, lean_root=LEAN)
    exact = lean.check(plan, lean_root=LEAN, require="exact")
    chosen = lean.plan(query, lean_root=LEAN, limits=LIMIT)
    weaker = lean.plan(query, lean_root=LEAN, limits=LIMIT, require="exact")
    for checked in (bound, chosen):
        assert checked.guarantees == (Guarantee.BOUND,) and checked.bound_available == (True,)
        assert "theorem bounded" in checked.source and "``bounded" in checked.source
        assert "tier IndependentlyChecked" in checked.explain()
    assert chosen.rational_entries == b.size and "Exact rational checks" in chosen.explain()
    for checked in (exact, weaker):
        # Both routes select the same exact contract.
        assert checked.guarantees == (Guarantee.EXACT,)
        assert checked.run(query).bounds == (None,)
        assert "bounded" not in checked.source
    assert weaker.rational_entries == 0
    assert weaker.source == exact.source
    assert bound.fingerprint != exact.fingerprint
    np.testing.assert_array_equal(
        bound.run(query).results[0].value, exact.run(query).results[0].value
    )


# Formation limits


def test_the_updated_matrix_is_never_formed(accepted):
    n = 1500
    d, u, b = _arrays(n, 2, 2)
    query = _query(d, u, b)
    # Only the 2 × 2 core may be dense.
    checked = _check(query)
    tracemalloc.start()
    try:
        run = checked.run(query)
        _, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    assert run.bound_established == ((True, True),)
    assert peak < n * n * 8 / 2


def test_a_limit_below_the_core_is_refused(unreachable):
    query = _query(*_arrays())
    with pytest.raises(PlanningError):
        lean.plan(query, lean_root=LEAN, limits=stx.Limits(max_dense_entries=0))


# Premises that fail


@pytest.mark.parametrize("entry", [0.0, -0.5])
def test_a_diagonal_that_is_not_positive_certifies_nothing(entry, accepted):
    d, u, b = _arrays()
    # The update makes A positive definite, so the solve itself is accurate.
    d[0], u[0, 0] = entry, 4.0
    assert np.linalg.eigvalsh(np.diag(d) + u @ u.T)[0] > 0
    query = _query(d, u, b)
    run = _check(query).run(query)
    assert run.bounds == ((None,) * 3,)
    assert np.all(run.results[0].status != Status.OK) and np.isnan(run.results[0].value).all()
    if entry:
        # The float solver reports success. It proves nothing about coercivity.
        plain = _check(query, require="exact").run(query).results[0]
        assert np.all(plain.status == Status.OK)
        assert np.all(run.results[0].status == Status.UNRESOLVED)
        assert np.isnan(run.results[0].diagnostics.backward_error).all()


@pytest.mark.parametrize("slot", ["d", "u"])
@pytest.mark.parametrize("value", [np.nan, np.inf])
def test_a_coefficient_that_is_not_finite_fails_every_column(slot, value, accepted):
    arrays = dict(zip("dub", _arrays(), strict=True))
    arrays[slot].flat[1] = value
    query = _query(**arrays)
    run = _check(query).run(query)
    assert run.bounds == ((None,) * 3,)
    assert np.all(run.results[0].status != Status.OK)


def test_a_failed_column_is_not_upgraded_and_does_not_spread(accepted):
    d, u, b = _arrays()
    healthy = _query(d, u, b)
    expected = _check(healthy).run(healthy)
    broken = b.copy()
    broken[2, 1] = np.nan
    query = _query(d, u, broken)
    run = _check(query).run(query)
    plain = _check(query, require="exact").run(query).results[0]
    assert run.bound_established == ((True, False, True),)
    # The kernel's own failure code survives.
    np.testing.assert_array_equal(run.results[0].status, plain.status)
    assert run.results[0].status[1] != Status.OK
    assert [run.bounds[0][j] for j in (0, 2)] == [expected.bounds[0][j] for j in (0, 2)]


@pytest.mark.parametrize("value", [1e-3, np.inf, np.nan])
def test_a_corrupted_column_is_caught_alone_despite_a_success_flag(value, accepted, monkeypatch):
    d, u, b = _arrays()
    query = _query(d, u, b)
    expected = _check(query).run(query)

    def change(answer):
        answer[3, 1] += value

    _corrupt(monkeypatch, change)
    # The flag and the diagnostics were measured before the change, and still report success.
    run = _check(query).run(query)
    result = run.results[0]
    assert run.bound_established == ((True, False, True),)
    np.testing.assert_array_equal(result.status, [Status.OK, Status.UNRESOLVED, Status.OK])
    assert np.isnan(result.value[:, 1]).all() and np.isnan(result.diagnostics.backward_error[1])
    for j in (0, 2):
        assert run.bounds[0][j] == expected.bounds[0][j]
        np.testing.assert_array_equal(result.value[:, j], expected.results[0].value[:, j])


def test_a_success_flag_cannot_exchange_columns(accepted, monkeypatch):
    query = _query(*_arrays())

    def change(answer):
        answer[:, [0, 1]] = answer[:, [1, 0]]

    _corrupt(monkeypatch, change)
    assert _check(query).run(query).bound_established == ((False, False, True),)


def test_the_core_residual_does_not_stand_in_for_the_original(accepted, monkeypatch):
    # `WoodburyCertificate.core_residual_alone` has the numbers of the first row, where
    # x is 1/2. The core residual divided by the smallest entry of D is below the error.
    d, (u, b, y) = np.full(3, 9.0), (np.array([[v], [0.0], [0.0]]) for v in (3.0, 9.0, 1.0))
    z = 0.0
    core = abs(3 * (9 / 9) - (1 + 3 * 3 / 9) * z)
    assert F(core) / 9 < F(1, 2)
    budget = Budget.diagonal(d).low_rank(Budget.dense(u))
    (errors,) = budget.solve_errors((d, u), b, y)
    assert errors.residual.lower == errors.residual.upper == 9
    assert errors.forward.lower == errors.forward.upper / 2 == F(1, 2)
    query = _query(d, u, b)
    _corrupt(monkeypatch, lambda answer: np.copyto(answer, y))
    run = _check(query).run(query)
    assert run.bounds == ((None,),) and run.results[0].status[0] == Status.UNRESOLVED


# Subnormal numbers


@pytest.fixture(params=["emulated", pytest.param("torch", marks=pytest.mark.torch)])
def flushing(request, monkeypatch):
    """Lose subnormal numbers in each conversion, or in all arithmetic of the processor."""

    @contextmanager
    def emulated():
        def convert(x):
            return 0.0 if abs(x) < np.finfo(x.dtype).tiny else float(x)

        with monkeypatch.context() as patch:
            patch.setattr(_bounds, "float", convert, raising=False)
            yield

    @contextmanager
    def processor():
        if not torch.set_flush_denormal(True):
            pytest.skip("This processor cannot flush subnormal numbers")
        try:
            yield
        finally:
            torch.set_flush_denormal(False)

    if request.param == "emulated":
        return emulated
    torch = pytest.importorskip("torch")
    return processor


SUBNORMAL = {np.float32: F(1, 2**149), np.float64: F(1, 2**1074)}


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_a_flushed_subnormal_stays_in_the_residual(dtype, accepted, flushing, monkeypatch):
    u, b, y = np.zeros((6, 2), dtype), np.zeros((6, 1), dtype), np.zeros((6, 1), dtype)
    u[0, 0], u[1, 0] = 1, np.finfo(dtype).smallest_subnormal
    b[0, 0], y[0, 0] = 2, 1
    query = _query(np.ones(6, dtype), u, b)
    checked = _check(query)
    # What a kernel returns that flushes. It misses the second row by the subnormal.
    _corrupt(monkeypatch, lambda answer: np.copyto(answer, y))
    with flushing():
        run = checked.run(query)
    ((errors,),) = run.bounds
    assert run.results[0].status[0] == Status.OK
    t = SUBNORMAL[dtype]
    assert errors.residual.lower == errors.residual.upper == t
    assert 0 < errors.forward.lower < errors.forward.upper == t
    assert errors.backward.lower > 0


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_the_sign_of_a_flushed_diagonal_is_read(dtype, flushing):
    info = np.finfo(dtype)
    word = np.dtype(f"uint{info.bits}")
    positive = np.array([1, 1], word).view(dtype)
    negative = np.array([1 + (1 << (info.bits - 1))] * 2, word).view(dtype)
    u, zero, one = (np.full((2, 1), v, dtype) for v in (0, 0, 1))
    with flushing():
        (exact,) = _gram._certify_columns(positive, u, positive[:, None], one)
        (wrong,) = _gram._certify_columns(positive, u, positive[:, None], zero)
        (indefinite,) = _gram._certify_columns(negative, u, negative[:, None], one)
    assert exact.forward.upper == 0
    # The residual is the whole right-hand side, which a flush turns into zero.
    assert wrong is None and indefinite is None


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_entries_are_decoded_from_their_bits(dtype, flushing):
    info, t = np.finfo(dtype), SUBNORMAL[dtype]
    bits = info.nmant
    # Each pattern with its value: both zeros, then the ends of the two ranges.
    top = ((1 << info.nexp) - 1) << bits
    patterns = {
        0: F(0),
        1: t,
        (1 << bits) - 1: ((1 << bits) - 1) * t,
        1 << bits: (1 << bits) * t,
        (1 << bits) + 1: ((1 << bits) + 1) * t,
        (top >> 1) & ~((1 << bits) - 1): F(1),
        top - 1: (2 - F(1, 1 << bits)) * 2 ** (info.maxexp - 1),
    }
    word = np.dtype(f"uint{info.bits}")
    sign = 1 << (info.bits - 1)
    for mask, factor in ((0, 1), (sign, -1)):
        words = np.array([p | mask for p in patterns], word)
        # A column of a matrix is not contiguous.
        column = np.stack([words, words[::-1]], axis=1).view(dtype)[:, 0]
        with flushing():
            finite, decoded = _bounds._finite(column), _bounds._fractions(column)
        assert finite and decoded == tuple(factor * v for v in patterns.values())
        for special in (top, top + 1):
            value = np.array([0, special | mask], word).view(dtype)
            assert not _bounds._finite(value)
            with pytest.raises(ValueError, match="no exact value"):
                _bounds._fractions(value)


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_ordinary_entries_keep_their_values(dtype):
    values = np.random.default_rng(0).normal(size=200).astype(dtype)
    values *= np.geomspace(1e-30, 1e30, 200).astype(dtype)
    assert _bounds._fractions(values) == tuple(F(float(x)) for x in values)
    with pytest.raises(TypeError, match="float32 or float64"):
        _bounds._fractions(values.astype(values.dtype.newbyteorder()))


# Evidence belongs to one call


@pytest.mark.parametrize("changed", ["d", "u", "b"])
def test_each_call_measures_its_own_inputs(changed, accepted):
    arrays = dict(zip("dub", _arrays(), strict=True))
    first = _query(**arrays)
    checked = _check(first)
    before = checked.run(first)
    other = {name: x.copy() for name, x in arrays.items()}
    other[changed] = other[changed] * 2
    query = _query(**other)
    after = checked.run(query)
    assert after.bounds != before.bounds
    for j, x in enumerate(_solutions(**other)):
        errors = after.bounds[0][j]
        square = _squared_error(after.results[0].value[:, j], x)
        assert errors.forward.lower**2 <= square <= errors.forward.upper**2
    # The earlier answer fails as an answer to the changed system.
    reused = _gram._certify_columns(*(other[n] for n in "dub"), before.results[0].value)
    assert reused == (None,) * 3


def test_tampered_budgets_and_enclosures_prove_nothing():
    d, u, b = _arrays()
    y = np.linalg.solve(np.diag(d) + u @ u.T, b)
    budget = Budget.diagonal(d).low_rank(Budget.dense(u))
    assert None not in budget.solve_errors((d, u), b, y)
    for wrong in ((2 * d, u), (d, -u)):
        with pytest.raises(ValueError, match="differs from the array"):
            budget.solve_errors(wrong, b, y)
    larger = Budget.diagonal(d + 1).low_rank(Budget.dense(u))
    object.__setattr__(budget, "stability", larger.stability)
    with pytest.raises(ValueError, match="does not follow from its parts"):
        budget.solve_errors((d, u), b, y)
    with pytest.raises(TypeError, match="must be a Fraction"):
        Enclosure(quantity="x", upper=1.0, tcb_tier=TcbTier.INDEPENDENTLY_CHECKED)


def test_changed_evidence_does_not_reach_the_next_call(accepted):
    query = _query(*_arrays())
    checked = _check(query)
    first, expected = checked.run(query), checked.run(query)
    for errors in first.bounds[0]:
        for side in fields(errors)[1:]:
            for number in (getattr(errors, side.name).lower, getattr(errors, side.name).upper):
                # Python lets a caller write into a Fraction.
                object.__setattr__(number, "_numerator", 7)
    assert checked.run(query).bounds == expected.bounds != first.bounds


def test_a_changed_program_is_refused(accepted):
    query = _query(*_arrays())
    checked = _check(query)
    program = checked._execution._program
    object.__setattr__(checked._execution, "_program", replace(program, results=()))
    with pytest.raises(ValueError, match="changed"):
        checked.run(query)


# Queries without the structure


def _general(d, u, b):
    return stx.solve(stx.diag(d) + stx.dense(u) @ stx.dense(u.T.copy()), b)


def test_an_update_of_two_inputs_stays_exact_only(unreachable, monkeypatch):
    # The values agree today. The second input can differ on a later call.
    query = _general(*_arrays())
    plan = stx.plan(query, limits=LIMIT)
    monkeypatch.setattr(_planning, "select_verified", lambda *a, **k: pytest.fail("searched"))
    with pytest.raises(Unsupported, match='no error bound.*require="exact"'):
        lean.check(plan, lean_root=LEAN)
    with pytest.raises(Unsupported, match='no error bound.*require="exact"'):
        lean.plan(query, lean_root=LEAN, limits=LIMIT)
    with pytest.raises(Unsupported, match="one input U"):
        _gram.CheckedGramSolve._admits(plan._layout, (0,))


def test_an_untransposed_product_is_no_gram():
    d, _, b = _arrays(2, 2, 1)
    u = stx.dense(np.array([[1.0, 2.0], [0.0, 1.0]]))
    plan = stx.plan(stx.solve(stx.diag(d) + u @ u, b))
    with pytest.raises(Unsupported, match="one input U"):
        _gram.CheckedGramSolve._admits(plan._layout, (0,))


def test_complex_systems_are_refused(unreachable):
    d, u, b = _arrays()
    query = _query(d.astype(complex), u + 1j * u[::-1], b.astype(complex))
    with pytest.raises(Unsupported, match="No checker covers"):
        _check(query)


# Lean


@pytest.mark.slow
@pytest.mark.parametrize("transposed", [False, True])
def test_lean_accepts_the_bound_of_the_selected_program(transposed, lean_library):
    d, u, b = _arrays()
    left = stx.dense(u.T.copy()).T if transposed else stx.dense(u)
    query = stx.solve(stx.diag(d) + left @ left.T, b)
    checked = lean.plan(query, lean_root=LEAN, limits=LIMIT)
    assert checked.guarantees == (Guarantee.BOUND,)
    assert checked.run(query).bound_established == ((True,) * 3,)


@pytest.mark.slow
@pytest.mark.parametrize("claim", ["agreement", "backward"])
def test_gram_requires_both_theorems(lean_library, monkeypatch, claim):
    plan = stx.plan(_query(*_arrays()), limits=LIMIT)
    if claim == "agreement":
        emit = _gram._source

        def conditional(*args, **kwargs):
            source = emit(*args, **kwargs)
            return source.replace("theorem checked ", "theorem checked (_extra : False) ")

        monkeypatch.setattr(_gram, "_source", conditional)
    else:
        bounded = _gram._bounded

        def forward_only(layout):
            theorem, required = bounded(layout)
            # Keep uniqueness and the forward enclosure. Drop just the backward claim.
            original = theorem.replace("theorem bounded ", "theorem fullBound ")
            forward, _ = required.split("    (0 <")
            weaker = forward.replace("example ", "theorem bounded ")
            weaker += """    True := by
  have h := fullBound ρ j y e
  exact ⟨h.1, h.2.1, trivial⟩
"""
            return original + weaker, required

        monkeypatch.setattr(_gram, "_bounded", forward_only)
    with pytest.raises(ProofRejected, match="False" if claim == "agreement" else "True"):
        lean.check(plan, lean_root=LEAN)


@pytest.mark.slow
def test_lean_rejects_a_bound_without_the_gram(lean_library, monkeypatch):
    """If Python admits a general update by mistake, the proof still fails."""
    plan = stx.plan(_general(*_arrays()), limits=LIMIT)

    def mistaken(layout):
        (update,) = (a for a in layout.tree.operator.operand.terms if hasattr(a, "factors"))
        return update.factors[0]

    monkeypatch.setattr(_gram, "_factor", mistaken)
    with pytest.raises(ProofRejected):
        lean.check(plan, lean_root=LEAN)


@pytest.mark.slow
def test_the_documented_example_has_a_bound(lean_library, monkeypatch):
    monkeypatch.chdir(LEAN.parent)
    page = LEAN.parent / "docs/concepts/lean-proofs.md"
    section = page.read_text(encoding="utf-8").split("### Bounding the errors of a Woodbury", 1)[1]
    scope = {}
    exec(compile(section.split("```py\n", 1)[1].split("```", 1)[0], str(page), "exec"), scope)
    assert scope["run"].bound_established == ((True, True),)
