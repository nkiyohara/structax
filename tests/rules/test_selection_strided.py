"""Evenly spaced principal submatrices keep Toeplitz and banded storage."""

from dataclasses import replace

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from support.arrays import to_host_array
from support.cases import representative_cases

import structax as stx
from structax.serialization import load_operator, load_plan, save_operator, save_plan
from structax.serialization.summary import _PLAN_VERSION

N = 13
SLICES = (slice(None, None, 2), slice(1, None, 3), slice(2, 12, 4), range(0, N, 5))
NO_DENSE = stx.Limits(max_dense_entries=0)


def problem(kind, dtype, *, n=N):
    rng = np.random.default_rng(7)

    def draw(size):
        value = rng.normal(size=size)
        return value + 1j * rng.normal(size=size) if dtype is complex else value

    if kind == "hermitian":
        column = draw(6)
        column[0] = 12.0
        entries = (column,)
        reference = sum(np.diag(np.full(n - k, c), -k) for k, c in enumerate(column))
        reference = reference + np.tril(reference, -1).conj().T
        return entries, reference
    if kind == "general":
        column, row = draw(5), draw(3)
        column[0] = row[0] = 12.0
        reference = sum(np.diag(np.full(n - k, c), -k) for k, c in enumerate(column))
        reference = reference + sum(np.diag(np.full(n - k, c), k) for k, c in enumerate(row) if k)
        return (column, row), reference
    bands = tuple(
        draw(n - abs(offset)) + (12.0 if offset == 0 else 0.0) for offset in (-4, -3, 0, 2)
    )
    reference = sum(np.diag(b, offset) for b, offset in zip(bands, (-4, -3, 0, 2), strict=True))
    return bands, reference


def build(kind, entries, *, n=N):
    if kind == "hermitian":
        return stx.toeplitz(entries[0], stx.positive_definite, n=n)
    if kind == "general":
        return stx.toeplitz(entries[0], row=entries[1], n=n)
    return stx.banded(entries, (-4, -3, 0, 2))


def check_strided(backend, kind, dtype, index):
    convert = backend.array
    arrays, reference = problem(kind, dtype)
    picks = np.arange(N)[index] if isinstance(index, slice) else np.asarray(index)
    selected = reference[np.ix_(picks, picks)]
    operator = build(kind, tuple(map(convert, arrays)))
    r = stx.selection(index, N, like=convert(arrays[0]))
    assert r.progression == range(picks[0], picks[-1] + 1, picks[1] - picks[0])
    assert r.contiguous is None
    sub = r @ operator @ r.H
    m = len(picks)
    rhs = np.linspace(-1.0, 1.0, m)
    shifted = selected + 0.5 * np.eye(m)
    cases = (
        (stx.solve(sub, convert(rhs)), np.linalg.solve(selected, rhs)),
        (stx.solve(sub + 0.5 * stx.identity(m), convert(rhs)), np.linalg.solve(shifted, rhs)),
        (stx.norm(sub), np.linalg.norm(selected)),
        (stx.diagonal(stx.inv(sub)), np.diag(np.linalg.inv(selected))),
    )
    if kind == "hermitian":
        cases += ((stx.logdet(sub), np.linalg.slogdet(selected)[1]),)
    for query, expected in cases:
        plan = stx.plan(query, limits=NO_DENSE)
        result = plan.results(query)
        assert np.all(to_host_array(result.ok)), (query, result)
        np.testing.assert_allclose(to_host_array(result.value), expected, rtol=1e-11, atol=1e-11)
        assert "select_strided" in plan.explain()


@pytest.mark.slow
@pytest.mark.parametrize("index", SLICES)
@pytest.mark.parametrize("dtype", (float, complex))
@pytest.mark.parametrize("kind", ("hermitian", "general", "banded"))
def test_strided_principal_submatrix(float64_backend, kind, dtype, index):
    check_strided(float64_backend, kind, dtype, index)


@pytest.mark.parametrize(
    *representative_cases(
        ("kind", ("hermitian", "general", "banded")), ("dtype", (float, complex)), ("index", SLICES)
    )
)
def test_strided_principal_submatrix_smoke(float64_backend, kind, dtype, index):
    check_strided(float64_backend, kind, dtype, index)


def test_contiguous_submatrix_solves(float64_backend):
    """The combined leaf also serves consecutive indices."""
    convert = float64_backend.array
    (column,), reference = problem("hermitian", float)
    operator = build("hermitian", (convert(column),))
    r = stx.selection(slice(2, 9), N, like=convert(column))
    query = stx.solve(r @ operator @ r.H + stx.identity(7), convert(np.ones(7)))
    plan = stx.plan(query, limits=NO_DENSE)
    expected = np.linalg.solve(reference[2:9, 2:9] + np.eye(7), np.ones(7))
    np.testing.assert_allclose(to_host_array(plan(query)), expected, rtol=1e-12)
    assert "select_contiguous" in plan.explain()


def test_indices_must_match_the_promised_step(float64_backend):
    convert = float64_backend.array
    (column,), _ = problem("hermitian", float)
    operator = build("hermitian", (convert(column),))
    r = stx.selection(slice(None, None, 3), N, like=convert(column))
    wrong = replace(r, indices=convert(np.array([0, 3, 6, 10, 12])))
    for query in (
        stx.solve(wrong @ operator @ wrong.H, convert(np.ones(5))),
        stx.logdet(wrong @ operator @ wrong.H),
    ):
        result = stx.results(query, limits=NO_DENSE)
        assert np.all(to_host_array(result.status) == int(stx.Status.VIOLATED))
        assert np.isnan(to_host_array(result.value)).all()


def test_equal_index_sets_have_one_interval():
    with stx.use_backend("numpy"):
        assert stx.selection(slice(0, 10, 3), 12).interval == (0, 10, 3)
        assert stx.selection(slice(0, 12, 3), 12).interval == (0, 10, 3)
        assert stx.selection(slice(4, 5, 3), 12).interval == (4, 5)
        assert stx.selection(slice(5, 5, 3), 12).interval == (5, 5)
        assert stx.selection(slice(1, 6), 12).interval == (1, 6)
        for index in (slice(0, 5, 0), slice(5, 0, -1), range(4, -1, -2)):
            with pytest.raises(ValueError):
                stx.selection(index, 12)
        good = stx.selection(slice(0, 10, 3), 12)
        for interval in ((0, 10, 1), (0, 9, 4), (0, 13, 3), (-1, 10, 3)):
            with pytest.raises(ValueError):
                replace(good, interval=interval)


def test_kronecker_of_strided_selections():
    rng = np.random.default_rng(11)
    with stx.use_backend("numpy"):
        columns = [np.r_[6.0, rng.normal(size=3)] for _ in range(2)]
        left, right = (stx.toeplitz(c, stx.positive_definite, n=8) for c in columns)
        r, s = stx.selection(slice(None, None, 2), 8), stx.selection(slice(1, None, 3), 8)
        selected = stx.kron(r, s)
        sub = selected @ stx.kron(left, right) @ selected.H
        value = stx.compute(stx.solve(sub, np.arange(12.0)), limits=NO_DENSE)
        dense = [np.asarray(stx.compute(stx.linalg.dense_entries(a))) for a in (left, right)]
    expected = np.kron(dense[0][::2, ::2], dense[1][1::3, 1::3])
    np.testing.assert_allclose(value, np.linalg.solve(expected, np.arange(12.0)), rtol=1e-11)


def test_saved_plan_rebinds_strided_selections(float64_backend, tmp_path):
    assert _PLAN_VERSION == 3
    convert = float64_backend.array

    def query(scale):
        (column,), reference = problem("hermitian", float)
        column = column * np.r_[1.0, np.full(5, scale)]
        operator = build("hermitian", (convert(column),))
        r = stx.selection(slice(1, None, 2), N, like=convert(column))
        rhs = np.arange(6.0) * scale
        reference = np.diag(np.diag(reference)) + scale * (reference - np.diag(np.diag(reference)))
        sub = r @ operator @ r.H + 0.5 * stx.identity(6)
        expected = np.linalg.solve(reference[1::2, 1::2] + 0.5 * np.eye(6), rhs)
        return stx.solve(sub, convert(rhs)), expected

    first, _ = query(1.0)
    plan = stx.plan(first, limits=NO_DENSE)
    path = tmp_path / "strided.plan"
    save_plan(plan, path)
    loaded = load_plan(path)
    assert loaded.explain() == plan.explain()
    second, expected = query(0.5)
    np.testing.assert_allclose(to_host_array(loaded(second)), expected, rtol=1e-12)
    # A contiguous selection of the same size is a different structure.
    (column,), _ = problem("hermitian", float)
    other = stx.selection(slice(0, 6), N, like=convert(column))
    operator = build("hermitian", (convert(column),))
    with pytest.raises((ValueError, TypeError)):
        loaded(stx.solve(other @ operator @ other.H + 0.5 * stx.identity(6), convert(np.ones(6))))


def test_saved_operator_keeps_the_step(tmp_path):
    with stx.use_backend("numpy"):
        for index in (slice(1, None, 2), slice(1, 5)):
            r = stx.selection(index, N)
            path = tmp_path / "selection"
            save_operator(r, path)
            loaded = load_operator(path)
            assert loaded.interval == r.interval
            assert loaded.progression == r.progression
            np.testing.assert_array_equal(loaded.indices, r.indices)


def test_gradient_through_a_strided_submatrix():
    (column,), _ = problem("hermitian", float)

    def structured(c):
        r = stx.selection(slice(None, None, 2), N)
        return stx.compute(
            stx.logdet(r @ build("hermitian", (c,)) @ r.H + 0.5 * stx.identity(7)),
            limits=NO_DENSE,
        )

    def reference(c):
        full = jnp.concatenate((c, jnp.zeros(N - 6)))
        lag = abs(np.arange(N)[:, None] - np.arange(N))[::2, ::2]
        return jnp.linalg.slogdet(full[lag] + 0.5 * jnp.eye(7))[1]

    column = jnp.asarray(column)
    np.testing.assert_allclose(
        jax.jit(jax.grad(structured))(column), jax.grad(reference)(column), rtol=1e-11, atol=1e-11
    )
