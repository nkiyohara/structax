"""Shared-pattern sparse factor closures: symbolic reuse, validation and failure isolation."""

from dataclasses import FrozenInstanceError

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from support.arrays import to_host_array

import structax as stx
from structax.families.sparse.direct import analysis as sparse_analysis
from structax.families.sparse.direct import closure as sparse_closure
from structax.families.sparse.direct import factor as sparse_factor
from structax.sparsity import (
    SparseFactorClosure,
    SparseOrdering,
    SparsePatternAssumptions,
    selected_inverse_entries,
    sparse_factor_closure,
    static_sparse,
    update_sparse_cholesky,
)

LIMITS = stx.Limits(max_dense_entries=0)


def _grid_matrix(width: int, *, diag_shift: float = 5.0, off: float = -1.0, dtype=np.float64):
    n = width**2
    matrix = diag_shift * np.eye(n, dtype=dtype)
    is_complex = np.issubdtype(dtype, np.complexfloating)
    for i in range(n):
        if i % width:
            val = off + (0.2j if is_complex else 0.0)
            matrix[i, i - 1] = val
            matrix[i - 1, i] = np.conj(val)
        if i >= width:
            val = off - (0.15j if is_complex else 0.0)
            matrix[i, i - width] = val
            matrix[i - width, i] = np.conj(val)
    return matrix


def _as_static(matrix, *properties, convert=np.asarray, ordering=SparseOrdering.AMD, max_nnz=None):
    rows, cols = np.nonzero(matrix)
    return static_sparse(
        convert(matrix[rows, cols]),
        rows,
        cols,
        matrix.shape,
        *properties,
        ordering=ordering,
        max_nnz=max_nnz,
    )


def test_symbolic_analysis_runs_once_and_never_reuses_numeric_values(monkeypatch):
    sparse_analysis._analyze.cache_clear()
    sparse_factor._lu_pattern.cache_clear()

    calls = {"analyze": 0, "ldlt": 0, "lu": 0}
    orig_analyze = sparse_closure._analyze
    orig_ldlt = sparse_closure._ldlt_analysis
    orig_lu = sparse_closure._lu_pattern

    def count_analyze(*args, **kwargs):
        calls["analyze"] += 1
        return orig_analyze(*args, **kwargs)

    def count_ldlt(*args, **kwargs):
        calls["ldlt"] += 1
        return orig_ldlt(*args, **kwargs)

    def count_lu(*args, **kwargs):
        calls["lu"] += 1
        return orig_lu(*args, **kwargs)

    monkeypatch.setattr(sparse_closure, "_analyze", count_analyze)
    monkeypatch.setattr(sparse_closure, "_ldlt_analysis", count_ldlt)
    monkeypatch.setattr(sparse_closure, "_lu_pattern", count_lu)

    base = _grid_matrix(3, diag_shift=5.0)
    template = _as_static(base, stx.positive_definite, ordering="amd")
    closure = sparse_factor_closure(template)

    assert isinstance(closure, SparseFactorClosure)
    assert isinstance(closure.assumptions, SparsePatternAssumptions)
    assert calls["analyze"] == 1
    assert closure.assumptions.requires_fixed_pattern is True
    assert closure.assumptions.reuses_numeric_values is False
    assert closure.kind == "cholesky"
    assert closure.ordering is SparseOrdering.AMD
    assert closure.shape == (9, 9)
    assert closure.factor_nnz == closure.analysis.nnz
    assert closure.properties == frozenset({stx.hermitian, stx.positive_definite})

    # Closure and assumptions are immutable.
    with pytest.raises(FrozenInstanceError):
        closure.analysis = closure.analysis  # type: ignore[misc]
    with pytest.raises(FrozenInstanceError):
        closure.assumptions.ordering = SparseOrdering.NATURAL  # type: ignore[misc]

    # Repeated numeric factorizations skip symbolic analysis completely.
    rhs = np.arange(1.0, 10.0)
    for shift in (4.5, 6.0, 8.25, 12.0, 20.0):
        mat = _grid_matrix(3, diag_shift=shift, off=-0.8)
        op = _as_static(mat, stx.positive_definite, ordering="amd")
        factored = closure.factor(op, limits=LIMITS)
        assert int(factored.status) == stx.Status.OK
        solved = stx.results(stx.solve(factored, rhs), limits=LIMITS)
        assert solved.ok
        np.testing.assert_allclose(solved.value, np.linalg.solve(mat, rhs), rtol=1e-12, atol=1e-12)
        det = stx.results(stx.logdet(factored), limits=LIMITS)
        assert det.ok
        np.testing.assert_allclose(det.value, np.linalg.slogdet(mat)[1], rtol=1e-12)
    assert calls["analyze"] == 1

    # Also verify raw 1-D values array and callable interface skip symbolic analysis.
    mat2 = _grid_matrix(3, diag_shift=7.5, off=-0.6)
    rows, cols = np.nonzero(mat2)
    factored_raw = closure(mat2[rows, cols], limits=LIMITS)
    assert int(factored_raw.status) == stx.Status.OK
    np.testing.assert_allclose(
        stx.compute(stx.solve(factored_raw, rhs), limits=LIMITS),
        np.linalg.solve(mat2, rhs),
        rtol=1e-12,
        atol=1e-12,
    )
    assert calls["analyze"] == 1

    # LDLT and LU closures also run symbolic analysis once.
    ldlt_closure = sparse_factor_closure(_as_static(base, stx.hermitian))
    assert calls["ldlt"] == 1
    for shift in (4.5, -6.0):
        mat = _grid_matrix(3, diag_shift=shift)
        f = ldlt_closure.factor(_as_static(mat, stx.hermitian), limits=LIMITS)
        assert int(f.status) == stx.Status.OK
        np.testing.assert_allclose(
            stx.compute(stx.solve(f, rhs), limits=LIMITS), np.linalg.solve(mat, rhs), rtol=1e-11
        )
    assert calls["ldlt"] == 1

    general = base.copy()
    general[0, 1] = -2.5
    lu_closure = sparse_factor_closure(_as_static(general))
    assert calls["lu"] == 1
    for scale in (1.0, 2.5):
        mat = general * scale
        mat[0, 0] += 1.5
        f = lu_closure.factor(_as_static(mat), limits=LIMITS)
        assert int(f.status) == stx.Status.OK
        np.testing.assert_allclose(
            stx.compute(stx.solve(f, rhs), limits=LIMITS), np.linalg.solve(mat, rhs), rtol=1e-11
        )
    assert calls["lu"] == 1


@pytest.mark.parametrize("dtype", [np.float32, np.float64, np.complex64, np.complex128])
@pytest.mark.parametrize("ordering", list(SparseOrdering))
def test_closure_parity_across_backends_dtypes_and_orderings(backend, dtype, ordering):
    convert = backend.array
    atol = 3e-5 if dtype in (np.float32, np.complex64) else 1e-12
    rtol = 3e-5 if dtype in (np.float32, np.complex64) else 1e-12

    m1 = _grid_matrix(3, diag_shift=6.0, off=-0.9, dtype=dtype)
    m2 = _grid_matrix(3, diag_shift=9.0, off=-0.4, dtype=dtype)
    op1 = _as_static(m1, stx.positive_definite, convert=convert, ordering=ordering)
    op2 = _as_static(m2, stx.positive_definite, convert=convert, ordering=ordering)

    closure = sparse_factor_closure(op1)
    assert closure.ordering is ordering
    f2 = closure.factor(op2, limits=LIMITS)
    ref_f2 = stx.factor(op2, limits=LIMITS)
    assert int(f2.status) == int(ref_f2.status) == stx.Status.OK

    rhs_np = (np.arange(9) + 1).astype(dtype)
    rhs = convert(rhs_np)
    x_cl = stx.results(stx.solve(f2, rhs), limits=LIMITS)
    x_ref = stx.results(stx.solve(ref_f2, rhs), limits=LIMITS)
    assert x_cl.ok and x_ref.ok
    np.testing.assert_allclose(
        to_host_array(x_cl.value), to_host_array(x_ref.value), rtol=rtol, atol=atol
    )
    np.testing.assert_allclose(
        to_host_array(x_cl.value), np.linalg.solve(m2, rhs_np), rtol=rtol, atol=atol
    )

    ld_cl = stx.results(stx.logdet(f2), limits=LIMITS)
    ld_ref = stx.results(stx.logdet(ref_f2), limits=LIMITS)
    assert ld_cl.ok and ld_ref.ok
    np.testing.assert_allclose(
        to_host_array(ld_cl.value), to_host_array(ld_ref.value), rtol=rtol, atol=atol
    )

    # Selected inverse diagonal and entries work directly on the returned Factored.
    diag_inv = stx.results(stx.diagonal(stx.inv(f2)), limits=LIMITS)
    assert diag_inv.ok
    np.testing.assert_allclose(
        to_host_array(diag_inv.value), np.diag(np.linalg.inv(m2)), rtol=rtol, atol=atol
    )
    sel = stx.results(selected_inverse_entries(f2, (0, 1), (0, 0)), limits=LIMITS)
    assert sel.ok
    np.testing.assert_allclose(
        to_host_array(sel.value), np.linalg.inv(m2)[(0, 1), (0, 0)], rtol=rtol, atol=atol
    )


def test_closure_supports_ldlt_inertia_and_sparse_cholesky_updates():
    # SQD matrix (indefinite Hermitian) with LDLT closure.
    sqd = np.array(
        [
            [4.0, 1.0, 0.0, 0.5],
            [1.0, 3.0, 1.0, 0.0],
            [0.0, 1.0, -5.0, 0.5],
            [0.5, 0.0, 0.5, -4.0],
        ],
        dtype=np.float64,
    )
    template = _as_static(sqd, stx.hermitian, ordering="amd")
    closure = sparse_factor_closure(template)
    assert closure.kind == "ldlt"

    f = closure.factor(template, limits=LIMITS)
    assert int(f.status) == stx.Status.OK
    counts = stx.results(stx.linalg.inertia(f), limits=LIMITS)
    assert counts.ok
    np.testing.assert_array_equal(counts.value, [2, 2, 0])

    # Cholesky closure output feeds directly into update_sparse_cholesky.
    spd = _grid_matrix(3, diag_shift=6.0)
    spd_op = _as_static(spd, stx.positive_definite, ordering="natural")
    chol_closure = sparse_factor_closure(spd_op)
    f_spd = chol_closure.factor(spd_op, limits=LIMITS)
    u = np.zeros((9, 1))
    u[[0, 4], 0] = [0.4, -0.3]
    upd_q = update_sparse_cholesky(f_spd, u, sign=1.0)
    upd_res = stx.results(upd_q, limits=LIMITS)
    assert upd_res.ok
    updated = upd_q.factored(upd_res)
    rhs = np.ones(9)
    np.testing.assert_allclose(
        stx.compute(stx.solve(updated, rhs), limits=LIMITS),
        np.linalg.solve(spd + u @ u.T, rhs),
        rtol=1e-12,
    )


def test_closure_changed_ordering_validation_and_with_ordering():
    m = _grid_matrix(3, diag_shift=5.0)
    amd_op = _as_static(m, stx.positive_definite, ordering="amd")
    nat_op = _as_static(m, stx.positive_definite, ordering="natural")
    nd_op = _as_static(m, stx.positive_definite, ordering="nested_dissection")

    amd_closure = sparse_factor_closure(amd_op)
    # Passing a different ordering is rejected loudly.
    with pytest.raises(ValueError, match="ordering mismatch"):
        amd_closure.factor(nat_op)
    with pytest.raises(ValueError, match="ordering mismatch"):
        amd_closure.validate(nd_op)

    # Explicit with_ordering builds a new closure without mutating the original.
    nat_closure = amd_closure.with_ordering("natural")
    assert amd_closure.ordering is SparseOrdering.AMD
    assert nat_closure.ordering is SparseOrdering.NATURAL
    assert nat_closure.permutation == tuple(range(9))

    rhs = np.arange(1.0, 10.0)
    f_amd = amd_closure.factor(amd_op, limits=LIMITS)
    f_nat = nat_closure.factor(nat_op, limits=LIMITS)
    assert int(f_amd.status) == int(f_nat.status) == stx.Status.OK
    np.testing.assert_allclose(
        stx.compute(stx.solve(f_amd, rhs), limits=LIMITS),
        stx.compute(stx.solve(f_nat, rhs), limits=LIMITS),
        rtol=1e-12,
    )


def test_closure_rejects_changed_sparsity_pattern_and_invalid_inputs():
    m = _grid_matrix(3, diag_shift=5.0)
    base = _as_static(m, stx.positive_definite, ordering="natural")
    closure = sparse_factor_closure(base)

    # 1. Added nonzero entry.
    m_added = m.copy()
    m_added[0, 8] = m_added[8, 0] = 0.25
    with pytest.raises(ValueError, match="pattern mismatch.*added"):
        closure.factor(_as_static(m_added, stx.positive_definite, ordering="natural"))

    # 2. Removed nonzero entry.
    m_removed = m.copy()
    m_removed[0, 1] = m_removed[1, 0] = 0.0
    with pytest.raises(ValueError, match="pattern mismatch.*removed"):
        closure.factor(_as_static(m_removed, stx.positive_definite, ordering="natural"))

    # 3. Moved nonzero entry (same nnz, different coordinates!).
    m_moved = m.copy()
    m_moved[0, 1] = m_moved[1, 0] = 0.0
    m_moved[0, 8] = m_moved[8, 0] = -1.0
    assert np.count_nonzero(m_moved) == np.count_nonzero(m)
    with pytest.raises(ValueError, match="pattern mismatch.*added.*removed"):
        closure.factor(_as_static(m_moved, stx.positive_definite, ordering="natural"))

    # 4. Shape mismatch.
    m_small = _grid_matrix(2, diag_shift=5.0)
    with pytest.raises(ValueError, match="shape mismatch"):
        closure.factor(_as_static(m_small, stx.positive_definite, ordering="natural"))

    # 5. Non-symmetric pattern transposed (.T / .H) has different pattern -> rejected.
    asym = np.array([[4.0, 1.0, 0.0], [0.0, 4.0, 1.0], [0.0, 0.0, 4.0]])
    asym_op = _as_static(asym, ordering="natural")
    asym_closure = sparse_factor_closure(asym_op)
    with pytest.raises(ValueError, match="pattern mismatch"):
        asym_closure.factor(asym_op.T)

    # 6. Raw array wrong length / wrong ndim.
    with pytest.raises(ValueError, match="values length mismatch"):
        closure.factor(np.ones(closure.nnz - 1))
    with pytest.raises(ValueError):
        closure.factor(np.ones((closure.nnz, 1)))

    # 7. Non-StaticSparse operators rejected with TypeError.
    with pytest.raises(TypeError, match="StaticSparse"):
        closure.factor(stx.dense(m))
    with pytest.raises(TypeError, match="StaticSparse"):
        sparse_factor_closure(stx.dense(m))  # type: ignore[arg-type]

    # 8. Non-square StaticSparse rejected with Unsupported.
    rect = static_sparse(np.ones(2), (0, 1), (0, 1), (2, 3))
    with pytest.raises(stx.Unsupported, match="square"):
        sparse_factor_closure(rect)

    # 9. Invalid kind rejected with ValueError.
    with pytest.raises(ValueError, match="kind"):
        sparse_factor_closure(base, kind="qr")  # type: ignore[arg-type]

    # 10. Stricter max_nnz on source rejected with Unsupported.
    tight = _as_static(m, stx.positive_definite, ordering="natural", max_nnz=closure.factor_nnz - 1)
    with pytest.raises(stx.Unsupported, match="max_nnz"):
        closure.factor(tight)


@pytest.mark.parametrize("kind", ["cholesky", "ldlt", "lu"])
def test_closure_failed_numeric_updates_match_rebuild_and_do_not_corrupt_closure(kind):
    props = {
        "cholesky": (stx.positive_definite,),
        "ldlt": (stx.hermitian,),
        "lu": (),
    }[kind]
    good = np.array([[4.0, 1.0, 0.0], [1.0, 4.0, 1.0], [0.0, 1.0, 4.0]], dtype=np.float64)
    template = _as_static(good, *props, ordering="natural")
    closure = sparse_factor_closure(template, kind=kind)

    # All test matrices share the exact same sparsity pattern as `good`.
    singular = np.array([[1.0, 1.0, 0.0], [1.0, 1.0, 1.0], [0.0, 1.0, 4.0]], dtype=np.float64)
    indefinite = np.array([[2.0, 1.0, 0.0], [1.0, -3.0, 1.0], [0.0, 1.0, 4.0]], dtype=np.float64)
    non_herm = np.array([[4.0, 2.0, 0.0], [0.5, 4.0, 1.0], [0.0, 1.0, 4.0]], dtype=np.float64)
    has_nan = np.array([[np.nan, 1.0, 0.0], [1.0, 4.0, 1.0], [0.0, 1.0, 4.0]], dtype=np.float64)
    has_inf = np.array([[np.inf, 1.0, 0.0], [1.0, 4.0, 1.0], [0.0, 1.0, 4.0]], dtype=np.float64)
    extreme = np.array(
        [[1e308, 1e308, 0.0], [1e308, 1e308, 1.0], [0.0, 1.0, 4.0]], dtype=np.float64
    )

    rhs = np.array([1.0, 2.0, 3.0])
    for case in (singular, indefinite, non_herm, has_nan, has_inf, extreme):
        op = _as_static(case, *props, ordering="natural")
        with np.errstate(all="ignore"):
            f_cl = closure.factor(op, limits=LIMITS)
            f_ref = stx.factor(op, limits=LIMITS)
        # Nonfinite input cannot refute a promise, even if a rebuild reports VIOLATED.
        expected = int(f_ref.status) if np.isfinite(case).all() else stx.Status.UNRESOLVED
        assert int(f_cl.status) == expected
        if int(f_cl.status) != stx.Status.OK:
            sol = stx.results(stx.solve(f_cl, rhs), limits=LIMITS, verify_residuals=False)
            assert int(sol.status) == int(f_cl.status)
            assert np.isnan(sol.value).all()

    # Subsequent valid factorizations on the exact same closure still succeed cleanly!
    good2 = np.array([[6.0, 0.5, 0.0], [0.5, 5.0, -0.5], [0.0, -0.5, 7.0]], dtype=np.float64)
    f_ok = closure.factor(_as_static(good2, *props, ordering="natural"), limits=LIMITS)
    assert int(f_ok.status) == stx.Status.OK
    sol_ok = stx.results(stx.solve(f_ok, rhs), limits=LIMITS)
    assert sol_ok.ok
    np.testing.assert_allclose(sol_ok.value, np.linalg.solve(good2, rhs), rtol=1e-12)


def test_closure_coalesced_duplicates_oriented_symmetric_and_snapshot():
    # Symmetric pattern with unsorted / duplicate COO entries and oriented adjoint.
    rows = (1, 0, 0, 1, 0)
    cols = (1, 0, 1, 0, 0)
    vals = np.array([5.0, 2.0, 1.0 + 0.5j, 1.0 - 0.5j, 2.0], dtype=np.complex128)
    expected = np.array([[4.0, 1.0 + 0.5j], [1.0 - 0.5j, 5.0]], dtype=np.complex128)

    op = static_sparse(vals, rows, cols, (2, 2), stx.positive_definite, ordering="natural")
    closure = sparse_factor_closure(op)
    f = closure.factor(op, limits=LIMITS)
    assert int(f.status) == stx.Status.OK
    # Mutating caller array after factor() must not corrupt the Factored operator.
    vals[:] = -999.0
    rhs = np.array([1.0, 2.0], dtype=np.complex128)
    sol = stx.results(stx.solve(f, rhs), limits=LIMITS)
    assert sol.ok
    np.testing.assert_allclose(sol.value, np.linalg.solve(expected, rhs), rtol=1e-12)

    # Symmetric pattern under .H reorders values into canonical coordinates accurately.
    f_adj = closure.factor(
        static_sparse(
            np.array([4.0, 1.0 + 0.5j, 1.0 - 0.5j, 5.0]),
            (0, 0, 1, 1),
            (0, 1, 0, 1),
            (2, 2),
            stx.positive_definite,
            ordering="natural",
        ).H,
        limits=LIMITS,
    )
    assert int(f_adj.status) == stx.Status.OK
    sol_adj = stx.results(stx.solve(f_adj, rhs), limits=LIMITS)
    assert sol_adj.ok
    np.testing.assert_allclose(sol_adj.value, np.linalg.solve(expected.conj().T, rhs), rtol=1e-12)


def test_closure_limits_jax_jit_and_recover():
    m = _grid_matrix(3, diag_shift=6.0, dtype=np.float32)
    op = _as_static(m, stx.positive_definite, ordering="amd")
    closure = sparse_factor_closure(op)

    # Limits: max_dense_entries=0 passes, tiny flops/memory fail, working_dtype promotes.
    f_promoted = closure.factor(op, limits=stx.Limits(max_dense_entries=0, working_dtype="float64"))
    assert int(f_promoted.status) == stx.Status.OK
    assert f_promoted.factorization.factors[1].dtype == np.float64
    with pytest.raises(stx.Unsupported, match="Limits.max_flops"):
        closure.factor(op, limits=stx.Limits(max_flops=1))
    with pytest.raises(stx.Unsupported, match="Limits.max_stored_entries"):
        closure.factor(op, limits=stx.Limits(max_stored_entries=1))

    # JAX jit + stx.recover on a failed numeric factorization.
    rows, cols = np.nonzero(m)
    good_vals = jnp.asarray(m[rows, cols])
    bad_vals = jnp.asarray((-m)[rows, cols])

    jitted = jax.jit(lambda v: closure.factor(v, limits=LIMITS))
    f_good = jitted(good_vals)
    f_bad = jitted(bad_vals)
    assert int(f_good.status) == stx.Status.OK
    assert int(f_bad.status) == stx.Status.VIOLATED

    recovered = stx.recover(f_bad, f_good)
    assert int(recovered.status) == stx.Status.OK
    rhs = jnp.ones(9, dtype=jnp.float32)
    np.testing.assert_allclose(
        stx.compute(stx.solve(recovered, rhs), limits=LIMITS),
        np.linalg.solve(m, np.ones(9, dtype=np.float32)),
        rtol=2e-5,
    )


def test_closure_unsorted_template_coordinates_match_raw_values():
    """Raw 1-D values passed to a closure built from unsorted COO follow template order."""
    vals = np.array([5.0, 2.0, 3.0], dtype=np.float64)
    template = static_sparse(vals, [0, 0, 1], [1, 0, 1], (2, 2), ordering="natural")
    expected = np.array([[2.0, 5.0], [0.0, 3.0]], dtype=np.float64)
    rhs = np.array([1.0, 2.0], dtype=np.float64)

    closure = sparse_factor_closure(template)
    for f in (
        closure.factor(template, limits=LIMITS),
        closure.factor(template.values, limits=LIMITS),
        closure.with_ordering("amd").factor(template.values, limits=LIMITS),
    ):
        assert int(f.status) == stx.Status.OK
        sol = stx.results(stx.solve(f, rhs), limits=LIMITS)
        assert sol.ok
        np.testing.assert_allclose(sol.value, np.linalg.solve(expected, rhs), rtol=1e-12)

    # Also verify unsorted + duplicate SPD coordinates with raw value vector.
    spd_vals = np.array([1.0, 2.0, 1.0, 5.0, 2.0], dtype=np.float64)
    spd_tpl = static_sparse(
        spd_vals,
        [0, 0, 1, 1, 0],
        [1, 0, 0, 1, 0],
        (2, 2),
        stx.positive_definite,
        ordering="natural",
    )
    spd_expected = np.array([[4.0, 1.0], [1.0, 5.0]], dtype=np.float64)
    spd_closure = sparse_factor_closure(spd_tpl)
    f_raw = spd_closure.factor(spd_tpl.values, limits=LIMITS)
    assert int(f_raw.status) == stx.Status.OK
    sol_raw = stx.results(stx.solve(f_raw, rhs), limits=LIMITS)
    assert sol_raw.ok
    np.testing.assert_allclose(sol_raw.value, np.linalg.solve(spd_expected, rhs), rtol=1e-12)


@pytest.mark.parametrize("dtype", [np.float32, np.float64, np.complex64, np.complex128])
@pytest.mark.parametrize("kind", ["cholesky", "ldlt"])
def test_closure_pair_local_hermitian_check_rejects_large_block_masking(backend, dtype, kind):
    """A large unrelated diagonal entry (1e30) must not mask an asymmetric singular block."""
    convert = backend.array
    big = 1e15 if dtype in (np.float32, np.complex64) else 1e30
    mat = np.array(
        [
            [big, 0.0, 0.0],
            [0.0, 2.0, 8.0],
            [0.0, 0.5, 2.0],
        ],
        dtype=dtype,
    )
    props = (stx.positive_definite,) if kind == "cholesky" else (stx.hermitian,)
    op = _as_static(mat, *props, convert=convert, ordering="natural")
    closure = sparse_factor_closure(op, kind=kind)
    factored = closure.factor(op, limits=LIMITS)
    assert int(factored.status) == stx.Status.VIOLATED
    rhs = convert(np.ones(3, dtype=dtype))
    sol = stx.results(stx.solve(factored, rhs), limits=LIMITS, verify_residuals=False)
    assert int(sol.status) == stx.Status.VIOLATED
    assert np.isnan(to_host_array(sol.value)).all()


@pytest.mark.parametrize("kind", ["cholesky", "ldlt", "lu"])
def test_nonfinite_closure_status(backend, kind):
    matrix = np.array([[4.0, 1.0], [1.0, 3.0]])

    def operator(data):
        return _as_static(data, convert=backend.array)

    closure = sparse_factor_closure(operator(matrix), kind=kind)
    for entry in (np.nan, np.inf):
        for column in (0, 1):
            bad = matrix.copy()
            bad[0, column] = entry
            assert int(closure.factor(operator(bad)).status) == stx.Status.UNRESOLVED

    asymmetric = np.array([[4.0, 2.0], [1.0, 3.0]])
    indefinite = np.array([[-4.0, 1.0], [1.0, 3.0]])
    assert int(closure.factor(operator(asymmetric)).status) == (
        stx.Status.OK if kind == "lu" else stx.Status.VIOLATED
    )
    assert int(closure.factor(operator(indefinite)).status) == (
        stx.Status.VIOLATED if kind == "cholesky" else stx.Status.OK
    )
    assert int(closure.factor(operator(matrix)).status) == stx.Status.OK


@pytest.mark.parametrize("kind", ["cholesky", "ldlt"])
def test_nonfinite_closure_scale(backend, kind):
    largest = np.finfo(float).max
    matrix = np.array([[complex(largest, largest)]])
    closure = sparse_factor_closure(_as_static(matrix, convert=backend.array), kind=kind)
    with np.errstate(over="ignore"):
        assert int(closure.factor(backend.array(matrix.ravel())).status) == stx.Status.UNRESOLVED


@pytest.mark.parametrize("kind", ["cholesky", "ldlt", "lu"])
def test_nonfinite_closure_jit_gradient(kind):
    matrix = np.array([[4.0, 1.0], [1.0, 3.0]])
    closure = sparse_factor_closure(_as_static(matrix, convert=jnp.asarray), kind=kind)

    healthy = jnp.asarray(matrix.ravel())
    fallback = closure.factor(healthy)

    def loss(values):
        result = closure.factor(values)
        recovered = stx.recover(result, fallback)
        return recovered.operator.matvec(jnp.ones(2)).sum(), result.status

    def entries(values):
        return closure.factor(values).factorization.factors[1].values

    evaluate = jax.jit(jax.value_and_grad(loss, has_aux=True))
    np.testing.assert_array_equal(evaluate(healthy)[1], np.ones(4))
    for index, entry in [(0, jnp.nan), (2, jnp.inf)]:
        bad = healthy.at[index].set(entry)
        (_, status), grad = evaluate(bad)
        assert int(status) == stx.Status.UNRESOLVED
        np.testing.assert_array_equal(grad, np.zeros(4))
        masked, tangent = jax.jvp(entries, (bad,), (jnp.ones_like(bad),))
        assert np.isnan(masked).all()
        np.testing.assert_array_equal(tangent, np.zeros_like(masked))
