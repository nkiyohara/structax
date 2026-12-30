"""Independent rational oracles for the real numbers represented by the input bits."""

import pickle
import subprocess
import sys
from dataclasses import replace
from fractions import Fraction

import numpy as np
import pytest
from support.arrays import to_host_array
from support.denormals import flushed

import structax as stx
from structax.certification import Dyadic, TcbTier, check

BOUND = stx.CertificationLevel.BOUND
UNRESOLVED = stx.CertificationLevel.UNRESOLVED


def _result(value, status=0):
    return stx.Result(np.asarray(value), np.asarray(status), stx.Diagnostics())


def _rational(values):
    return np.vectorize(lambda x: Fraction(float(x)), otypes=[object])(values)


def _solve(a, b):
    # Exact Gauss-Jordan elimination, independent of all stability/structure rules.
    augmented = np.column_stack([a, b])
    for i in range(len(b)):
        pivot = next(j for j in range(i, len(b)) if augmented[j, i])
        augmented[[i, pivot]] = augmented[[pivot, i]]
        augmented[i] /= augmented[i, i]
        for j in range(len(b)):
            if i != j:
                augmented[j] -= augmented[j, i] * augmented[i]
    return augmented[:, -1]


def _contains(interval, vector):
    assert interval.tcb_tier is TcbTier.INDEPENDENTLY_CHECKED
    assert 0 <= interval.lower <= interval.upper
    assert interval.lower**2 <= sum(v**2 for v in vector) <= interval.upper**2
    for x in (interval.lower, interval.upper):
        assert x.denominator.bit_count() == 1


def _oracle(report, matrix, b, y, *, solve=True):
    assert isinstance(report, stx.Certification)
    assert report.certified and report.level is BOUND, report
    b, y = map(_rational, (b, y))
    for col, rhs, answer in zip(
        report.columns, b.reshape(len(b), -1).T, y.reshape(len(y), -1).T, strict=True
    ):
        assert col.level is BOUND and col.reason is None
        exact = _solve(matrix, rhs) if solve else matrix @ rhs
        _contains(col.residual, rhs - matrix @ answer if solve else exact - answer)
        _contains(col.forward, exact - answer)


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("iterative", [False, True])
def test_direct_and_iterative_on_native_arrays(backend, dtype, iterative):
    a = np.array([[4, -1], [-1, 3]], dtype=dtype)
    b = np.array([1, 2], dtype=dtype)
    method = stx.methods.CG(rtol=1e-5, preconditioner=None) if iterative else None
    q = stx.solve(
        stx.dense(backend.array(a), stx.positive_definite), backend.array(b), method=method
    )
    r = stx.results(q)
    _oracle(stx.certify(q, r), _rational(a), b, to_host_array(r.value))


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_composite_solve_and_action_against_fractions(dtype):
    rng = np.random.default_rng(142)
    d = rng.uniform(1, 2, 3).astype(dtype)
    u = rng.normal(size=(3, 2)).astype(dtype)
    a = np.array([[4, 1], [-2, 5]], dtype)
    e = np.array([3, 2], dtype)
    with stx.use_backend("numpy"):
        gram = stx.diag(d) + stx.low_rank(u)
        product = stx.dense(a).T @ stx.diag(e)
        f, g, h, k = map(_rational, (d, u, a, e))
        G = np.diag(f) + g @ g.T
        P = h.T @ np.diag(k)
        for op, matrix in [
            (gram, G),
            (product, P),
            (stx.kron(gram, product), np.kron(G, P)),
            (
                stx.block_diag(gram, product),
                np.block([[G, np.zeros((3, 2), int)], [np.zeros((2, 3), int), P]]),
            ),
            (
                stx.kron_sum(gram, stx.diag(e)),
                np.kron(G, np.eye(2, dtype=int)) + np.kron(np.eye(3, dtype=int), np.diag(k)),
            ),
            (
                2 * stx.diag(d) - 0.25 * stx.identity(3),
                2 * np.diag(f) - Fraction(1, 4) * np.eye(3, dtype=int),
            ),
        ]:
            b = rng.normal(size=(len(matrix), 3)).astype(dtype)
            for solve in (False, True):
                q = (stx.solve if solve else stx.apply)(op, b)
                # Supply a candidate from an external solver, rounded to the output dtype.
                dense = matrix.astype(dtype)
                y = np.linalg.solve(dense, b) if solve else dense @ b
                _oracle(stx.certify(q, _result(y, [0] * 3)), matrix, b, y, solve=solve)


def test_extra_storage_formats_and_rectangular_kronecker():
    with stx.use_backend("numpy"):
        a = np.array([[3.0, 1.0], [0.0, 4.0]])
        b = np.array([0.25, -3.0])
        for op in (
            stx.triangular(a, lower=False),
            stx.banded([a.diagonal(), a.diagonal(1)], [0, 1]),
            stx.sparse(
                np.array([3.0, 5.0, -4.0, 4.0]),
                np.array([0, 0, 0, 1]),
                np.array([0, 1, 1, 1]),
                (2, 2),
            ),
        ):
            y = np.linalg.solve(a, b)
            _oracle(stx.certify(stx.solve(op, b), _result(y)), _rational(a), b, y)
        op = stx.kron(stx.dense(a[:1]), stx.dense(a[:, :1]))
        matrix = np.kron(a[:1], a[:, :1])
        y = matrix @ b
        _oracle(stx.certify(op @ b, _result(y)), _rational(matrix), b, y, solve=False)


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_cancellation_and_exact_tolerance_boundary(dtype):
    big = np.finfo(dtype).max
    a = np.array([[big, 1, -big]], dtype)
    b = np.array([2, 1, 2], dtype)
    with stx.use_backend("numpy"):
        q = stx.apply(stx.dense(a), b)
        candidate = _result(np.zeros(1, dtype))
        assert not stx.certify(q, candidate).certified
        assert not stx.certify(q, candidate, rtol=0.5, atol=np.nextafter(0.5, 0.0)).certified
        _oracle(
            stx.certify(q, candidate, rtol=0.5, atol=0.5),
            _rational(a),
            b,
            candidate.value,
            solve=False,
        )


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_extreme_scale_and_subnormal_in_flushed_environment(dtype):
    d = np.array([np.finfo(dtype).max, np.finfo(dtype).smallest_subnormal], dtype)
    y = np.array([1.0, 0.0], dtype)
    with stx.use_backend("numpy"):
        q = stx.solve(stx.diag(d), d)
        r = _result(y)
        with flushed():
            report = stx.certify(q, r)
            strict = stx.certify(q, r, rtol=0)
        _oracle(report, np.diag(_rational(d)), d, y)
        assert not strict.certified


def test_tampering_and_column_isolation():
    b = np.ones((2, 5))
    with stx.use_backend("numpy"):
        q = stx.solve(stx.diag(np.ones(2)), b)
        r = stx.results(q)
        assert stx.certify(q, r).certified
        r.value[0, 1:] = [2.0, np.nan, np.inf, 1.0]
        report = stx.certify(q, replace(r, status=np.array([0, 0, 0, 0, 1])))
        assert report.level is UNRESOLVED and not report.certified
        assert report.columns[0].level is BOUND
        for col in report.columns[1:]:
            assert col.reason and col.forward is col.residual is None
        with pytest.raises(TypeError):
            pickle.dumps(report)


@pytest.mark.parametrize("bad", [np.nan, np.inf, -np.inf, 0.0, -1.0])
def test_invalid_coefficient_even_with_a_promise(bad):
    q = stx.solve(stx.diag(np.array([bad, 1.0]), stx.positive_definite), np.zeros(2))
    report = stx.certify(q, _result(np.zeros(2)))
    assert report.level is UNRESOLVED and report.reason


def test_reject_malformed_unsupported_and_failed():
    q = stx.solve(stx.diag(np.ones(2)), np.ones(2))
    for result in (
        None,
        np.ones(2),
        _result(np.ones(2, np.float32)),
        _result(np.ones(3)),
        _result(np.ones(2), False),
        _result(np.ones(2), [0]),
        _result(np.ones(2), -1),
        _result(np.ones(2), stx.Status.VIOLATED),
    ):
        assert stx.certify(q, result).level is UNRESOLVED
    assert not stx.certify(stx.logdet(stx.identity(1)), _result(0.0)).certified
    assert not stx.certify(
        stx.solve(stx.diag(np.ones(2)), np.array([np.nan, 1.0])), _result(np.ones(2))
    ).certified
    with pytest.raises(ValueError):
        stx.certify(q, _result(np.ones(2)), max_work=-1)
    for tol in [-1.0, np.nan, np.inf]:
        with pytest.raises(ValueError):
            stx.certify(q, _result(np.ones(2)), rtol=tol)


def test_unproved_stability_and_false_gram():
    u = np.array([[1.0], [2.0]])
    # I + u vᵀ is singular, despite matching factor shapes and a positive diagonal.
    a = stx.diag(np.ones(2)) + stx.low_rank(u, np.array([[-1.0], [0.0]]))
    assert not stx.certify(stx.solve(a, np.zeros(2)), _result(np.zeros(2))).certified


def test_work_exhaustion_and_no_composite_formation():
    n = 4096
    q = stx.solve(stx.diag(np.ones(n)) + stx.low_rank(np.ones((n, 1))), np.full(n, n + 1.0))
    r = _result(np.ones(n))
    assert stx.certify(q, r, max_work=20 * n).certified
    for work in (0, 5 * n, 10 * n):
        report = stx.certify(q, r, max_work=work)
        assert not report.certified
        assert "budget" in (report.reason or report.columns[0].reason)


@pytest.mark.parametrize("proposal", ["root", "quotient"])
def test_corrupt_arithmetic_proposal_is_refused(monkeypatch, proposal):
    q = stx.solve(stx.diag(np.array([3.0])), np.ones(1))
    r = _result(np.array([1 / 3]))
    assert stx.certify(q, r).certified
    zero = Dyadic(0, 0)
    monkeypatch.setattr(check, proposal, lambda *args: (zero, zero) if proposal == "root" else zero)
    assert not stx.certify(q, r).certified


def test_cold_call_never_loads_verification():
    subprocess.run(
        [
            sys.executable,
            "-c",
            """
import sys
import numpy as np
import structax as stx
q = stx.solve(stx.diag(np.ones(2)), np.ones(2))
assert stx.certify(q, stx.results(q)).certified
assert not any(m.startswith("structax.interop.lean") for m in sys.modules)
""",
        ],
        check=True,
    )
