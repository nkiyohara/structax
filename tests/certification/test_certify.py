"""Independent rational oracles for the real numbers represented by the input bits."""

import pickle
import subprocess
import sys
from dataclasses import replace
from fractions import Fraction

import jax
import numpy as np
import pytest
from support.arrays import to_host_array
from support.denormals import flushed

import structax as stx
from structax.certification import Dyadic, TcbTier, check
from structax.certification.actions import Work, read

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


def _rbf(n):
    x = np.linspace(0, 1, n)
    return np.exp(-((x[:, None] - x) ** 2)) + 1e-6 * np.eye(n)


@pytest.mark.parametrize("n,shift", [(30, 0), (6, 100)])
def test_pd_declaration_does_not_require_diagonal_dominance(n, shift):
    k = _rbf(n)
    b = np.arange(1.0, n + 1)
    with stx.use_backend("numpy"):
        op = stx.dense(k, stx.positive_definite)
        if shift:
            # A declaration alone gives no stability bound for the unshifted solve.
            assert not stx.certify(stx.solve(op, b), _result(np.linalg.solve(k, b))).certified
            q = stx.solve(op + shift * stx.identity(n), b)
        else:
            q = stx.apply(op, b)
        r = stx.results(q)
        matrix = _rational(k) + shift * np.eye(n, dtype=int)
        _oracle(stx.certify(q, r), matrix, b, r.value, solve=bool(shift))


@pytest.mark.parametrize(
    "matrix",
    [
        [[1.0, 0.5], [0.0, 1.0]],
        [[0.0, 0.0], [0.0, 1.0]],
        [[1.0, 2.0], [2.0, 1.0]],
    ],
)
def test_contradicted_pd_action(matrix):
    a, b = np.array(matrix), np.ones(2)
    with stx.use_backend("numpy"):
        q = stx.dense(a, stx.positive_definite) @ b
        assert stx.certify(q, _result(a @ b)).level is UNRESOLVED


@pytest.mark.parametrize("sign,scale", [(-1, 1.0), (1, -1.0), (1, 0.0), (-1, 2.0), (1, 2.0)])
def test_pd_declaration_on_inverse_and_scaled_inverse(sign, scale):
    d = np.array([2.0, 3.0])
    with stx.use_backend("numpy"):
        a = stx.dense(-np.diag(d)) if sign < 0 else stx.diag(d)
        op = stx.inv(a)
        if scale != 1:
            op = scale * op
        r = _result(np.full(2, sign * scale))
        assert stx.certify(op @ d, r).certified
        q = stx.assume(op, stx.positive_definite) @ d
        expected = BOUND if sign > 0 and scale > 0 else UNRESOLVED
        assert stx.certify(q, r).level is expected


def test_pd_contradictions_in_composites():
    with stx.use_backend("numpy"):
        d = stx.diag(np.array([-2.0, 3.0]))
        b = np.ones(2)
        for op in (stx.block_diag(d, d), d + stx.identity(2)):
            x = np.tile(b, op.shape[0] // 2)
            r = stx.results(op @ x)
            assert stx.certify(op @ x, r).certified
            assert not stx.certify(stx.assume(op, stx.positive_definite) @ x, r).certified


@pytest.mark.parametrize("case", ["shift", "kron", "band"])
def test_declared_pd_action_with_default_budget(case):
    with stx.use_backend("numpy"):
        if case == "shift":
            op = stx.dense(_rbf(200)) + 0.01 * stx.identity(200)
        elif case == "kron":
            k = stx.dense(_rbf(16))
            op = stx.kron(k, k)
        else:
            band = np.ones(999)
            op = 2 * stx.identity(1000) - stx.banded([band, band], [-1, 1])
        b = np.ones(op.shape[1])
        q = stx.apply(stx.assume(op, stx.positive_definite), b)
        report = stx.certify(q, stx.results(q))
        assert report.level is BOUND, report


def test_declared_pd_product_solve_with_default_budget():
    n = 256
    lower = 2 * np.eye(n) + np.diag(np.full(n - 1, 0.25), -1)
    y = np.ones(n)
    b = lower @ (lower.T @ y)
    with stx.use_backend("numpy"):
        # Separate storage precludes recognizing a shared Gram factor.
        op = stx.dense(lower) @ stx.dense(lower.T.copy())
        q = stx.solve(stx.assume(op, stx.positive_definite), b)
        report = stx.certify(q, _result(y), rtol=0)
        assert report.level is BOUND, report
        assert report.columns[0].forward.upper == 0


def test_nested_composite_rejects_nonpositive_diagonal():
    with stx.use_backend("numpy"):
        d = stx.diag(np.array([3.0, 1.0]))
        block = stx.block_diag(stx.diag(np.array([4.0])), stx.kron(d, d))
        b = np.ones(5)
        for shift in (0.5, 1.0, 1.5):
            op = block - shift * stx.identity(5)
            r = stx.results(op @ b)
            assert stx.certify(op @ b, r).certified
            q = stx.assume(op, stx.positive_definite) @ b
            assert stx.certify(q, r).certified == (shift < 1)


def test_exact_composite_diagonal_order_and_unknown_product():
    with stx.use_backend("numpy"):
        d = stx.diag(np.array([3.0, 5.0]))
        a = stx.dense(np.diag([2.0, 7.0]))
        op = stx.block_diag(stx.identity(1), stx.kron(d, a))
        shift = 2.0**-60
        diagonal = read(op - shift * stx.identity(5), Work(1000)).diagonal
        assert [v.fraction for v in diagonal] == [
            Fraction(x) - Fraction(shift) for x in (1, 6, 21, 10, 35)
        ]
        assert read(a @ d, Work(1000)).diagonal is None
        assert read(a @ d + stx.identity(2), Work(1000)).diagonal is None


@pytest.mark.parametrize("field", ["residual", "forward"])
def test_diagnostic_evidence_cannot_satisfy_bound(field):
    q = stx.diag(np.ones(2)) @ np.ones(2)
    report = stx.certify(q, _result(np.ones(2)))
    assert report.certified
    col = report.columns[0]
    diagnostic = replace(getattr(col, field), tcb_tier=TcbTier.DIAGNOSTIC)
    col = replace(col, **{field: diagnostic})
    report = replace(report, columns=(col,))
    assert col.level is report.level is stx.CertificationLevel.DIAGNOSTIC
    assert not report.certified


@pytest.mark.parametrize("rhs_dtype", [np.float32, np.float64])
def test_stored_numpy_precision_outside_backend_context(jax_x64_disabled, rhs_dtype):
    with stx.use_backend("numpy"):
        q = stx.solve(stx.diag(np.array([2.0, 3.0])), np.ones(2, dtype=rhs_dtype))
        r = stx.results(q)
        expected = stx.certify(q, r)
        assert expected.certified and r.value.dtype == np.float64
    assert stx.certify(q, r) == expected
    assert not stx.certify(q, replace(r, value=r.value.astype(np.float32))).certified


@pytest.mark.torch
@pytest.mark.parametrize("transform", ["grad", "vmap"])
def test_torch_transforms_refuse_traced_storage(transform):
    torch = pytest.importorskip("torch")
    with stx.use_backend("torch"):
        b = torch.ones(2, dtype=torch.float64)
        r = _result(np.ones(2))

        def evaluate(d):
            report = stx.certify(stx.diag(d) @ b, r)
            assert report.level is UNRESOLVED and report.reason
            return d.sum()

        if transform == "grad":
            torch.func.grad(evaluate)(b)
        else:
            torch.func.vmap(evaluate)(b[None, :])


def test_jax_host_conversion_keeps_original_words_and_rejects_native_downcast():
    b = np.ones(2)
    d = b + 2.0**-30
    with jax.enable_x64(False), stx.use_backend("jax"):
        q = stx.diag(d) @ b
        r = stx.results(q)
        assert r.value.dtype == np.float32
        report = stx.certify(q, r)
        assert report.certified and report.columns[0].residual.lower > 0
    assert stx.certify(q, r) == report
    native = stx.diag(jax.device_put(d)) @ b
    assert not stx.certify(native, r).certified


def test_jax_tracing_refuses_nonconcrete_values():
    q = stx.diag(np.ones(2)) @ np.ones(2)
    r = _result(np.ones(2))

    @jax.jit
    def evaluate(value):
        report = stx.certify(q, replace(r, value=value))
        assert report.level is UNRESOLVED and report.reason
        return value

    evaluate(r.value)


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


ROUNDED_THIRD_ERROR = Fraction(1, 54043195528445952)


@pytest.mark.parametrize("mode", ["dyadic", "rump", "eft"])
@pytest.mark.parametrize("sign", [1, -1])
def test_literal_weight_is_not_rounded_before_the_check(mode, sign):
    b = np.ones(1)
    with stx.use_backend("numpy"):
        q = stx.solve(3 * sign * stx.diag(np.ones(1)), b)
        r = stx.results(q)
        assert r.value[0] == sign * (1 / 3)
        assert abs(Fraction(sign, 3) - Fraction(float(r.value[0]))) == ROUNDED_THIRD_ERROR
        assert not stx.certify(q, r, rtol=0, atol=0, mode=mode).certified
        report = stx.certify(q, r, mode=mode)
        _oracle(report, _rational([[3.0 * sign]]), b, r.value)
        assert report.columns[0].forward.upper >= ROUNDED_THIRD_ERROR
        assert report.columns[0].residual.upper >= 3 * ROUNDED_THIRD_ERROR


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("weight", [3, -3, 5, 0.3, 2**60 + 1, np.array(3.0), 2, -4, 0.5])
def test_scaled_solve_keeps_the_exact_coefficient(dtype, weight):
    if isinstance(weight, np.ndarray):
        weight = weight.astype(dtype)
    d, a = np.array([1, 2], dtype), np.array([[4, 1], [-2, 5]], dtype)
    w = Fraction(weight if isinstance(weight, int) else float(weight))
    f, g = np.diag(_rational(d)), _rational(a)
    # An exact reciprocal leaves the inverse, and the residual is that of A y = b / w.
    divided = isinstance(weight, int | float) and weight in (2, -4, 0.5)
    with stx.use_backend("numpy"):
        for op, matrix in (
            (stx.dense(a), g),
            (stx.dense(a) @ stx.diag(d), g @ f),
            (stx.kron(stx.diag(d), stx.dense(a)), np.kron(f, g)),
            (stx.block_diag(stx.dense(a), stx.diag(d)), np.block([[g, 0 * g], [0 * g, f]])),
        ):
            b = np.ones(len(matrix), dtype)
            q = stx.solve(weight * op, b)
            r = stx.results(q)
            report = stx.certify(q, r)
            if divided:
                _oracle(report, matrix, b / dtype(weight), r.value)
            else:
                _oracle(report, w * matrix, b, r.value)


def test_exact_claims_for_exact_problems_are_still_certified():
    b = np.ones(1)
    a = stx.diag(np.ones(1))
    with stx.use_backend("numpy"):
        # The caller supplies the rounded 1/3 here, so it is the exact coefficient.
        for op in (
            (1 / 3) * stx.inv(a),
            stx.inv(2 * a),
            stx.inv(-0.5 * a),
            stx.inv(stx.inv(3 * a)),
        ):
            q = op @ b
            report = stx.certify(q, stx.results(q), rtol=0, atol=0)
            assert report.certified, report
            assert report.columns[0].forward.upper == 0


@pytest.mark.parametrize("weight", [3, np.array(3.0)])
def test_inverse_of_a_scaled_inverse_makes_no_rounded_claim(weight):
    with stx.use_backend("numpy"):
        q = stx.inv(weight * stx.inv(stx.diag(np.ones(1)))) @ np.ones(1)
        r = stx.results(q)
        assert r.value[0] == 1 / 3
        # An inverse inside the coefficient is outside what `certify` can read.
        assert not stx.certify(q, r, rtol=0, atol=0).certified
