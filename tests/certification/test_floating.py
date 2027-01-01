"""Differential checks against the query words and the independent dyadic evaluator."""

import os
import subprocess
import sys
from dataclasses import replace
from fractions import Fraction

import jax
import numpy as np
import pytest
from support.denormals import flushed

import structax as stx
from structax.backends import native_backend_of
from structax.certification import TcbTier
from structax.certification.rounding import gamma

MODES = ("rump", "eft")


def _result(value, array=np.asarray):
    status = np.zeros(value.shape[1:], dtype=np.int32)
    return stx.Result(array(value), array(status), stx.Diagnostics())


def _q(x):
    return np.vectorize(lambda t: Fraction(float(t)), otypes=[object])(x)


def _check(interval, exact):
    assert interval.tcb_tier is TcbTier.INDEPENDENTLY_CHECKED
    square = sum(t * t for t in exact)
    assert 0 <= interval.lower <= interval.upper
    assert interval.lower**2 <= square <= interval.upper**2


def _compare(query, result, residual, mode, *, atol=1.0):
    reference = stx.certify(query, result, atol=atol, require="bound")
    report = stx.certify(query, result, mode=mode, atol=atol, require="bound")
    for a, b, r in zip(
        reference.columns, report.columns, residual.reshape(len(residual), -1).T, strict=True
    ):
        _check(a.residual, r)
        _check(b.residual, r)
        assert a.forward.lower <= b.forward.upper
        assert b.forward.lower <= a.forward.upper
    return report


@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_random_residuals(backend, mode, dtype):
    rng = np.random.default_rng(142)
    for n in (1, 3, 8, 19):
        a = (rng.normal(size=(n, n)) + 3 * n * np.eye(n)).astype(dtype)
        x = rng.normal(size=(n, 3)).astype(dtype)
        b = (a @ x).astype(dtype)
        op = stx.dense(backend.array(a))
        exact = _q(a) @ _q(x) - _q(b)
        _compare(op @ backend.array(x), _result(b, backend.array), exact, mode)
        _compare(stx.solve(op, backend.array(b)), _result(x, backend.array), -exact, mode)


@pytest.mark.parametrize("mode", MODES)
def test_structures_and_transposes(backend, mode):
    array = backend.array
    a = np.array([[4.0, 0.0], [-1.0, 5.0]])
    v = array(np.array([4.0, 2.0, -3.0, 5.0]))
    i, j = [0, 1, 1, 1], [0, 0, 0, 1]
    d = np.array([2.0, 3.0])
    u = np.array([[1.0], [2.0]])
    gram = stx.diag(array(d)) + stx.low_rank(array(u))
    product = stx.dense(array(a)).T @ stx.diag(array(d))
    g, p = np.diag(d) + u @ u.T, a.T @ np.diag(d)
    for op, matrix in [
        (stx.triangular(array(a), lower=True), a),
        (stx.banded([array(a.diagonal()), array(a.diagonal(-1))], [0, -1]), a),
        (stx.sparse(v, array(i), array(j), (2, 2)), a),
        (gram, g),
        (product, p),
        (stx.kron(gram, product), np.kron(g, p)),
        (stx.block_diag(gram, product), np.block([[g, 0 * g], [0 * p, p]])),
        (2 * stx.diag(array(d)) - 0.25 * stx.identity(2), 2 * np.diag(d) - 0.25 * np.eye(2)),
    ]:
        x = np.arange(1.0, len(matrix) + 1) / 3
        b = matrix @ x
        _compare(stx.solve(op, array(b)), _result(x, array), _q(b) - _q(matrix) @ _q(x), mode)
        _compare(
            op.T @ array(x),
            _result(matrix.T @ x, array),
            _q(matrix.T) @ _q(x) - _q(matrix.T @ x),
            mode,
        )


@pytest.mark.parametrize("mode", MODES)
def test_extra_actions(mode):
    with stx.use_backend("numpy"):
        a = stx.diag(np.array([2.0, 3.0]))
        for op, matrix in [
            (stx.permutation(np.array([1, 0])), np.eye(2)[::-1]),
            (stx.selection(np.array([0, 0]), 2).T, np.array([[1.0, 1.0], [0.0, 0.0]])),
            (
                stx.sparsity.static_sparse(np.array([2.0, 3.0, 1.0]), [0, 1, 1], [0, 1, 1], (2, 2)),
                np.diag([2.0, 4.0]),
            ),
            (stx.block([[a, None], [a, a]]), np.kron([[1, 0], [1, 1]], np.diag([2.0, 3.0]))),
        ]:
            x = np.arange(1.0, len(matrix) + 1) / 3
            b = matrix @ x
            report = stx.certify(op @ x, _result(b), mode=mode, require="bound")
            _check(report.columns[0].residual, _q(matrix) @ _q(x) - _q(b))


def test_heavy_cancellation(backend):
    a = np.array([[2.0**70, 1.0, -(2.0**70)], [1 + 2.0**-27, 1.0, -1.0]])
    x = np.array([1 - 2.0**-27, 1.0, 1 - 2.0**-27])
    y = np.ones(2)
    q, r = stx.dense(backend.array(a)) @ backend.array(x), _result(y, backend.array)
    exact = _q(a) @ _q(x) - _q(y)
    loose, tight = [_compare(q, r, exact, mode, atol=1e8).columns[0].residual for mode in MODES]
    assert tight.upper < loose.upper / 1000
    assert stx.certify(q, r, mode="eft").certified
    assert not stx.certify(q, r, mode="rump").certified


@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_gradual_underflow_and_large_partner(backend, mode, dtype):
    tiny = np.finfo(dtype).smallest_subnormal
    a = np.array([[tiny, 0.0], [0.0, tiny]], dtype)
    x = np.array([0.5, np.finfo(dtype).max / 2**30], dtype)
    y = np.zeros(2, dtype)
    _compare(
        stx.dense(backend.array(a)) @ backend.array(x),
        _result(y, backend.array),
        _q(a) @ _q(x),
        mode,
    )


@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("exponent", [-1080, -1075, -1023, -980])
def test_same_sign_underflow_dot(backend, mode, exponent):
    # Normal inputs, but at -1080 even 1024 products rounded individually
    # to zero lose 16 units of the smallest subnormal in the exact sum.
    n = 1024
    mantissa = np.nextafter(1.0, 2.0)
    a = np.full((1, n), np.ldexp(mantissa, exponent // 2))
    x = np.full(n, np.ldexp(mantissa, exponent - exponent // 2))
    _compare(
        stx.dense(backend.array(a)) @ backend.array(x),
        _result(np.zeros(1), backend.array),
        _q(a) @ _q(x),
        mode,
    )


def test_two_prod_underflow_before_reduction():
    from structax.certification.rounding import _two_prod

    # Check each tail before outward rounding in the reduction can hide its loss.
    exponents = np.arange(1024) % 101 - 1080
    mantissa = np.nextafter(1.0, 2.0)
    a = np.ldexp(mantissa, exponents // 2)
    x = np.ldexp(mantissa, exponents - exponents // 2)
    p, tail, radius = _two_prod(a, x)
    exact = _q(a) * _q(x)
    represented = _q(p) + _q(tail)
    assert np.all(abs(exact - represented) <= _q(radius))
    assert abs(sum(exact) - sum(represented)) <= sum(_q(radius))


def test_two_prod_safe_range():
    from structax.certification.rounding import _two_prod

    lo, hi = 2.0**-450, 2.0**450
    a = np.array([np.nextafter(lo, 0.0), lo, hi, np.nextafter(hi, np.inf)])
    x = np.full_like(a, 1.1)
    for left, right in ((a, x), (x, a)):
        p, tail, radius = _two_prod(left, right)
        np.testing.assert_array_equal(radius > 0, [True, False, False, True])
        assert np.all(abs(_q(left) * _q(right) - _q(p) - _q(tail)) <= _q(radius))


@pytest.mark.parametrize("mode", MODES)
def test_ill_conditioned_and_extreme_diagonal(backend, mode):
    d = np.array([2.0**-400, 2.0**400])
    y = np.array([np.nextafter(1.0, 2.0), 1.0])
    report = _compare(
        stx.solve(stx.diag(backend.array(d)), backend.array(d)),
        _result(y, backend.array),
        _q(d) - _q(d) * _q(y),
        mode,
    )
    _check(report.columns[0].forward, _q(y) - 1)


@pytest.mark.parametrize("mode", MODES)
def test_columns_and_overflow(backend, mode):
    x = np.array([[1.0, np.finfo(float).max, np.nan, 2.0, 3.0]])
    value = np.array([[2.0, 0.0, 0.0, 4.0, 7.0]])
    q = stx.dense(backend.array([[2.0]])) @ backend.array(x)
    r = replace(_result(value, backend.array), status=backend.array([0, 0, 0, 1, 0]))
    report = stx.certify(q, r, mode=mode)
    assert report.columns[0].level == stx.CertificationLevel.BOUND
    assert not report.certified
    for c in report.columns[1:]:
        assert c.reason and c.residual is c.forward is None


def test_eft_intermediate_overflow():
    with stx.use_backend("numpy"):
        big = np.finfo(float).max / 2
        # A finite product can use the fallback even if splitting would overflow.
        q = stx.dense(np.array([[big]])) @ np.array([0.5])
        assert stx.certify(q, _result(np.array([big / 2])), mode="eft").certified
        # Overflow in the product itself still prevents certification.
        q = stx.dense(np.array([[big]])) @ np.array([4.0])
        assert not stx.certify(q, _result(np.array([big / 2])), mode="eft").certified
        # All products are finite. Adding two of them overflows.
        q = stx.dense(np.full((1, 2), 2.0**512)) @ np.full(2, 2.0**511)
        assert not stx.certify(q, _result(np.zeros(1)), mode="eft", atol=big).certified


@pytest.mark.parametrize("bits", [24, 53])
def test_gamma_domain(bits):
    k = 2**bits
    u = 1 / k
    for n in (1, 37, k - 1):
        assert Fraction(gamma(n, u)) >= Fraction(n, k - n)
    for n in (k, k + 1):
        with pytest.raises(ValueError, match="k"):
            gamma(n, u)


def _diagnostic(q, r, reason, mode="rump"):
    report = stx.certify(q, r, mode=mode)
    assert report.level is stx.CertificationLevel.DIAGNOSTIC and not report.certified
    assert reason in report.explain()
    for c in report.columns:
        assert c.residual.tcb_tier is c.forward.tcb_tier is TcbTier.DIAGNOSTIC
        assert c.forward.upper is None
    with pytest.raises(ValueError, match=reason):
        stx.certify(q, r, require="bound", mode=mode)


@pytest.mark.parametrize("mode", ["dyadic", *MODES])
def test_unverified_precision(backend, monkeypatch, mode):
    x = backend.array(np.ones(3))
    q = stx.diag(x) @ x
    r = _result(np.ones(3), backend.array)
    _diagnostic(q, replace(r, value=backend.array(np.ones(3, np.float16))), "float16", mode)
    runtime = native_backend_of(x)
    monkeypatch.setattr(runtime, "certification_issue", staticmethod(lambda value: "Unverified"))
    if mode == "dyadic":
        assert stx.certify(q, r, mode=mode, require="bound").level is stx.CertificationLevel.BOUND
    else:
        _diagnostic(q, r, "Unverified", mode)


@pytest.mark.parametrize(
    "flag",
    [
        "--xla_cpu_enable_fast_math",
        "--xla_cpu_enable_fast_math=1",
        "--xla_cpu_enable_fast_math=True",
        "--xla_cpu_enable_fast_math=TRUE",
        "-XLA_CPU_ENABLE_FAST_MATH=unknown",
        "--xla_cpu_enable_fast_math=",
    ],
)
def test_jax_fast_math(monkeypatch, flag):
    with stx.use_backend("jax"):
        x = jax.device_put(np.ones(2))
        q, r = stx.diag(x) @ x, _result(np.ones(2), jax.device_put)
        monkeypatch.setenv("XLA_FLAGS", f"--other=1\t{flag} --xla_cpu_enable_fast_math=0")
        for mode in MODES:
            _diagnostic(q, r, "XLA fast math", mode)
        assert stx.certify(q, r, require="bound").level is stx.CertificationLevel.BOUND


@pytest.mark.parametrize("value", ["false", "FALSE", "0"])
def test_jax_fast_math_disabled(monkeypatch, value):
    with stx.use_backend("jax"):
        x = jax.device_put(np.ones(2))
        q, r = stx.diag(x) @ x, _result(np.ones(2), jax.device_put)
        flags = f"--other_xla_cpu_enable_fast_math=true --xla_cpu_enable_fast_math={value}"
        monkeypatch.setenv("XLA_FLAGS", flags)
        for mode in MODES:
            assert (
                stx.certify(q, r, mode=mode, require="bound").level is stx.CertificationLevel.BOUND
            )


@pytest.mark.parametrize("source", ["file", "cleared", "unset", "false", "0"])
def test_jax_runtime_fast_math(tmp_path, source):
    env = dict(os.environ, JAX_PLATFORMS="cpu")
    flag = "--xla_cpu_enable_fast_math="
    if source == "file":
        path = tmp_path / "fast.flags"
        path.write_text(flag + "true\n")
        env["XLA_FLAGS"] = str(path)
    elif source == "unset":
        env.pop("XLA_FLAGS", None)
    else:
        env["XLA_FLAGS"] = flag + ("true" if source == "cleared" else source)
    _check_jax_runtime(env, source)


@pytest.mark.parametrize("source", ["benign_file", "thread_flags"])
def test_jax_unverified_flag_file(tmp_path, source):
    if source == "benign_file":
        path = tmp_path / "safe.flags"
        path.write_text("--xla_cpu_enable_fast_math=false\n")
        flags = str(path)
    else:
        flags = "--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1"
    _check_jax_runtime(dict(os.environ, JAX_PLATFORMS="cpu", XLA_FLAGS=flags), source)


def _check_jax_runtime(env, source):
    code = """
import os
import sys
import jax
import pytest

source = sys.argv[1]
x = jax.numpy.ones(2).block_until_ready()
if source == "cleared":
    del os.environ["XLA_FLAGS"]

import structax as stx

q = stx.diag(x) @ x
r = stx.results(q)
assert stx.certify(q, r, mode="dyadic", require="bound").level is stx.CertificationLevel.BOUND
for mode in ("rump", "eft"):
    report = stx.certify(q, r, mode=mode)
    if source in ("file", "cleared"):
        assert report.level is stx.CertificationLevel.DIAGNOSTIC, report.explain()
        with pytest.raises(ValueError, match="XLA fast math"):
            stx.certify(q, r, mode=mode, require="bound")
    else:
        assert report.level is stx.CertificationLevel.BOUND, report.explain()
        stx.certify(q, r, mode=mode, require="bound")
"""
    subprocess.run([sys.executable, "-c", code, source], env=env, check=True, timeout=60)


def test_jax_missing_debug_options(monkeypatch):
    from jaxlib import xla_client

    x = jax.device_put(np.ones(2))
    q, r = stx.diag(x) @ x, _result(np.ones(2), jax.device_put)
    monkeypatch.setattr(xla_client, "CompileOptions", object)
    for mode in MODES:
        _diagnostic(q, r, "Cannot verify XLA fast math", mode)


def test_host_profile():
    x = np.ones(2)
    with flushed():
        _diagnostic(stx.diag(x) @ x, _result(x), "subnormal")


def test_highest_overrides_reduced_default(monkeypatch):
    calls = []
    original = jax.numpy.matmul

    def inspect(*args, **kwargs):
        calls.append(kwargs.get("precision"))
        return original(*args, **kwargs)

    with jax.default_matmul_precision("bfloat16"), jax.enable_x64(False), stx.use_backend("jax"):
        x = jax.device_put(np.ones(2, np.float32))
        a = jax.device_put(np.eye(2, dtype=np.float32))
        q = stx.dense(a) @ x
        r = _result(np.ones(2, np.float32), jax.device_put)
        monkeypatch.setattr(jax.numpy, "matmul", inspect)
        assert stx.certify(q, r, mode="rump").certified
        assert calls and all(p is jax.lax.Precision.HIGHEST for p in calls)
        _diagnostic(q, replace(r, value=x.astype(jax.numpy.bfloat16)), "bfloat16")


@pytest.mark.torch
def test_torch_precision():
    torch = pytest.importorskip("torch")
    with stx.use_backend("torch"):
        x = torch.ones(2)
        q, r = stx.diag(x) @ x, _result(np.ones(2, np.float32), torch.as_tensor)
        old = torch.get_float32_matmul_precision()
        try:
            torch.set_float32_matmul_precision("high")
            _diagnostic(q, r, "TF32")
            _diagnostic(q, r, "TF32", "eft")
            for dtype in (torch.float32, torch.float64):
                y = x.to(dtype)
                report = stx.certify(
                    stx.diag(y) @ y, replace(r, value=y), mode="dyadic", require="bound"
                )
                assert report.level is stx.CertificationLevel.BOUND
            torch.set_float32_matmul_precision("highest")
            _diagnostic(q, replace(r, value=x.to(torch.bfloat16)), "bfloat16")
            for mode in ("dyadic", "eft"):
                _diagnostic(q, replace(r, value=x.to(torch.bfloat16)), "bfloat16", mode)
            with torch.autocast(device_type="cpu"):
                _diagnostic(q, r, "autocast")
        finally:
            torch.set_float32_matmul_precision(old)


def test_coefficient_profile_and_matmul_dtype(monkeypatch):
    with stx.use_backend("numpy"):
        x = np.ones(2)
        r = _result(x)
        _diagnostic(stx.diag(x.astype(np.float16)) @ x, r, "float16")
        q = stx.dense(np.eye(2)) @ x
        monkeypatch.setattr(
            native_backend_of(x),
            "certification_matmul",
            staticmethod(lambda a, b, like: (a @ b).astype(np.float32)),
        )
        _diagnostic(q, r, "binary64")


@pytest.mark.parametrize("mode", MODES)
def test_large_gram_budget(backend, mode):
    n = 32768
    u = backend.array(np.ones(n))
    q = stx.solve(stx.diag(u) + stx.low_rank(u[:, None]), u * (n + 1))
    result = _result(np.ones(n), backend.array)
    assert stx.certify(q, result, mode=mode, max_work=n).certified
    assert "budget" in stx.certify(q, result, mode=mode, max_work=1).explain()
    assert "budget" in stx.certify(q, result, max_work=n).explain()


@pytest.mark.parametrize("mode", MODES)
def test_random_exponents_and_fractional_residuals(backend, mode):
    rng = np.random.default_rng(14200)
    for n in (2, 5, 16, 33):
        a = np.ldexp(rng.uniform(-1, 1, (6, n)), rng.integers(-450, 451, (6, n)))
        x = np.ldexp(rng.uniform(-1, 1, (n, 4)), rng.integers(-450, 451, (n, 4)))
        y = a @ x
        _compare(
            stx.dense(backend.array(a)) @ backend.array(x),
            _result(y, backend.array),
            _q(a) @ _q(x) - _q(y),
            mode,
            atol=1e300,
        )


def test_exact_transformations():
    from structax.certification.rounding import _two_prod, _two_sum

    rng = np.random.default_rng(14201)
    x, y = np.ldexp(rng.uniform(-1, 1, (2, 512)), rng.integers(-440, 441, (2, 512)))
    s, e = _two_sum(x, y)
    p, f, r = _two_prod(x, y)
    assert not r.any()
    np.testing.assert_array_equal(_q(s) + _q(e), _q(x) + _q(y))
    np.testing.assert_array_equal(_q(p) + _q(f), _q(x) * _q(y))


@pytest.mark.parametrize("mode", MODES)
def test_known_exact_solution_and_perturbed_candidate(backend, mode):
    rng = np.random.default_rng(14202)
    for n in (3, 7, 11):
        a = rng.integers(-3, 4, (n, n)) + 5 * n * np.eye(n)
        exact = rng.integers(-10, 10, n).astype(float)
        b = a @ exact
        y = exact + rng.normal(size=n) * 1e-7
        query = stx.solve(stx.dense(backend.array(a)), backend.array(b))
        report = _compare(query, _result(y, backend.array), _q(b) - _q(a) @ _q(y), mode)
        _check(report.columns[0].forward, _q(y) - _q(exact))


@pytest.mark.parametrize("mode", MODES)
def test_scaled_inverse_and_false_gram(mode):
    with stx.use_backend("numpy"):
        d = np.array([3.0, 4.0])
        b = np.array([1.0, 2.0])
        y = 0.25 * b / d
        query = (0.25 * stx.inv(stx.diag(d))) @ b
        report = _compare(query, _result(y), _q(b) / 4 - _q(d) * _q(y), mode)
        _check(report.columns[0].forward, _q(y) - _q(b) / 4 / _q(d))
        u = np.array([[1.0], [2.0]])
        v = np.array([[-1.0], [0.0]])
        op = stx.diag(np.ones(2)) + stx.low_rank(u, v)
        q = stx.solve(op, np.zeros(2))
        assert "stability" in stx.certify(q, _result(np.zeros(2)), mode=mode).explain()


@pytest.mark.parametrize("mode", MODES)
def test_declared_positive_sparse_minor(mode):
    with stx.use_backend("numpy"):
        rows = np.array([0, 1, 0, 0, 1, 1])
        cols = np.array([0, 1, 1, 1, 0, 0])
        for off, valid in [(0.25, True), (0.75, False)]:
            a = stx.sparse(
                np.array([1.0, 1.0, off, off, off, off]), rows, cols, (2, 2), stx.positive_definite
            )
            q = a @ np.ones(2)
            assert stx.certify(q, _result(np.full(2, 1 + 2 * off)), mode=mode).certified is valid


@pytest.mark.parametrize("a,b", [(2.0**998, 1.0), (1.4e300, 1e-300), (1e-300, 1.4e300)])
def test_eft_large_finite_product(a, b):
    with stx.use_backend("numpy"), np.errstate(over="raise", invalid="raise"):
        query = stx.apply(stx.dense(np.array([[a]])), np.array([b]))
        result = _result(np.array([a * b]))
        report = stx.certify(query, result, mode="eft")
        assert report.certified
        _check(report.columns[0].residual, [Fraction(a) * Fraction(b) - Fraction(a * b)])
