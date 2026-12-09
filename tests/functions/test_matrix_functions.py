"""Dense references and matrix-free checks for scalar matrix functions."""

import importlib
import inspect
import subprocess
import sys

import jax
import jax.numpy as jnp
import numpy as np
import pytest
import scipy.linalg as sla
from support.cases import representative_cases

import structax as stx
from structax import functions, kernels
from structax.backends import use_backend
from structax.functions import matrix_functions as mf
from structax.functions import spectral
from structax.functions.matrix_functions import cos, inv_sqrt, schur_parlett
from structax.functions.spectral import eigenpairs, singular_triplets
from structax.operators import exp, log, power, same, sqrt
from structax.rules import default_rules
from structax.rules.derivatives import function_chain

RULES = stx.rules.default_rules

CUBIC = mf.scalar_function(
    "cubic",
    lambda x: x * x * x + 2 * x,
    derivative=lambda x: 3 * x * x + 2,
    taylor=lambda x, k: x * 3 if k == 2 else x * 0 + int(k == 3),
)


@pytest.fixture(autouse=False)
def double_precision():
    with jax.enable_x64():
        yield


def compute(query, **kwargs):
    return stx.compute(query, rules=RULES, **kwargs, return_result=True)


def check_answer(answer, expected, *, atol=2e-10, rtol=2e-10):
    assert answer.ok, answer
    np.testing.assert_allclose(answer.value, expected, atol=atol, rtol=rtol)


REFERENCES = (
    (exp, sla.expm),
    (log, sla.logm),
    (sqrt, sla.sqrtm),
    (lambda a: power(a, -0.5), lambda a: np.linalg.inv(sla.sqrtm(a))),
    (mf.inv_sqrt, lambda a: np.linalg.inv(sla.sqrtm(a))),
    (mf.sin, sla.sinm),
    (mf.cos, sla.cosm),
    (mf.sinh, sla.sinhm),
    (mf.cosh, sla.coshm),
    (mf.tanh, sla.tanhm),
    (CUBIC, lambda a: a @ a @ a + 2 * a),
)


def triangular(roots):
    return np.diag(roots) + np.array(((0.0, 0.7, -0.3), (0.0, 0.0, 0.8), (0.0, 0.0, 0.0)))


@pytest.mark.slow
@pytest.mark.usefixtures("double_precision")
@pytest.mark.parametrize("function,reference", REFERENCES)
@pytest.mark.parametrize("spectrum", [(0.6, 1.4, 2.7), (1.0, 1.00000001, 1.0), (1.0, 3.0, 1.0)])
def test_schur_parlett(spectrum, function, reference):
    a = triangular(spectrum)
    q, _ = np.linalg.qr(np.array(((1.0, 2.0, 0.0), (2.0, -1.0, 1.0), (0.0, 1.0, 2.0))))
    # Keep the clustered and defective cases triangular to specify their eigenvalues exactly.
    if spectrum == (0.6, 1.4, 2.7):
        a = q @ a @ q.T
    b = np.arange(1.0, 7.0).reshape(3, 2) / 4
    expected = reference(a)
    f = function(stx.dense(a))
    queries = (stx.apply(f, b), stx.trace(f), stx.diagonal(f, 1), stx.quad(f, b))
    answers = compute(queries)
    for answer, value in zip(
        answers,
        (
            expected @ b,
            np.trace(expected),
            np.diag(expected, 1),
            np.sum(b * (expected @ b), axis=0),
        ),
        strict=True,
    ):
        check_answer(answer, value)


@pytest.mark.usefixtures("double_precision")
def test_complex_pair_and_custom_function_against_funm():
    a = np.array(((1.0, -0.8, 0.4), (0.9, 1.0, -0.1), (0.0, 0.0, 2.0)))
    f = mf.scalar_function("shifted_cosine", lambda x: kernels.cos(x + 0.4))
    b = np.array([0.3, 1.0, -1.0])
    for function, expected in (
        (f, sla.funm(a, lambda z: np.cos(z + 0.4))),
        (mf.sin, sla.sinm(a)),
    ):
        query = stx.apply(function(stx.dense(a)), b)
        plan = stx.plan(query, rules=RULES)
        check_answer(jax.jit(lambda: plan(query, return_result=True))(), expected @ b)


@pytest.mark.usefixtures("double_precision")
@pytest.mark.parametrize("value", [1e-20j, 2e-20 - 1e-20j])
def test_sine_preserves_small_complex_coefficients(value):
    with use_backend("numpy"):
        a = stx.diag(np.array([value], dtype=np.complex128))
        x = np.array([1e20])
        check_answer(stx.compute(stx.sin(a) @ x, return_result=True), np.sin(value) * x, atol=0)


@pytest.mark.usefixtures("double_precision")
@pytest.mark.parametrize("function,reference", REFERENCES)
def test_hermitian_queries(function, reference):
    a = np.array(((1.2, 0.3, -0.1), (0.3, 1.5, 0.2), (-0.1, 0.2, 1.3)))
    expected = reference(a)
    f = function(stx.dense(a, stx.hermitian))
    b = np.array([1.0, -0.5, 1.5])
    answer = compute((stx.apply(f, b), stx.trace(f), stx.diagonal(f), stx.quad(f, b)))
    for result, wanted in zip(
        answer,
        (expected @ b, np.trace(expected), np.diag(expected), b @ expected @ b),
        strict=True,
    ):
        check_answer(result, wanted)


@pytest.mark.usefixtures("double_precision")
def test_nonhermitian_normal_operator():
    a = np.array(((0.0, -1.0), (1.0, 0.0)))
    b = np.array([1.0, 2.0])
    query = stx.apply(mf.sin(stx.dense(a, stx.normal)), b)
    rules = RULES.without("matrix_function_schur")
    plan = stx.plan(query, rules=rules)
    assert "normal_schur_eigen" in plan.explain()
    check_answer(plan(query, return_result=True), sla.sinm(a) @ b)
    bad = stx.apply(mf.sin(stx.dense(a + np.diag([0.0, 1.0]), stx.normal)), b)
    answer = plan(bad, return_result=True)
    assert np.all(answer.status == stx.Status.VIOLATED)
    assert np.isnan(answer.value).all()


@pytest.mark.slow
@pytest.mark.usefixtures("double_precision")
@pytest.mark.parametrize("function", [log, sqrt, mf.inv_sqrt])
@pytest.mark.parametrize("properties", [(), (stx.hermitian,)])
def test_invalid_domain(function, properties):
    a = np.diag([-0.5, 1.0, 2.0])
    f = function(stx.dense(a, *properties))
    for query in (stx.apply(f, np.ones(3)), stx.trace(f), stx.diagonal(f)):
        answer = compute(query)
        assert np.all(answer.status == stx.Status.VIOLATED)
        assert np.isnan(answer.value).all()


@pytest.mark.usefixtures("double_precision")
def test_nonanalytic_zero_and_custom_domain():
    a = stx.triangular(np.array(((0.0, 1.0), (0.0, 0.0))), lower=False)
    bad_root = compute(stx.apply(sqrt(a), np.ones(2)))
    assert np.all(bad_root.status == stx.Status.UNRESOLVED)
    assert np.isnan(bad_root.value).all()
    f = mf.scalar_function("square_in_unit_disk", lambda x: x * x, domain="unit_disk")
    a = stx.diag(np.array([0.5, 1.1]))
    bad_domain = compute(stx.trace(f(a)))
    assert bad_domain.status == stx.Status.VIOLATED and np.isnan(bad_domain.value)


@pytest.mark.slow
@pytest.mark.usefixtures("double_precision")
@pytest.mark.parametrize("properties", [(), (stx.hermitian,)])
@pytest.mark.parametrize(
    "function,reference", [(exp, sla.expm), (mf.cos, sla.cosm), (log, sla.logm)]
)
def test_frechet_action(properties, function, reference):
    a = np.diag([1.0, 1.0, 2.0])
    if not properties:
        a[0, 1], a[0, 2], a[1, 2] = 0.6, -0.3, 0.4
    e = np.array(((0.1, 0.2, -0.3), (0.2, -0.1, 0.1), (-0.3, 0.1, 0.4)))
    b = np.array([0.2, 0.7, 0.8])
    db = np.array([-0.1, 0.4, 0.1])
    cotangent = np.array([0.6, -0.8, 0.3])

    def action(x, rhs):
        return compute(stx.apply(function(stx.dense(x, *properties)), rhs)).value

    a, e, b, db = map(jnp.asarray, (a, e, b, db))
    primal, direction = jax.jit(lambda x, y: jax.jvp(action, (x, y), (e, db)))(a, b)
    check_answer(compute(stx.apply(function(stx.dense(a, *properties)), b)), reference(a) @ b)
    np.testing.assert_allclose(primal, reference(a) @ b, atol=2e-10)
    h = 1e-5
    difference = reference(a + h * e) @ (b + h * db) - reference(a - h * e) @ (b - h * db)
    np.testing.assert_allclose(direction, difference / (2 * h), atol=3e-8)
    ga, gb = jax.grad(lambda x, y: jnp.vdot(cotangent, action(x, y)), (0, 1))(a, b)
    np.testing.assert_allclose(np.sum(ga * e) + gb @ db, cotangent @ direction, atol=2e-9)
    outside = e.at[1, 2].set(0.7)
    direction = jax.jvp(action, (a, b), (outside, db))[1]
    np.testing.assert_allclose(np.sum(ga * outside) + gb @ db, cotangent @ direction, atol=2e-9)


@pytest.mark.usefixtures("double_precision")
@pytest.mark.parametrize("node,gap", [(1e12, 100.0), (1e8, 2.0), (1e12, np.spacing(1e12))])
def test_sine_frechet_for_large_nodes(node, gap):
    a = jnp.diag(jnp.array([node, node + gap]))
    direction = jnp.array([[0.0, 1.0], [1.0, 0.0]])
    x = jnp.array([0.0, 1.0])

    def action(matrix):
        return stx.compute(stx.sin(stx.dense(matrix, stx.hermitian)) @ x)

    if gap < 1:
        # At adjacent floats, expand sin(node + gap) with the angle addition formula.
        expected = (np.cos(node) * np.sin(gap) - 2 * np.sin(node) * np.sin(gap / 2) ** 2) / gap
    else:
        expected = (np.sin(node + gap) - np.sin(node)) / gap
    tangent = jax.jvp(action, (a,), (direction,))[1][0]
    pullback = jnp.sum(jax.grad(lambda matrix: action(matrix)[0])(a) * direction)
    np.testing.assert_allclose([tangent, pullback], [expected, expected], atol=0, rtol=1e-13)


@pytest.mark.slow
@pytest.mark.usefixtures("double_precision")
@pytest.mark.parametrize(
    "function,reference",
    [
        (exp, np.exp),
        (log, np.log),
        (sqrt, np.sqrt),
        (mf.inv_sqrt, lambda x: 1 / np.sqrt(x)),
        (mf.cos, np.cos),
        (mf.tanh, np.tanh),
    ],
)
def test_slq_traces(function, reference):
    # Two eigenvalues give exact Gauss quadrature for each probe at two steps.
    n = 28
    v = np.ones(n) / np.sqrt(n)
    a = np.eye(n) + 0.2 * np.outer(v, v)
    target = (n - 1) * reference(1.0) + reference(1.2)
    f = function(stx.dense(a, stx.positive_definite))
    query = stx.trace(f, method=stx.SLQ(64, steps=2), key=jax.random.key(40))
    plan = stx.plan(query, rules=RULES, limits=stx.Limits(form=0))
    out = jax.jit(lambda: plan(query, return_result=True))()
    assert out.ok and out.diagnostics.standard_error > 0
    np.testing.assert_array_equal(
        out.value, jax.jit(lambda: plan(query, return_result=True))().value
    )
    np.testing.assert_allclose(out.value, target, atol=4 * out.diagnostics.standard_error)
    assert "trace_function_slq" in plan.explain() and "form_matrix" not in plan.explain()


POSITIVE_LOG = mf.scalar_function(
    "positive_log",
    kernels.log,
    derivative=lambda x: 1 / x,
    domain=lambda x: (kernels.real(x) > 0) & kernels.eq(kernels.imag(x), 0),
)


@pytest.mark.usefixtures("double_precision")
@pytest.mark.parametrize("false_promise", [False, True])
def test_slq_rejects_ritz_nodes_outside_the_declared_domain(false_promise):
    property_ = stx.positive_definite if false_promise else stx.hermitian
    function = log if false_promise else POSITIVE_LOG
    a = stx.diag(np.array([-1.0, 2.0]), property_)
    query = stx.trace(function(a), method=stx.SLQ(3, steps=2), key=jax.random.key(0))
    answer = compute(query, limits=stx.Limits(form=0))
    expected = stx.Status.VIOLATED if false_promise else stx.Status.UNRESOLVED
    assert answer.status == expected and np.isnan(answer.value)


@pytest.mark.slow
@pytest.mark.usefixtures("double_precision")
@pytest.mark.parametrize("kind", ["banded", "sparse", "kron"])
def test_lanczos_action_and_nonconvergence(kind):
    n = 90
    main = np.full(n, 1.3)
    off = np.full(n - 1, 0.3)
    matrix = np.diag(main) + np.diag(off, 1) + np.diag(off, -1)
    if kind == "banded":
        a = stx.banded((main, off, off), (0, 1, -1), stx.hermitian)
    elif kind == "sparse":
        rows, cols = np.nonzero(matrix)
        a = stx.sparse(matrix[rows, cols], rows, cols, matrix.shape, stx.hermitian)
    else:
        factor = np.array(((1.2, 0.2), (0.2, 1.1)))
        a = stx.kron(
            stx.dense(factor, stx.positive_definite),
            stx.banded((main, off, off), (0, 1, -1), stx.positive_definite),
        )
        matrix = np.kron(factor, matrix)
    b = np.cos(np.arange(matrix.shape[0], dtype=float))
    f = exp(a)
    query = stx.apply(f, b, method=mf.LanczosFunction(steps=12, rtol=1e-9))
    plan = stx.plan(query, rules=RULES, limits=stx.Limits(form=0))
    assert query.method.describe() in plan.explain()
    answer = jax.jit(lambda: plan(query, return_result=True))()
    check_answer(answer, sla.expm(matrix) @ b, atol=1e-8)
    assert 0 < answer.diagnostics.iterations <= 12
    assert "form_matrix" not in plan.explain()
    short = compute(stx.apply(f, b, method=mf.LanczosFunction(steps=1)), limits=stx.Limits(form=0))
    assert np.all(short.status == stx.Status.NOT_CONVERGED) and np.isnan(short.value).all()


@pytest.mark.slow
@pytest.mark.usefixtures("double_precision")
@pytest.mark.parametrize("properties", [(), (stx.hermitian,)])
def test_frechet_trace_diagonal_and_quad(properties):
    a = np.diag([1.0, 1.0, 2.0])
    if not properties:
        a[0, 1], a[0, 2], a[1, 2] = 0.6, -0.3, 0.4
    e = jnp.asarray(((0.1, 0.2, -0.3), (0.2, -0.1, 0.1), (-0.3, 0.1, 0.4)))
    b = jnp.asarray([0.2, 0.7, 0.8])
    db = jnp.asarray([-0.1, 0.4, 0.1])

    def quantities(x, rhs):
        f = mf.cos(stx.dense(x, *properties))
        trace, diagonal, quad = compute((stx.trace(f), stx.diagonal(f, -1), stx.quad(f, rhs)))
        return jnp.concatenate((trace.value[None], diagonal.value, quad.value[None]))

    def reference(x, rhs):
        f = sla.cosm(x)
        return np.hstack((np.trace(f), np.diag(f, -1), rhs @ f @ rhs))

    a = jnp.asarray(a)
    _, direction = jax.jvp(quantities, (a, b), (e, db))
    h = 1e-5
    expected = (reference(a + h * e, b + h * db) - reference(a - h * e, b - h * db)) / (2 * h)
    np.testing.assert_allclose(direction, expected, atol=1e-8)
    cotangent = jnp.asarray([0.2, -0.6, 0.7, -0.4])
    ga, gb = jax.grad(lambda x, y: cotangent @ quantities(x, y), (0, 1))(a, b)
    np.testing.assert_allclose(np.sum(ga * e) + gb @ db, cotangent @ direction, atol=2e-9)


@pytest.mark.usefixtures("double_precision")
@pytest.mark.parametrize("false_promise", [False, True])
def test_lanczos_column_statuses_and_zero_start(false_promise):
    property_ = stx.positive_definite if false_promise else stx.hermitian
    function = log if false_promise else POSITIVE_LOG
    a = stx.diag(np.array([-1.0, 2.0]), property_)
    starts = np.eye(2)
    starts = np.column_stack((starts, np.zeros(2)))
    query = stx.apply(function(a), starts, method=mf.LanczosFunction(steps=2))
    result = compute(query, limits=stx.Limits(form=0))
    if false_promise:
        # The stored diagonal disproves a property of the entire operator, even
        # for columns whose Krylov spaces avoid its negative eigenvalue.
        np.testing.assert_array_equal(result.status, [stx.Status.VIOLATED] * 3)
        assert np.isnan(result.value).all()
        return
    np.testing.assert_array_equal(
        result.status, [stx.Status.UNRESOLVED, stx.Status.OK, stx.Status.OK]
    )
    assert np.isnan(result.value[:, 0]).all()
    np.testing.assert_array_equal(result.value[:, 2], 0)
    np.testing.assert_allclose(result.value[:, 1], np.array([0.0, np.log(2.0)]))


@pytest.mark.usefixtures("double_precision")
def test_torch_cpu():
    torch = pytest.importorskip("torch")
    a = triangular((1.0, 1.0, 2.0))
    b = np.array([0.2, -1.3, 0.7])
    arrays = tuple(torch.from_numpy(x).requires_grad_() for x in (a, b))
    matrix, rhs = arrays
    value = compute(stx.apply(mf.sin(stx.dense(matrix)), rhs))
    check_answer(replace_for_numpy(value), sla.sinm(a) @ b)
    ga, gb = torch.autograd.grad(value.value.sum(), arrays)
    np.testing.assert_allclose(gb, sla.sinm(a).T @ np.ones(3), atol=1e-10)
    assert bool(torch.isfinite(ga).all())
    symmetric = torch.from_numpy(np.diag([0.5, 1.0, 1.5]))
    f = mf.cos(stx.dense(symmetric, stx.hermitian))
    answer = compute(
        stx.apply(f, rhs.detach(), method=mf.LanczosFunction(steps=3)),
        limits=stx.Limits(form=0),
    )
    check_answer(answer, np.cos(np.diag(symmetric.numpy())) * b)
    query = stx.trace(f, method=stx.SLQ(4, steps=3), key=torch.tensor(7, dtype=torch.int64))
    answer = compute(query, limits=stx.Limits(form=0))
    check_answer(answer, np.sum(np.cos(np.diag(symmetric.numpy()))))


def replace_for_numpy(answer):
    from dataclasses import replace

    return replace(answer, value=answer.value.detach().numpy())


@pytest.mark.usefixtures("double_precision")
# Full composition sweep; individual families and AD have default representatives.
@pytest.mark.slow
def test_cross_lane_composition_and_diagnostics():
    rng = np.random.default_rng(137)
    n = 10
    basis, _ = np.linalg.qr(rng.standard_normal((n, n)))
    eigs = np.linspace(1.0, 5.0, n)
    matrix = jnp.asarray((basis * eigs) @ basis.T)
    rhs = jnp.asarray(rng.standard_normal(n))
    key = jax.random.key(9)

    # 1. LanczosFunction exposes error_indicator on public Diagnostics (#31)
    k_op = stx.dense(matrix, stx.positive_definite)
    lanczos_res = stx.compute(
        stx.apply(stx.log(k_op), rhs, method=stx.LanczosFunction(steps=10, rtol=1e-7)),
        limits=stx.Limits(form=0),
        return_result=True,
    )
    assert lanczos_res.ok
    assert np.isfinite(float(lanczos_res.diagnostics.error_indicator))

    # 2. Eigenpairs with LOBPCG + PivotedCholesky (#30 x #37) and adaptive_nystrom (#30 x #38)
    for pre in (
        stx.PivotedCholesky(rank=5),
        stx.adaptive_nystrom(k_op, max_rank=5, key=key),
    ):
        ep = stx.compute(
            stx.eigenpairs(
                k_op,
                k=2,
                which="smallest",
                method=stx.LOBPCG(rtol=1e-7, preconditioner=pre),
                key=key,
            ),
            limits=stx.Limits(form=0),
            return_result=True,
        )
        assert ep.ok
        np.testing.assert_allclose(ep.value[0], eigs[:2], rtol=1e-5)

    # 3. Simultaneous AD of diagonal(exp(A)) (#31) and diagonal(inv(T), GraphProbing) (#38)
    diag_entries = jnp.linspace(2.5, 4.5, 5)
    off_entries = jnp.full((4,), -0.4)
    rows = np.concatenate([np.arange(5), np.arange(4), np.arange(1, 5)])
    cols = np.concatenate([np.arange(5), np.arange(1, 5), np.arange(4)])
    probing = stx.GraphProbing(rows, cols, distance=2)

    def combined(d, o):
        tri = stx.banded((o, d, o), (-1, 0, 1), stx.positive_definite)
        dense_small = stx.dense(jnp.diag(d[:3]) + 0.1 * jnp.ones((3, 3)), stx.hermitian)
        d1, d2 = stx.compute(
            (stx.diagonal(stx.exp(dense_small)), stx.diagonal(stx.inv(tri), method=probing)),
            limits=stx.Limits(form=9),
        )
        return jnp.sum(d1) + jnp.sum(d2)

    val, tangent = jax.jvp(combined, (diag_entries, off_entries), (jnp.ones(5), jnp.ones(4)))
    gd, go = jax.grad(combined, (0, 1))(diag_entries, off_entries)
    assert np.isfinite(float(val))
    np.testing.assert_allclose(float(tangent), float(jnp.sum(gd) + jnp.sum(go)), rtol=1e-10)


PACKAGE = "structax.functions"

MATRIX_MODULES = (
    "_common",
    "scalar",
    "exact",
    "taylor",
    "chebyshev",
    "schur_parlett",
    "krylov",
    "derivatives",
)


def test_direct_exports_and_rule_identity():
    assert cos is mf.cos is functions.cos is stx.cos
    assert eigenpairs is spectral.eigenpairs is functions.eigenpairs is stx.eigenpairs
    assert singular_triplets is functions.singular_triplets is stx.singular_triplets
    assert cos.__module__ == f"{PACKAGE}.matrix_functions.scalar"
    assert spectral.Eigenpairs.__module__ == f"{PACKAGE}.spectral.queries"
    assert mf.LanczosFunction.__module__ == "structax.methods"
    assert set(mf.rules) <= set(functions.rules)
    assert set(spectral.rules) <= set(functions.rules)
    assert len(mf.rules) == 70
    assert len(spectral.rules) == 27
    assert len(functions.rules) == 110
    for rule in functions.rules:
        assert sum(candidate is rule for candidate in stx.rules.default_rules) == 1
    for name in functions.__all__:
        assert getattr(functions, name) is not None
    for name in MATRIX_MODULES:
        module = importlib.import_module(f"{PACKAGE}.matrix_functions.{name}")
        assert module.__name__ == f"{PACKAGE}.matrix_functions.{name}"


@pytest.mark.slow
@pytest.mark.parametrize(
    "module",
    ("spectral", "matrix_functions", *(f"matrix_functions.{name}" for name in MATRIX_MODULES)),
)
def test_cold_direct_imports(module):
    script = f"""
import importlib
module = importlib.import_module("{PACKAGE}.{module}")
from structax.functions import rules
from structax.rules import default_rules
assert importlib.import_module(module.__name__) is module
assert len(rules) == 110
assert all(sum(candidate is rule for candidate in default_rules) == 1 for rule in rules)
"""
    result = subprocess.run([sys.executable, "-c", script], capture_output=True, text=True)
    assert result.returncode == 0, result.stderr


def test_direct_hermitian_matrix_function_and_eigenpairs():
    matrix = np.array([[2.0, 0.4, 0.0], [0.4, 3.0, 0.2], [0.0, 0.2, 4.0]])
    expected_values, expected_vectors = np.linalg.eigh(matrix)
    expected_function = (expected_vectors / np.sqrt(expected_values)) @ expected_vectors.T
    with use_backend("numpy"):
        operator = stx.dense(matrix, stx.positive_definite)
        actual = stx.compute(stx.matrix(inv_sqrt(operator)), return_result=True).unwrap()
        values, vectors = stx.compute(eigenpairs(operator), return_result=True).unwrap()
    np.testing.assert_allclose(actual, expected_function, atol=1e-13)
    np.testing.assert_allclose(values, expected_values, atol=1e-13)
    np.testing.assert_allclose(matrix @ vectors, vectors * values, atol=1e-13)
    np.testing.assert_allclose(vectors.T @ vectors, np.eye(3), atol=1e-13)


def test_direct_matrix_function_schur_parlett():
    nilpotent = np.array([[0.0, 0.7, -0.2], [0.0, 0.0, 0.5], [0.0, 0.0, 0.0]])
    matrix = 0.3 * np.eye(3) + nilpotent
    expected = (
        np.cos(0.3) * np.eye(3)
        - np.sin(0.3) * nilpotent
        - np.cos(0.3) / 2 * (nilpotent @ nilpotent)
    )
    with use_backend("numpy"):
        query = stx.matrix(cos(stx.dense(matrix)))
        plan = stx.plan(query)
        assert "matrix_function_schur" in plan.explain()
        np.testing.assert_allclose(plan(query, return_result=True).unwrap(), expected, atol=1e-13)


EXPECTED_RULES = (
    ("power_kronecker", "Structax.SpectralDeriv.power_kronecker"),
    ("power_kronecker_pullback", "Structax.SpectralDeriv.power_kronecker"),
    ("power_kronecker_tangent", "Structax.SpectralDeriv.power_kronecker"),
    ("sparse_logdet_pullback", "Structax.Derivatives.logdet"),
    ("sparse_logdet_tangent", "Structax.Derivatives.logdet"),
    ("sparse_logabsdet_pullback", "Structax.Derivatives.slogdet"),
    ("sparse_logabsdet_tangent", "Structax.Derivatives.slogdet"),
    ("sparse_slogdet_pullback", "Structax.Derivatives.slogdet"),
    ("sparse_slogdet_tangent", "Structax.Derivatives.slogdet"),
    ("shared_chebyshev", "Structax.SpectralExtra.chebyshev"),
    ("read_chebyshev", "Structax.SpectralExtra.chebyshev"),
    ("chebyshev_tangent", "Structax.SpectralExtra.chebyshev"),
    ("chebyshev_pullback", "Structax.SpectralExtra.chebyshev"),
    ("apply_taylor_exp", "Structax.SpectralExtra.exp_action"),
    ("augmented_phi_action", "Structax.SpectralExtra.phi_power"),
    ("scalar_function_of_eigen", "Structax.Functions.of_eigen"),
    ("matrix_function_eigen", "Structax.Functions.of_eigen"),
    ("normal_schur_eigen", "Structax.Functions.normal_schur"),
    ("matrix_function_schur", "Structax.Functions.schur_parlett"),
    ("apply_function_variation", "Structax.Functions.frechet_horner"),
    ("matrix_function_pullback", "Structax.Derivatives.function"),
    ("matrix_function_tangent", "Structax.Derivatives.function"),
    ("matrix_function_trace_tangent", "Structax.Functions.frechet_block"),
    ("matrix_function_trace_pullback", "Structax.Functions.frechet_block"),
    ("matrix_function_diagonal_tangent", "Structax.Functions.frechet_block"),
    ("matrix_function_diagonal_pullback", "Structax.Functions.frechet_block"),
    ("matrix_function_quad_tangent", "Structax.Functions.frechet_block"),
    ("matrix_function_quad_pullback", "Structax.Functions.frechet_block"),
    ("lanczos_hermitian_domain", "Structax.Functions.lanczos_hermitian_domain"),
    ("lanczos_positive_domain", "Structax.Functions.lanczos_positive_domain"),
    ("lanczos_nonnegative_domain", "Structax.Functions.lanczos_nonnegative_domain"),
    ("lanczos_nonzero_domain", "Structax.Functions.lanczos_nonzero_domain"),
    ("trace_function_slq", "Structax.Functions.slq_trace"),
    ("apply_function_lanczos", "Structax.Functions.lanczos_action"),
)

EXPORT_MODULES = {
    "cos": "scalar",
    "cosh": "scalar",
    "sin": "scalar",
    "sinh": "scalar",
    "tanh": "scalar",
    "inv_sqrt": "scalar",
    "scalar_function": "scalar",
    "chebyshev_poly": "chebyshev",
    "chebyshev_polys": "chebyshev",
    "ChebyshevPolynomial": "chebyshev",
    "phi_action": "taylor",
    "PhiAction": "taylor",
    "TaylorExp": "taylor",
    "taylor_exp_action": "taylor",
    "LanczosFunction": "krylov",
    "matrix_function_pullback": "derivatives",
    "matrix_function_tangent": "derivatives",
}

SHARED_OPERATIONS = (
    "atomic_blocks",
    "cluster_labels",
    "function_result",
    "hermite",
    "parlett",
    "polynomial_action",
    "reorder",
    "spectrum",
)


def test_matrix_function_rules_preserved():
    assert isinstance(mf.rules, tuple)
    assert set(EXPECTED_RULES) <= {(rule.name, rule.proof) for rule in mf.rules}
    for rule in mf.rules:
        assert sum(candidate is rule for candidate in default_rules) == 1


@pytest.mark.parametrize("name,module", EXPORT_MODULES.items())
def test_public_exports_preserved(name, module):
    defining_module = importlib.import_module(f"structax.functions.matrix_functions.{module}")
    assert name in mf.__all__
    assert getattr(mf, name) is getattr(defining_module, name)
    if hasattr(stx, name):
        assert getattr(stx, name) is getattr(mf, name)


@pytest.mark.parametrize("name", SHARED_OPERATIONS)
def test_schur_operations_are_documented_typed_public_apis(name):
    operation = getattr(schur_parlett, name)
    assert getattr(mf, name) is operation
    assert operation.__module__ == schur_parlett.__name__
    assert inspect.getdoc(operation)
    signature = inspect.signature(operation)
    assert signature.return_annotation is not inspect.Signature.empty
    assert all(p.annotation is not inspect.Parameter.empty for p in signature.parameters.values())


@pytest.mark.slow
@pytest.mark.parametrize("module", ("scalar", "schur_parlett", "derivatives", "krylov", "taylor"))
def test_cold_submodule_import_preserves_registry(module):
    script = f"""
import importlib
first = importlib.import_module("structax.functions.matrix_functions.{module}")
from structax.functions import matrix_functions
from structax.rules import default_rules
assert len(matrix_functions.rules) == 70
assert all(rule in default_rules.rules for rule in matrix_functions.rules)
assert importlib.import_module(first.__name__) is first
"""
    result = subprocess.run([sys.executable, "-c", script], capture_output=True, text=True)
    assert result.returncode == 0, result.stderr


def test_function_chain_returns_base_and_inner_to_outer_functions():
    base = stx.dense(np.eye(2))
    expression = mf.cos(stx.exp(base))
    operand, functions = function_chain(expression)
    assert operand is base
    assert functions == (expression.operand.function, mf.cos)
    for function in functions:
        operand = function(operand)
    assert same(operand, expression)
    assert function_chain(base) == (base, ())


@pytest.mark.usefixtures("double_precision")
@pytest.mark.parametrize(
    *representative_cases(
        ("spectrum", [(0.6, 1.4, 2.7), (1.0, 1.00000001, 1.0), (1.0, 3.0, 1.0)]),
        ("function,reference", REFERENCES),
    )
)
def test_schur_parlett_smoke(spectrum, function, reference):
    test_schur_parlett(spectrum, function, reference)


@pytest.mark.usefixtures("double_precision")
@pytest.mark.parametrize(
    *representative_cases(
        ("function,reference", [(exp, sla.expm), (mf.cos, sla.cosm), (log, sla.logm)]),
        ("properties", [(), (stx.hermitian,)]),
    )
)
def test_frechet_action_smoke(properties, function, reference):
    test_frechet_action(properties, function, reference)


@pytest.mark.usefixtures("double_precision")
@pytest.mark.parametrize(
    *representative_cases(
        ("properties", [(), (stx.hermitian,)]), ("function", [log, sqrt, mf.inv_sqrt])
    )
)
def test_invalid_domain_smoke(function, properties):
    test_invalid_domain(function, properties)


@pytest.mark.usefixtures("double_precision")
@pytest.mark.parametrize(
    *representative_cases(
        (
            "function,reference",
            [
                (exp, np.exp),
                (log, np.log),
                (sqrt, np.sqrt),
                (mf.inv_sqrt, lambda x: 1 / np.sqrt(x)),
                (mf.cos, np.cos),
                (mf.tanh, np.tanh),
            ],
        )
    )
)
def test_slq_traces_smoke(function, reference):
    test_slq_traces(function, reference)


@pytest.mark.usefixtures("double_precision")
@pytest.mark.parametrize(*representative_cases(("kind", ["banded", "sparse", "kron"])))
def test_lanczos_action_and_nonconvergence_smoke(kind):
    test_lanczos_action_and_nonconvergence(kind)


@pytest.mark.usefixtures("double_precision")
@pytest.mark.parametrize(*representative_cases(("properties", [(), (stx.hermitian,)])))
def test_frechet_trace_diagonal_and_quad_smoke(properties):
    test_frechet_trace_diagonal_and_quad(properties)


@pytest.mark.parametrize(
    *representative_cases(
        (
            "module",
            (
                "spectral",
                "matrix_functions",
                *(f"matrix_functions.{name}" for name in MATRIX_MODULES),
            ),
        )
    )
)
def test_cold_direct_imports_smoke(module):
    test_cold_direct_imports(module)


@pytest.mark.parametrize(
    *representative_cases(
        ("module", ("scalar", "schur_parlett", "derivatives", "krylov", "taylor"))
    )
)
def test_cold_submodule_import_preserves_registry_smoke(module):
    test_cold_submodule_import_preserves_registry(module)


@pytest.mark.parametrize("dtype", ("float32", "complex64"))
@pytest.mark.parametrize("columns", (False, True))
def test_phi_action_eager_torch_rhs(dtype, columns):
    torch = pytest.importorskip("torch")
    with use_backend("torch"):
        diagonal = np.array([0.2, -0.4, 0.7], dtype=dtype)
        if dtype == "complex64":
            diagonal += 0.1j
        b0 = np.arange(1, 4, dtype=np.float32).astype(dtype)
        b1 = b0[::-1].copy() / 3
        if columns:
            b0 = np.stack((b0, 2 * b0), axis=1)
            b1 = np.stack((b1, -b1), axis=1)
        query = stx.phi_action(
            stx.diag(torch.as_tensor(diagonal)),
            torch.as_tensor(b0),
            torch.as_tensor(b1),
            method=stx.TaylorExp(rtol=1e-6),
        )
        answer = stx.compute(query, return_result=True)
        assert answer.ok, answer
        values = answer.value.detach().cpu().numpy()
        assert values.dtype == np.dtype(dtype)
        diagonal = diagonal[:, None] if columns else diagonal
        expected = np.exp(diagonal) * b0 + (np.expm1(diagonal) / diagonal) * b1
        np.testing.assert_allclose(values, expected, rtol=2e-5, atol=2e-6)
