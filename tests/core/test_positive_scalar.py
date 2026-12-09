"""Checked scalar promises preserve structure, backend derivatives and low-rank plans."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import structax as stx
from structax import kernels as k
from structax.operators import PositiveScalar, Sum, positive, same
from structax.operators.positive_scalars import checked_positive
from structax.planner.structure import bind_inputs, separate_inputs
from structax.rules.core import infer

jax.config.update("jax_enable_x64", True)


@pytest.fixture(params=["numpy", "jax", "torch"])
def backend(request):
    name = request.param
    if name == "torch":
        torch = pytest.importorskip("torch")

        def convert(value):
            return torch.as_tensor(np.asarray(value).copy())
    else:
        convert = np.asarray if name == "numpy" else jnp.asarray
    with stx.use_backend(name):
        yield name, convert


def array(value):
    return value.detach().cpu().numpy() if hasattr(value, "detach") else np.asarray(value)


U = np.array([[0.2, 0.4], [-0.1, 0.3], [0.5, -0.2], [0.1, 0.6], [-0.3, 0.1]])

B = np.array([0.4, -0.2, 0.8, 0.1, -0.4])

D = np.linspace(0.8, 1.2, 5)


def operator(convert, s=1.3, eps=0.7, *, diagonal=False):
    base = stx.diag(convert(D), stx.positive_definite) if diagonal else stx.identity(5)
    return positive(convert(s)) * stx.low_rank(convert(U)) + positive(convert(eps)) * base


def query_for(a, b, kind):
    if kind == "solve":
        return stx.solve(a, b)
    if kind == "logdet":
        return stx.logdet(a)
    if kind == "quad":
        return stx.quad(stx.inv(a), b)
    return stx.root(a, method=stx.QRCholesky() if kind == "qr" else None)


@pytest.mark.parametrize("value", [0, -1, -0.5, float("nan"), float("inf"), -float("inf")])
def test_invalid_literals(value):
    with pytest.raises(ValueError, match="positive"):
        positive(value)


@pytest.mark.parametrize("value", [True, False, 1j, 2 + 0j, "2", None])
def test_invalid_scalar_types(value):
    with pytest.raises(TypeError):
        positive(value)


def test_array_metadata_validation(backend):
    _, convert = backend
    for value in (convert(True), convert(2 + 0j)):
        with pytest.raises(TypeError):
            positive(value)
    with pytest.raises(ValueError, match="scalar"):
        positive(convert([1.0]))
    for value in (0.0, -1.0, np.nan, np.inf):
        promised = positive(convert(value))
        assert np.isnan(array(checked_positive(promised)))


def test_arithmetic_closure_and_arrays(backend):
    _, convert = backend
    p, q = positive(convert(2.0)), positive(convert(3.0))
    for actual, expected in (
        (p * q, 6),
        (p + q, 5),
        (p / q, 2 / 3),
        (1 / p, 0.5),
        (4 / p, 2),
        (p * 4, 8),
        (4 * p, 8),
        (p / 4, 0.5),
        (p**-1.5, 2**-1.5),
        (p**0, 1),
    ):
        assert isinstance(actual, PositiveScalar)
        np.testing.assert_allclose(array(checked_positive(actual)), expected, rtol=2e-15)
    for actual, expected in (
        (-p, -2),
        (-1 * p, -2),
        (p * -1, -2),
        (p - q, -1),
        (1 - p, -1),
        (p - 1, 1),
    ):
        assert not isinstance(actual, PositiveScalar)
        np.testing.assert_allclose(array(actual), expected)
    mask = convert([0.0, 1.0, 0.0, 2.0])
    for actual in (mask / p, p * mask / 4, mask * p / 4):
        np.testing.assert_allclose(array(actual), [0, 0.5, 0, 1])
    result = stx.compute(
        stx.diagonal(stx.diag(mask / p)), limits=stx.Limits(form=0), return_result=True
    )
    assert result.ok
    np.testing.assert_allclose(array(result.value), [0, 0.5, 0, 1])
    assert positive(p) is p and p.conjugate() is p


def test_weight_normal_form_and_structure(backend):
    _, convert = backend
    value = convert(2.0)
    p, a = positive(value), stx.identity(5)
    for scaled in (p * a, a * p, a / p, (p * a) * positive(convert(3.0)), (p * a).H):
        assert isinstance(scaled, Sum)
        assert isinstance(scaled.weights[0], PositiveScalar)
    assert same(p * a, positive(value) * a)
    assert not same(p * a, value * a)
    promised, values = separate_inputs(p * a)
    untagged, _ = separate_inputs(value * a)
    changed, _ = separate_inputs(positive(convert(7.0)) * a)
    assert promised != untagged
    assert len({promised, untagged}) == 2
    assert promised == changed and hash(promised) == hash(changed)
    restored = bind_inputs(promised, values)
    assert isinstance(restored.weights[0], PositiveScalar)
    assert restored.weights[0].value is value
    np.testing.assert_allclose(array(restored.matvec(convert(B))), 2 * B)


@pytest.mark.parametrize("kind", ["solve", "logdet", "quad", "qr", "root"])
@pytest.mark.parametrize("diagonal", [False, True])
def test_lowrank_queries_and_invalid_promises(backend, kind, diagonal):
    _, convert = backend
    a = operator(convert, diagonal=diagonal)
    assert {stx.positive_definite, stx.positive_semidefinite, stx.hermitian} <= infer(
        a, stx.rules.default_rules
    )
    query = query_for(a, convert(B), kind)
    plan = stx.plan(query, limits=stx.Limits(form=25 if kind in ("root", "qr") else 4))
    result = plan(query, return_result=True)
    assert result.ok, plan.explain()
    reference = 1.3 * U @ U.T + 0.7 * (np.diag(D) if diagonal else np.eye(5))
    if kind in ("root", "qr"):
        expected = np.linalg.cholesky(reference)
        assert "qr_lowrank_root" in plan.explain()
        assert not any(ins.op == "cholesky" for ins in plan._program.body)
        # The square output is unavoidable, but no updated 5 x 5 Gram matrix is formed.
        qr_index = next(i for i, ins in enumerate(plan._program.body) if ins.op == "qr")
        assert not any(
            ins.op == "matmul" and ins.outputs[0].shape == (5, 5)
            for ins in plan._program.body[:qr_index]
        )
    elif kind == "solve":
        expected = np.linalg.solve(reference, B)
        assert "woodbury" in plan.explain()
    elif kind == "quad":
        expected = B @ np.linalg.solve(reference, B)
    else:
        expected = np.linalg.slogdet(reference)[1]
    np.testing.assert_allclose(array(result.value), expected, rtol=5e-14, atol=5e-14)
    for bad in (0.0, -0.1, np.nan, np.inf, -np.inf):
        for s, eps in ((bad, 0.7), (1.3, bad)):
            bad_query = query_for(operator(convert, s, eps, diagonal=diagonal), convert(B), kind)
            failed = plan(bad_query, return_result=True)
            assert failed.status == stx.Status.VIOLATED, (kind, s, eps, failed)
            assert np.isnan(array(failed.value)).all()


def test_sum_direct_evaluation_guards(backend):
    _, convert = backend
    for bad in (0.0, -1.0, np.nan, np.inf):
        a = operator(convert, bad)
        assert np.isnan(array(a.matvec(convert(B)))).all()
        assert np.isnan(array(a.norm_bound())).all()
    # The public operand protocol must keep checks in plans as well as eager kernels.
    np.testing.assert_allclose(array(k.log(positive(convert(2.0)))), np.log(2))


def test_jax_transformations_and_static_inference():
    def scalar(p):
        return checked_positive(p)

    p = positive(jnp.asarray(2.0))
    assert isinstance(jax.jit(lambda p: p * p)(p), PositiveScalar)
    np.testing.assert_allclose(jax.grad(scalar)(p).value, 1)
    batched = jax.vmap(positive)(jnp.array([1.0, 2.0, 3.0]))
    np.testing.assert_allclose(batched.value, [1, 2, 3])
    np.testing.assert_allclose(jax.vmap(scalar)(batched), [1, 2, 3])

    @jax.jit
    def run(s, eps):
        a = positive(s) * stx.low_rank(jnp.asarray(U)) + positive(eps) * stx.identity(5)
        assert stx.positive_definite in infer(a, stx.rules.default_rules)
        return stx.compute(stx.logdet(a), limits=stx.Limits(form=4), return_result=True)

    assert run(jnp.asarray(1.3), jnp.asarray(0.7)).ok
    for bad in (0.0, -1.0, np.nan, np.inf):
        failed = run(jnp.asarray(bad), jnp.asarray(0.7))
        assert failed.status == stx.Status.VIOLATED and np.isnan(failed.value)


@pytest.mark.parametrize("kind", ["solve", "logdet", "quad", "qr", "root"])
def test_jax_derivatives(kind):
    def f(w):
        a = positive(w[0]) * stx.low_rank(jnp.asarray(U)) + positive(w[1]) * stx.identity(5)
        value = stx.compute(query_for(a, jnp.asarray(B), kind), limits=stx.Limits(form=25))
        return jnp.sum(value)

    def reference(w):
        a = w[0] * jnp.asarray(U @ U.T) + w[1] * jnp.eye(5)
        if kind in ("root", "qr"):
            return jnp.linalg.cholesky(a).sum()
        if kind == "logdet":
            return jnp.linalg.slogdet(a)[1]
        solved = jnp.linalg.solve(a, jnp.asarray(B))
        return solved.sum() if kind == "solve" else jnp.asarray(B) @ solved

    w, direction = jnp.array([1.3, 0.7]), jnp.array([-0.4, -0.7])
    np.testing.assert_allclose(jax.jit(f)(w), reference(w), rtol=2e-13, atol=2e-13)
    gradient = jax.grad(reference)(w)
    np.testing.assert_allclose(jax.jit(jax.grad(f))(w), gradient, rtol=2e-12, atol=2e-12)
    np.testing.assert_allclose(
        jax.jvp(f, (w,), (direction,))[1], gradient @ direction, rtol=2e-12, atol=2e-12
    )
    finite_difference = (reference(w + 1e-5 * direction) - reference(w - 1e-5 * direction)) / 2e-5
    np.testing.assert_allclose(gradient @ direction, finite_difference, rtol=1e-9, atol=1e-9)


@pytest.mark.parametrize("kind", ["solve", "logdet", "quad", "qr", "root"])
def test_torch_backward(kind):
    torch = pytest.importorskip("torch")

    u, b = torch.as_tensor(U), torch.as_tensor(B)
    w = torch.tensor([1.3, 0.7], dtype=torch.float64, requires_grad=True)
    with stx.use_backend("torch"):
        a = positive(w[0]) * stx.low_rank(u) + positive(w[1]) * stx.identity(5)
        value = stx.compute(query_for(a, b, kind), limits=stx.Limits(form=25)).sum()
        reference = w[0] * (u @ u.T) + w[1] * torch.eye(5, dtype=w.dtype)
        if kind in ("root", "qr"):
            expected = torch.linalg.cholesky(reference).sum()
        elif kind == "logdet":
            expected = torch.linalg.slogdet(reference)[1]
        else:
            solved = torch.linalg.solve(reference, b)
            expected = solved.sum() if kind == "solve" else b @ solved
        gradient = torch.autograd.grad(expected, w)[0]
        torch.testing.assert_close(value, expected, rtol=2e-13, atol=2e-13)
        value.backward()
        torch.testing.assert_close(w.grad, gradient, rtol=2e-12, atol=2e-12)


def test_invalid_arithmetic_cannot_restore_a_promise(backend):
    _, convert = backend
    bad = positive(convert(-2.0))
    for value in (bad * bad, bad / bad, bad**0, 1 / bad):
        assert np.isnan(array(checked_positive(value)))


def test_unweighted_diagonal_base(backend):
    _, convert = backend
    a = positive(convert(1.3)) * stx.low_rank(convert(U)) + stx.diag(
        convert(D), stx.positive_definite
    )
    result = stx.compute(stx.root(a), limits=stx.Limits(form=25), return_result=True)
    assert result.ok
    np.testing.assert_allclose(
        array(result.value), np.linalg.cholesky(1.3 * U @ U.T + np.diag(D)), rtol=3e-14, atol=3e-14
    )


@pytest.mark.parametrize("ridge", [False, True])
def test_lowrank_lstsq_column_status_is_independent(backend, ridge):
    _, convert = backend
    from structax.rules.lowrank import lstsq_ridge, lstsq_right_diagonal

    a = stx.dense(convert(U), stx.full_column_rank)
    scaling = np.array([0.7, 1.2])
    if ridge:
        a = stx.block([[a], [stx.diag(convert(scaling))]])
        reference = np.vstack((U, np.diag(scaling)))
        rule = lstsq_ridge
    else:
        a = a @ stx.diag(convert(scaling), stx.invertible)
        reference = U * scaling
        rule = lstsq_right_diagonal
    rhs = np.arange(reference.shape[0] * 2, dtype=float).reshape(-1, 2) / 10
    rhs[0, 0] = np.nan
    query = stx.lstsq(a, convert(rhs))
    plan = stx.plan(query, limits=stx.Limits(form=10))
    assert rule.batchable and rule.name in plan.explain()
    result = plan(query, return_result=True)
    assert array(result.status)[0] != stx.Status.OK
    assert array(result.status)[1] == stx.Status.OK
    assert np.isnan(array(result.value)[:, 0]).all()
    np.testing.assert_allclose(
        array(result.value)[:, 1],
        np.linalg.lstsq(reference, rhs[:, 1], rcond=None)[0],
        rtol=3e-13,
        atol=3e-13,
    )


def test_default_root_preserves_unpromised_update_signs(backend):
    _, convert = backend
    # An SPD sum need not have positive weights. Only promised signs choose QR.
    a = stx.assume(
        convert(-0.1) * stx.low_rank(convert(U)) + stx.identity(5), stx.positive_definite
    )
    result = stx.compute(stx.root(a), limits=stx.Limits(form=25), return_result=True)
    assert result.ok
    root = array(result.value)
    np.testing.assert_allclose(root @ root.T, np.eye(5) - 0.1 * U @ U.T, atol=3e-14)
