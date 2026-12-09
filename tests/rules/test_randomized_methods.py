import jax
import jax.numpy as jnp
import numpy as np
import pytest
from support.cases import representative_cases

import structax as stx
from structax.errors import Unsupported
from structax.methods import Nystrom, RandomizedSVD

jax.config.update("jax_enable_x64", True)

no_form = stx.Limits(form=0)


def linear(matrix, *properties):
    return stx.linear(
        lambda x, a: a @ x,
        matrix.shape,
        matrix.dtype,
        *properties,
        inputs=(matrix,),
    )


def spd():
    rng = np.random.default_rng(23)
    basis, _ = np.linalg.qr(rng.normal(size=(60, 60)))
    values = 0.1 + np.r_[np.geomspace(1000, 5, 12), np.geomspace(0.2, 0.001, 48)]
    return (basis * values) @ basis.T, rng.normal(size=60)


@pytest.mark.slow
@pytest.mark.parametrize("operator", [stx.dense, linear])
def test_nystrom_cg_converges_in_fewer_iterations(operator):
    matrix, rhs = spd()
    a = operator(matrix, stx.positive_definite)
    rtol = 1e-10

    def query(key):
        method = stx.CG(rtol=rtol, preconditioner=Nystrom(18, shift=0.1, key=key))
        return stx.solve(a, rhs, method=method)

    first = query(jax.random.key(3))
    plan = stx.plan(first, limits=no_form)
    assert "Nystrom, Frangella, Tropp and Udell" in plan.explain()
    answer = plan(first, return_result=True)
    repeated = plan(query(jax.random.key(3)), return_result=True)
    unpreconditioned = stx.compute(
        stx.solve(a, rhs, method=stx.CG(rtol=rtol, preconditioner=None)),
        limits=no_form,
        return_result=True,
    )

    assert answer.ok and unpreconditioned.ok
    assert np.linalg.norm(matrix @ answer.value - rhs) <= rtol * np.linalg.norm(rhs)
    assert answer.diagnostics.iterations < unpreconditioned.diagnostics.iterations
    np.testing.assert_array_equal(answer.value, repeated.value)
    np.testing.assert_array_equal(answer.diagnostics.iterations, repeated.diagnostics.iterations)


def test_nystrom_cg_jit_grad_and_vmap():
    matrix, rhs = map(jnp.asarray, spd())
    key = jax.random.key(3)
    eye = jnp.eye(matrix.shape[0])

    def solve(shift, key):
        a = linear(matrix + shift * eye, stx.positive_definite)
        method = stx.CG(rtol=1e-10, preconditioner=Nystrom(18, key=key))
        return jnp.sum(stx.compute(stx.solve(a, rhs, method=method), limits=no_form))

    def exact(shift):
        return jnp.sum(jnp.linalg.solve(matrix + shift * eye, rhs))

    value, derivative = jax.jit(jax.value_and_grad(solve))(0.0, key)
    np.testing.assert_allclose(value, exact(0.0), rtol=1e-9)
    np.testing.assert_allclose(derivative, jax.grad(exact)(0.0), rtol=1e-9)
    keys = jax.random.split(key, 2)
    np.testing.assert_allclose(jax.vmap(solve, in_axes=(None, 0))(0.0, keys), value, rtol=1e-9)


def test_nystrom_does_not_bypass_cg_residual_check():
    matrix, rhs = spd()
    a = linear(matrix, stx.positive_definite)
    preconditioner = Nystrom(18, shift=0.1, key=jax.random.key(3))
    method = stx.CG(rtol=1e-10, max_iterations=1, preconditioner=preconditioner)
    answer = stx.compute(stx.solve(a, rhs, method=method), limits=no_form, return_result=True)
    assert answer.status == stx.Status.NOT_CONVERGED
    assert np.isnan(answer.value).all()


def test_nystrom_reports_a_false_promise_seen_in_the_sketch():
    a = linear(-np.eye(10), stx.positive_definite)
    preconditioner = Nystrom(3, key=jax.random.key(2))
    query = stx.solve(a, np.ones(10), method=stx.CG(preconditioner=preconditioner))
    answer = stx.compute(query, limits=no_form, return_result=True)
    assert answer.status == stx.Status.VIOLATED
    assert np.isnan(answer.value).all()


@pytest.mark.slow
@pytest.mark.parametrize("storage", ["kron", "sparse"])
def test_nystrom_cg_uses_structured_actions(storage):
    entries = np.geomspace(1.0, 12.0, 6)
    factor = np.diag(entries) + 0.1 * np.eye(6, k=1) + 0.1 * np.eye(6, k=-1)
    matrix = np.kron(factor, factor)
    if storage == "kron":
        axis = stx.dense(factor, stx.positive_definite)
        a = stx.kron(axis, axis)
    else:
        rows, cols = matrix.nonzero()
        a = stx.sparse(matrix[rows, cols], rows, cols, matrix.shape, stx.positive_definite)
    rhs = np.linspace(-1, 1, len(matrix))
    method = stx.CG(rtol=1e-9, preconditioner=Nystrom(8, key=jax.random.key(2)))
    answer = stx.compute(stx.solve(a, rhs, method=method), limits=no_form, return_result=True)
    assert answer.ok
    assert np.linalg.norm(matrix @ answer.value - rhs) <= method.rtol * np.linalg.norm(rhs)


def test_nystrom_lobpcg_on_semidefinite_operator():
    entries = np.r_[np.geomspace(10.0, 1.0, 5), np.zeros(25)]
    a = linear(np.diag(entries), stx.positive_semidefinite)
    key, sketch_key = jax.random.split(jax.random.key(2))
    method = stx.LOBPCG(
        rtol=1e-8, max_iterations=60, preconditioner=Nystrom(8, shift=0.1, key=sketch_key)
    )
    query = stx.eigvals(a, k=2, method=method, key=key)
    plan = stx.plan(query, limits=no_form)
    assert "positive_semidefinite" in plan.explain()
    answer = plan(query, return_result=True)
    assert answer.ok
    np.testing.assert_allclose(answer.value, entries[:2], rtol=1e-8)


@pytest.mark.parametrize("rank", [0, -1, 2.5, True])
def test_nystrom_validates_rank(rank):
    with pytest.raises(ValueError, match="Nystrom rank must be a positive integer"):
        Nystrom(rank)


@pytest.mark.parametrize("shift", [0.0, -1.0, float("inf"), float("nan")])
def test_nystrom_validates_shift(shift):
    with pytest.raises(ValueError, match="Nystrom shift must be finite and positive"):
        Nystrom(2, shift=shift)


@pytest.mark.parametrize(
    "preconditioner,message",
    [
        (Nystrom(2), "pass key=.* to stx.Nystrom"),
        (Nystrom(4, key=jax.random.key(0)), "rank must be smaller than.*4"),
    ],
)
def test_nystrom_planning_errors(preconditioner, message):
    a = linear(np.eye(4), stx.positive_definite)
    query = stx.solve(a, np.ones(4), method=stx.CG(preconditioner=preconditioner))
    with pytest.raises(stx.PlanningError, match=message):
        stx.plan(query, limits=no_form)


def rectangular(complex_, shape):
    rng = np.random.default_rng(16)
    rank = 6

    def draw(shape):
        result = rng.normal(size=shape)
        return result + 1j * rng.normal(size=shape) if complex_ else result

    left, _ = np.linalg.qr(draw((shape[0], rank)))
    right, _ = np.linalg.qr(draw((shape[1], rank)))
    return (left * np.geomspace(30.0, 1.0, rank)) @ right.conj().T + 1e-3 * draw(shape)


@pytest.mark.slow
@pytest.mark.parametrize("complex_", [False, True])
@pytest.mark.parametrize(
    "storage,shape",
    [
        ("dense", (60, 40)),
        ("linear", (40, 60)),
        ("kron", (15, 10)),
        ("sparse", (40, 60)),
    ],
)
def test_randomized_svd_on_rectangular_operators(storage, shape, complex_):
    matrix = rectangular(complex_, shape)
    if storage == "kron":
        right = np.diag([2.0, 1.7, 0.3, 0.2])
        operator = stx.kron(stx.dense(matrix), stx.diag(right.diagonal()))
        matrix = np.kron(matrix, right)
    elif storage == "sparse":
        matrix[10:, :] = 0
        matrix[:, 17:] = 0
        rows, cols = matrix.nonzero()
        operator = stx.sparse(matrix[rows, cols], rows, cols, shape)
    elif storage == "linear":
        operator = linear(matrix)
    else:
        operator = stx.dense(matrix)
    method = RandomizedSVD(oversampling=4)

    def query(key):
        return stx.svdvals(operator, k=4, method=method, key=key)

    first = query(jax.random.key(91))
    plan = stx.plan(first, limits=no_form)
    assert plan.methods == (RandomizedSVD,)
    assert "P.-G. Martinsson" in plan.explain()
    answer = plan(first, return_result=True)
    assert answer.ok
    np.testing.assert_allclose(answer.value, np.linalg.svdvals(matrix)[:4], rtol=1e-5)
    np.testing.assert_array_equal(answer.value, plan(query(jax.random.key(91))))


def test_randomized_svd_approx_jit_and_vmap():
    matrix = jnp.asarray(rectangular(True, (40, 60)))

    def spectrum(matrix, key):
        query = stx.svdvals(linear(matrix), k=4, method=stx.Approx(), key=key)
        return stx.compute(query, limits=no_form)

    key = jax.random.key(7)
    query = stx.svdvals(linear(matrix), k=4, method=stx.Approx(), key=key)
    assert stx.plan(query, limits=no_form).methods == (RandomizedSVD,)
    expected = np.linalg.svdvals(matrix)[:4]
    np.testing.assert_allclose(jax.jit(spectrum)(matrix, key), expected, rtol=1e-6)
    batched = jax.jit(jax.vmap(spectrum, in_axes=(None, 0)))(matrix, jax.random.split(key, 2))
    np.testing.assert_allclose(batched, np.broadcast_to(expected, (2, 4)), rtol=1e-6)


def test_randomized_svd_without_power_iterations_or_oversampling():
    values = np.r_[6.0, 3.0, np.zeros(13)]
    a = linear(np.diag(values))
    method = RandomizedSVD(oversampling=0, power_iterations=0)
    query = stx.svdvals(a, k=2, method=method, key=jax.random.key(0))
    answer = stx.compute(query, limits=no_form, return_result=True)
    assert answer.ok
    np.testing.assert_allclose(answer.value, values[:2], rtol=1e-13)


def test_randomized_svd_limits_oversampling_and_checks_k():
    matrix = np.arange(30.0).reshape(5, 6)
    a = linear(matrix)
    query = stx.svdvals(a, k=2, method=RandomizedSVD(), key=jax.random.key(0))
    answer = stx.compute(query, limits=no_form, return_result=True)
    assert answer.ok
    np.testing.assert_allclose(answer.value, np.linalg.svdvals(matrix)[:2], rtol=1e-12)

    query = stx.svdvals(a, k=5, method=RandomizedSVD(), key=jax.random.key(0))
    with pytest.raises(stx.PlanningError, match="partial count k smaller than 5"):
        stx.plan(query, limits=no_form)


@pytest.mark.parametrize("method", [RandomizedSVD(), stx.Approx()])
def test_randomized_svd_requires_key(method):
    a = linear(np.eye(20))
    query = stx.svdvals(a, k=4, method=method)
    with pytest.raises(stx.PlanningError, match="pass key="):
        stx.plan(query, limits=no_form)


def test_randomized_svd_reports_an_unresolved_sketch():
    a = stx.diag(jnp.array([1.0, jnp.nan, 3.0]))
    query = stx.svdvals(a, k=1, method=RandomizedSVD(), key=jax.random.key(0))
    answer = stx.compute(query, limits=no_form, return_result=True)
    assert answer.status == stx.Status.UNRESOLVED
    assert np.isnan(answer.value).all()


@pytest.mark.parametrize("setting,value", [("oversampling", -1), ("power_iterations", 1.5)])
def test_randomized_svd_validates_settings(setting, value):
    with pytest.raises(ValueError, match=f"RandomizedSVD {setting} must be a nonnegative integer"):
        RandomizedSVD(**{setting: value})


def test_randomized_svd_does_not_use_the_exact_spectrum_derivative():
    def estimate(entries):
        method = RandomizedSVD(oversampling=0, power_iterations=0)
        query = stx.svdvals(stx.diag(entries), k=1, method=method, key=jax.random.key(0))
        return stx.compute(query, limits=no_form)[0]

    entries = jnp.array([3.0, 2.0, 1.0])
    with pytest.raises(Unsupported, match="no derivative rule for SVDvals"):
        jax.grad(estimate)(entries)
    with pytest.raises(Unsupported, match="no tangent rule for SVDvals"):
        jax.jvp(estimate, (entries,), (jnp.ones_like(entries),))


def test_nystrom_cg_torch():
    torch = pytest.importorskip("torch")
    matrix, rhs = map(torch.as_tensor, spd())
    a = linear(matrix, stx.positive_definite)
    method = stx.CG(rtol=1e-10, preconditioner=Nystrom(18, key=torch.tensor(3)))
    result = stx.compute(stx.solve(a, rhs, method=method), limits=no_form, return_result=True)
    assert result.ok
    assert torch.linalg.norm(matrix @ result.value - rhs) <= method.rtol * torch.linalg.norm(rhs)


@pytest.mark.parametrize("complex_", [False, True])
def test_randomized_svd_torch(complex_):
    torch = pytest.importorskip("torch")
    matrix = torch.as_tensor(rectangular(complex_, (60, 40)))

    def compute(key):
        query = stx.svdvals(linear(matrix), k=4, method=RandomizedSVD(), key=key)
        return stx.compute(query, limits=no_form, return_result=True)

    answer = compute(torch.tensor(7))
    assert answer.ok
    torch.testing.assert_close(answer.value, torch.linalg.svdvals(matrix)[:4], rtol=1e-6, atol=0)
    torch.testing.assert_close(answer.value, compute(torch.tensor(7)).value, rtol=0, atol=0)


@pytest.mark.parametrize(*representative_cases(("operator", [stx.dense, linear])))
def test_nystrom_cg_converges_in_fewer_iterations_smoke(operator):
    test_nystrom_cg_converges_in_fewer_iterations(operator)


@pytest.mark.parametrize(*representative_cases(("storage", ["kron", "sparse"])))
def test_nystrom_cg_uses_structured_actions_smoke(storage):
    test_nystrom_cg_uses_structured_actions(storage)


@pytest.mark.parametrize(
    *representative_cases(
        (
            "storage,shape",
            [
                ("dense", (60, 40)),
                ("linear", (40, 60)),
                ("kron", (15, 10)),
                ("sparse", (40, 60)),
            ],
        ),
        ("complex_", [False, True]),
    )
)
def test_randomized_svd_on_rectangular_operators_smoke(storage, shape, complex_):
    test_randomized_svd_on_rectangular_operators(storage, shape, complex_)
