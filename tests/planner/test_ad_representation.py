"""The derivatives of planned tensor expressions share the primal factors."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from support.lowrank import low_rank_problem, operator

import structax as stx
from structax import kernels
from structax.ir import Region
from structax.operators import Dense, guard_operator
from structax.queries import TensorEntries


def _agree_in_both_modes(actual, expected, point):
    direction = tuple(x / 7 + 0.2 for x in point)

    def loss(function, *args):
        value = function(*args)
        seed = jnp.arange(value.size, dtype=value.real.dtype).reshape(value.shape) + 1
        return jnp.vdot(seed, value).real

    slots = tuple(range(len(point)))
    for a, b in zip(
        jax.grad(lambda *xs: loss(actual, *xs), argnums=slots)(*point),
        jax.grad(lambda *xs: loss(expected, *xs), argnums=slots)(*point),
        strict=True,
    ):
        np.testing.assert_allclose(a, b, rtol=3e-5, atol=2e-6)

    observed = jax.jvp(actual, point, direction)
    reference = jax.jvp(expected, point, direction)
    for a, b in zip(observed, reference, strict=True):
        np.testing.assert_allclose(a, b, rtol=3e-5, atol=2e-6)


def _factors(body):
    for instruction in body:
        if kernels.kernel_kind(instruction.op) == "factorization":
            yield instruction.op
        for operand in instruction.inputs:
            if isinstance(operand, Region):
                yield from _factors(operand.body)


def _assert_reuses_primal_factors(plan):
    assert tuple(_factors(plan._program.body))
    assert not tuple(_factors(plan._forward.program.body))
    assert not tuple(_factors(plan._reverse.scalar_program.body))


def test_grouped_lowrank_derivatives_reuse_the_primal_core():
    diagonal, factors, rhs = map(jnp.asarray, low_rank_problem(4, 2))
    coefficient = operator(diagonal, factors)
    queries = stx.solve(coefficient, rhs), stx.logdet(coefficient)
    plan = stx.plan(queries, limits=stx.Limits(max_dense_entries=4))

    assert tuple(_factors(plan._program.body)) == ("cholesky",)
    _assert_reuses_primal_factors(plan)


def test_dense_generator_tensor_contraction_derivatives():
    matrix = jnp.array([[3.0, 0.5], [-1.0, 2.0], [2.0, -0.4]])
    rhs = jnp.array([[1.0, 3.0], [2.0, -1.0]])

    def graph(a, b):
        return stx.einsum("ij,jk->ik", stx.dense(a, stx.properties.full_column_rank), b)

    assert any(isinstance(node.value, Dense) for node in graph(matrix, rhs).nodes)
    _agree_in_both_modes(lambda a, b: stx.compute(graph(a, b)), jnp.matmul, (matrix, rhs))


@pytest.mark.parametrize("case", ["raw", "transpose", "complex_adjoint", "three_modes", "block"])
def test_einsum_kronecker_solve_derivatives(case):
    a = jnp.array([[3.0, 0.5], [-1.0, 2.0]])
    b = jnp.array([[2.0, -0.4], [1.0, 4.0]])
    c = a + b
    if case == "complex_adjoint":
        a, b = a + 1j * b, b - 0.3j * c
    rhs = jnp.arange(8 if case == "three_modes" else 4, dtype=a.dtype) + 0.3

    def orient(operator):
        if case == "transpose":
            return operator.T
        if case == "complex_adjoint":
            return operator.conj().T
        return operator

    def query(x, y, z):
        if case == "block":
            left = stx.block_diag(stx.dense(x[:1, :1]), stx.dense(x[1:, 1:]))
        elif case == "raw":
            left = x
        else:
            left = stx.dense(x)
        if case == "three_modes":
            operator = stx.einsum("ab,cd,ef->ace|bdf", left, stx.dense(y), stx.dense(c))
        else:
            right = y if case == "raw" else stx.dense(y)
            operator = stx.einsum("ab,cd->ac|bd", left, right)
        return stx.solve(orient(operator), z)

    options = {"limits": stx.Limits(max_dense_entries=0), "verify_residuals": False}

    def actual(x, y, z):
        return stx.compute(query(x, y, z), **options)

    def expected(x, y, z):
        left = jnp.diag(jnp.diag(x)) if case == "block" else x
        matrix = jnp.kron(left, y)
        if case == "three_modes":
            matrix = jnp.kron(matrix, c)
        return jnp.linalg.solve(orient(matrix), z)

    _agree_in_both_modes(actual, expected, (a, b, rhs))
    _assert_reuses_primal_factors(stx.plan(query(a, b, rhs), **options))


@pytest.mark.parametrize("adjoint", [False, True])
def test_pseudoinverse_tensor_generator_derivatives(adjoint):
    matrix = jnp.array([[3.0, 0.5], [-1.0, 2.0], [2.0, -0.4]])
    matrix = matrix + 1j * (matrix - 1) / 3
    rhs = jnp.arange(2 if adjoint else 3, dtype=matrix.dtype) + 0.3

    def query(a, b):
        operator = stx.pinv(stx.dense(a))
        return stx.einsum("ij,j->i", operator.H if adjoint else operator, b)

    def actual(a, b):
        return stx.compute(query(a, b), verify_residuals=False)

    def expected(a, b):
        operator = jnp.linalg.pinv(a)
        return (operator.conj().T if adjoint else operator) @ b

    _agree_in_both_modes(actual, expected, (matrix, rhs))
    _assert_reuses_primal_factors(stx.plan(query(matrix, rhs), verify_residuals=False))


def test_guarded_tensor_contract_and_apply_preserve_the_boundary_and_status():
    entries = jnp.arange(24.0).reshape(2, 2, 2, 3)
    tensor = stx.einsum("ijkl->ij|kl", entries)
    rhs = jnp.arange(6.0).reshape(2, 3)
    for code in (stx.Status.OK, stx.Status.VIOLATED):
        checked = guard_operator(tensor, jnp.int32(code))
        assert checked.tensor_shape == entries.shape
        contract, image = stx.results((TensorEntries(operator=checked), stx.apply(checked, rhs)))
        assert contract.value.shape == entries.shape
        assert image.value.shape == (2, 2)
        assert contract.status == code and image.status == code
        if code == stx.Status.OK:
            np.testing.assert_array_equal(contract.value, entries)
            np.testing.assert_array_equal(image.value, jnp.einsum("ijkl,kl->ij", entries, rhs))
        else:
            assert np.isnan(contract.value).all()
            assert np.isnan(image.value).all()


@pytest.mark.parametrize("code", [-1, len(stx.Status)])
def test_invalid_guard_status_in_concrete_and_traced_calls(code):
    tensor = stx.einsum("abcd->ab|cd", jnp.ones((2, 2, 2, 2)))
    rhs = jnp.ones((2, 2))
    with pytest.raises(ValueError, match="valid Status codes"):
        guard_operator(tensor, jnp.int32(code))

    @jax.jit
    def evaluate(status):
        return stx.results(stx.apply(guard_operator(tensor, status), rhs))

    assert evaluate(jnp.int32(stx.Status.OK)).status == stx.Status.OK
    failure = evaluate(jnp.int32(code))
    assert failure.status == stx.Status.VIOLATED
    assert np.isnan(failure.value).all()


def test_guarded_plan_restores_an_input_status(tmp_path):
    with stx.use_backend("numpy"):
        operator = stx.diag(np.array([2.0, 3.0]))
        rhs = np.array([1.0, 4.0])

        def query(code):
            return stx.apply(guard_operator(operator, np.array(code, dtype=np.int32)), rhs)

        plan = stx.plan(query(stx.Status.OK))
        path = tmp_path / "guarded.json"
        stx.serialization.save_plan(plan, path)
        restored = stx.serialization.load_plan(path)
        np.testing.assert_allclose(restored(query(stx.Status.OK)), [2.0, 12.0])
        assert restored.results(query(stx.Status.VIOLATED)).status == stx.Status.VIOLATED


@pytest.mark.parametrize("representation", ["raw", "wrapped", "product"])
def test_structured_rhs_solve_excludes_inactive_columns_from_factor_gradients(representation):
    diagonal = jnp.array([2.0, 3.0, 4.0])
    left = jnp.arange(6.0).reshape(3, 2) + 1
    right = jnp.array([[1.0, jnp.nan], [2.0, jnp.nan]])

    def actual(diagonal, left, right):
        if representation == "product":
            rhs = stx.einsum("ic->i|c", stx.dense(left) @ stx.dense(right))
        else:
            rhs = stx.einsum("ir,rc->i|c", left, right)
            if representation == "wrapped":
                rhs = stx.tensor_ops.TensorNetwork.from_array(rhs, signature=rhs.signature)
        return stx.compute(stx.solve(stx.diag(diagonal), rhs))[:, 0].sum()

    def expected(diagonal, left, right):
        return jnp.sum((left @ right[:, 0]) / diagonal)

    args = (diagonal, left, right)
    gradients = jax.grad(actual, argnums=(0, 1, 2))(*args)
    reference = jax.grad(expected, argnums=(0, 1, 2))(*args)
    for observed, wanted in zip(gradients, reference, strict=True):
        np.testing.assert_allclose(observed, wanted, rtol=3e-5)


def test_kronecker_solve_zero_seed_drops_bad_rhs_column():
    a = jnp.array([[3.0, 0.5], [-1.0, 2.0]])
    b = jnp.array([[2.0, -0.4], [1.0, 4.0]])
    rhs = jnp.stack((jnp.arange(4.0) + 0.3, jnp.full((4,), jnp.nan)), axis=1)

    def actual(a, rhs):
        operator = stx.einsum("ab,cd->ac|bd", stx.dense(a), stx.dense(b))
        return stx.compute(stx.solve(operator, rhs))

    def expected(a, rhs):
        return jnp.linalg.solve(jnp.kron(a, b), rhs)

    result = actual(a, rhs)
    assert np.isnan(result[:, 1]).all()
    ga, gb = jax.grad(lambda a, b: actual(a, b)[:, 0].sum(), argnums=(0, 1))(a, rhs)
    da, db = jax.grad(lambda a, b: expected(a, b).sum(), argnums=(0, 1))(a, rhs[:, 0])
    np.testing.assert_allclose(ga, da, rtol=3e-5)
    np.testing.assert_allclose(gb[:, 0], db, rtol=3e-5)
    np.testing.assert_array_equal(gb[:, 1], 0)
    tangent = jax.jvp(actual, (a, rhs), (jnp.ones_like(a), jnp.ones_like(rhs)))[1]
    reference = jax.jvp(expected, (a, rhs[:, 0]), (jnp.ones_like(a), jnp.ones_like(rhs[:, 0])))[1]
    np.testing.assert_allclose(tangent[:, 0], reference, rtol=3e-5)
    assert np.isnan(tangent[:, 1]).all()


def test_matrix_free_tucker_rhs_pullback_drops_a_bad_column():
    a = jnp.arange(10.0).reshape(2, 5) / 7
    b = jnp.arange(12.0).reshape(2, 6) / 5
    u = jnp.arange(5.0).reshape(5, 1) / 3
    v = jnp.arange(6.0).reshape(6, 1) / 4
    core = jnp.array([[[0.6, jnp.nan]]])
    limits = stx.Limits(max_dense_entries=8, max_column_loops=0)

    def actual(a, u, core):
        operator = stx.einsum("ai,bj->ab|ij", a, b)
        rhs = stx.einsum("pqk,ip,jq->ijk", core, u, v)
        return stx.compute(stx.apply(operator, rhs), limits=limits, verify_residuals=False)

    def expected(a, u, core):
        return jnp.einsum("ap,bq,pqk->abk", a @ u, b @ v, core)

    result = actual(a, u, core)
    assert np.isnan(result[..., 1]).all()
    gradients = jax.grad(lambda *xs: actual(*xs)[..., 0].sum(), argnums=(0, 1, 2))(a, u, core)
    reference = jax.grad(lambda *xs: expected(*xs).sum(), argnums=(0, 1, 2))(a, u, core[..., :1])
    for observed, expected in zip(gradients[:2], reference[:2], strict=True):
        np.testing.assert_allclose(observed, expected, rtol=3e-5)
    np.testing.assert_allclose(gradients[2][..., :1], reference[2], rtol=3e-5)
    np.testing.assert_array_equal(gradients[2][..., 1], 0)
