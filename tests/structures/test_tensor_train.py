from math import prod

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from support.cases import representative_cases

import structax as stx
from structax import tensor_train, tensor_train_add, tensor_train_matmul
from structax.ir import Builder, Value
from structax.structures.tensor_trains import TensorTrain

RULES = stx.rules.default_rules

DTYPES = (np.float32, np.float64, np.complex64, np.complex128)

ORIENTATIONS = (
    (lambda a: a, lambda matrix: matrix),
    (lambda a: a.T, lambda matrix: matrix.T),
    (lambda a: a.H, lambda matrix: matrix.conj().T),
    (lambda a: a.conj(), lambda matrix: matrix.conj()),
)


@pytest.fixture(autouse=False)
def precision():
    with jax.enable_x64():
        yield


def random_array(rng, shape, dtype):
    entries = rng.normal(size=shape)
    if np.issubdtype(dtype, np.complexfloating):
        entries = entries + 1j * rng.normal(size=shape)
    return entries.astype(dtype)


def dense_reference(cores, xp=np):
    d = len(cores)
    entries = cores[0][0]
    for core in cores[1:]:
        entries = xp.tensordot(entries, core, axes=1)
    rows = prod(core.shape[1] for core in cores)
    columns = prod(core.shape[2] for core in cores)
    axes = (*range(0, 2 * d, 2), *range(1, 2 * d, 2))
    return entries[..., 0].transpose(axes).reshape(rows, columns)


def assert_close(actual, expected):
    assert actual.dtype == expected.dtype
    tol = 4e-5 if np.asarray(expected).real.dtype == np.float32 else 1e-12
    np.testing.assert_allclose(actual, expected, rtol=tol, atol=tol)


@pytest.mark.slow
@pytest.mark.usefixtures("precision")
@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize(
    "shapes",
    [
        ((1, 3, 2, 1),),
        ((1, 2, 5, 2), (2, 4, 2, 1)),
        ((1, 2, 2, 3), (3, 3, 3, 2), (2, 2, 2, 1)),
        ((1, 2, 3, 2), (2, 1, 2, 3), (3, 2, 2, 2), (2, 3, 1, 1)),
    ],
    ids=("one", "two", "three", "four"),
)
def test_apply_in_every_orientation(shapes, dtype):
    rng = np.random.default_rng(111)
    cores = tuple(random_array(rng, shape, dtype) for shape in shapes)
    operator = tensor_train(cores)
    dense = dense_reference(cores)
    for orient, orient_dense in ORIENTATIONS:
        a, matrix = orient(operator), orient_dense(dense)
        assert a.shape == matrix.shape
        assert a.cores is operator.cores
        assert a.dtype == dtype
        rhs = random_array(rng, (a.shape[1], 3), dtype)
        queries = stx.apply(a, rhs[:, 0]), stx.apply(a, rhs)
        plan = stx.plan(queries, rules=RULES, limits=stx.Limits(form=0))
        assert not plan._forms
        for query, result in zip(queries, plan(queries, return_result=True), strict=True):
            expected = matrix @ query.vector
            assert result.ok
            assert_close(result.value, expected)
            assert_close(a.matvec(query.vector), expected)
        bound = np.asarray(a.norm_bound())
        np.testing.assert_allclose(bound, prod(np.linalg.norm(core) for core in cores), rtol=5e-7)
        assert np.linalg.norm(matrix, 2) <= bound * (1 + 5e-7)


@pytest.mark.usefixtures("precision")
def test_apply_chooses_the_cheaper_sweep():
    cores = (np.ones((1, 2, 6, 2)), np.ones((2, 7, 2, 1)))
    operator = tensor_train(cores)
    for a in (operator, operator.T):
        query = stx.apply(a, np.ones(a.shape[1]))
        plan = stx.plan(query, rules=RULES, limits=stx.Limits(form=0))
        (work,) = plan.cost().queries.values()
        assert work.flops == 2 * 2 * 6 * 2 + 2 * 2 * 7 * 2


@pytest.mark.usefixtures("precision")
def test_rank_one_matches_kronecker_product():
    rng = np.random.default_rng(39)
    matrices = [rng.normal(size=shape) for shape in ((2, 3), (4, 2), (2, 3), (2, 2))]
    a = tensor_train([matrix[None, :, :, None] for matrix in matrices])
    b = stx.kron(*(stx.dense(matrix) for matrix in matrices))
    rhs = rng.normal(size=(a.shape[1], 2))
    answers = stx.compute(
        (stx.apply(a, rhs), stx.apply(b, rhs)),
        rules=RULES,
        limits=stx.Limits(form=0),
        return_result=True,
    )
    assert all(answer.ok for answer in answers)
    assert_close(answers[0].value, answers[1].value)


@pytest.mark.slow
@pytest.mark.usefixtures("precision")
@pytest.mark.parametrize("dtype", DTYPES)
def test_trace_and_diagonal_in_every_orientation(dtype):
    rng = np.random.default_rng(17)
    shapes = ((1, 2, 2, 3), (3, 3, 3, 2), (2, 4, 4, 1))
    cores = tuple(random_array(rng, shape, dtype) for shape in shapes)
    operator = tensor_train(cores)
    dense = dense_reference(cores)
    for orient, orient_dense in ORIENTATIONS:
        a, matrix = orient(operator), orient_dense(dense)
        cases = (
            (stx.trace(a), np.trace(matrix), "trace_tensor_train"),
            (stx.diagonal(a), np.diag(matrix), "diagonal_tensor_train"),
        )
        for query, expected, rule in cases:
            plan = stx.plan(query, rules=RULES, limits=stx.Limits(form=0))
            assert not plan._forms and plan.exact
            assert rule in {r.name for r in plan.rules_used}
            answer = plan(query, return_result=True)
            assert answer.ok
            assert_close(answer.value, expected)


@pytest.mark.usefixtures("precision")
@pytest.mark.parametrize("modes", [(2, 2), (2, 3)])
@pytest.mark.parametrize("offset", [-1, 0, 2, 9])
def test_diagonal_fallback(modes, offset):
    m, n = modes
    rng = np.random.default_rng(65)
    cores = (rng.normal(size=(1, m, n, 2)), rng.normal(size=(2, n, m, 1)))
    a = tensor_train(cores)
    query = stx.diagonal(a, offset)
    plan = stx.plan(query, rules=RULES, limits=stx.Limits(form=0))
    answer = plan(query, return_result=True)
    assert answer.ok
    assert_close(answer.value, np.diag(dense_reference(cores), k=offset))
    chosen = {r.name for r in plan.rules_used}
    assert ("diagonal_tensor_train" in chosen) == (m == n and offset == 0)


@pytest.mark.usefixtures("precision")
def test_empty_physical_modes_and_rhs():
    a = tensor_train([np.empty((1, 0, 2, 1))])
    b = tensor_train([np.empty((1, 0, 0, 1))])
    queries = (
        stx.apply(a, np.ones(2)),
        stx.apply(a.H, np.empty((0, 3))),
        stx.apply(a.H, np.empty((0, 0))),
        stx.apply(a, np.empty((2, 0))),
        stx.trace(b),
        stx.diagonal(b),
    )
    expected = (np.empty(0), np.zeros((2, 3)), np.empty((2, 0)), np.empty((0, 0)), 0, np.empty(0))
    for answer, value in zip(
        stx.compute(queries, rules=RULES, return_result=True), expected, strict=True
    ):
        assert answer.ok
        np.testing.assert_array_equal(answer.value, value)
    assert a.norm_bound() == 0


@pytest.mark.usefixtures("precision")
def test_large_train_stays_matrix_free():
    matrix = np.array([[2, 1, 0, 0], [1, 2, 0, 0], [0, 0, 2, 1], [0, 0, 1, 2]], np.float64)
    identity = np.eye(4)[None, :, :, None]
    a = tensor_train_add(
        tensor_train((matrix[None, :, :, None],) + (identity,) * 5),
        tensor_train((0.25 * identity,) + (identity,) * 5),
    )
    a = stx.assume(a, stx.positive_definite)
    matrix = matrix + 0.25 * np.eye(4)
    assert a.shape == (4096, 4096)
    assert tuple(core.shape[3] for core in a.cores) == (2, 2, 2, 2, 2, 1)
    rhs = np.random.default_rng(98).normal(size=(4096, 2))
    expected = (matrix @ rhs.reshape(4, -1)).reshape(rhs.shape)
    solution = np.linalg.solve(matrix, rhs.reshape(4, -1)).reshape(rhs.shape)
    cases = (
        (stx.apply(a, rhs), expected, "apply_leaf"),
        (stx.trace(a), np.trace(matrix) * 4**5, "trace_tensor_train"),
        (stx.diagonal(a), np.repeat(np.diag(matrix), 4**5), "diagonal_tensor_train"),
        (
            stx.solve(a, rhs, method=stx.CG(rtol=1e-13, max_iterations=5, preconditioner=None)),
            solution,
            "conjugate_gradients",
        ),
        (
            stx.solve(
                a,
                rhs,
                method=stx.GMRES(rtol=1e-13, max_iterations=5, restart=4, preconditioner=None),
            ),
            solution,
            "generalized_minimal_residual",
        ),
    )
    for query, value, rule in cases:
        plan = stx.plan(query, rules=RULES, limits=stx.Limits(form=1000))
        assert not plan._forms
        assert plan._program.work.memory < prod(a.shape)
        assert rule in {r.name for r in plan.rules_used}
        answer = plan(query, return_result=True)
        assert answer.ok
        assert_close(answer.value, value)


@pytest.mark.usefixtures("precision")
def test_direct_solve_checks_the_original_train():
    matrix = np.array([[3.0, 0.25], [0.25, 4.0]])
    a = tensor_train((np.eye(2)[None, :, :, None], matrix[None, :, :, None]))
    rhs = np.arange(1.0, 5.0)
    answer = stx.compute(
        stx.solve(a, rhs), rules=RULES, limits=stx.Limits(form=16), return_result=True
    )
    assert answer.ok
    assert answer.diagnostics.backward_error < 1e-14
    assert_close(answer.value, np.linalg.solve(np.kron(np.eye(2), matrix), rhs))


@pytest.mark.usefixtures("precision")
@pytest.mark.parametrize("d", [1, 2, 4])
def test_exact_sum_and_product_and_rank_growth(d):
    rng = np.random.default_rng(81)

    def make(rows, cols, bonds):
        cores = tuple(
            random_array(rng, (bonds[i], m, n, bonds[i + 1]), np.complex128)
            for i, (m, n) in enumerate(zip(rows, cols, strict=True))
        )
        return tensor_train(cores), dense_reference(cores)

    a, dense_a = make((2,) * d, (3,) * d, (1,) + (2,) * (d - 1) + (1,))
    b, dense_b = make((3,) * d, (2,) * d, (1,) + (3,) * (d - 1) + (1,))
    total, product = tensor_train_add(a.conj(), b.H), tensor_train_matmul(a, b.conj())
    for operator, dense, rank in (
        (total, dense_a.conj() + dense_b.conj().T, 5),
        (product, dense_a @ dense_b.conj(), 6),
    ):
        assert operator.shape == dense.shape
        assert tuple(core.shape[3] for core in operator.cores) == (rank,) * (d - 1) + (1,)
        rhs = random_array(rng, (operator.shape[1], 2), np.complex128)
        query = stx.apply(operator, rhs)
        answer = stx.compute(query, rules=RULES, limits=stx.Limits(form=0), return_result=True)
        assert answer.ok
        assert_close(answer.value, dense @ rhs)


@pytest.mark.usefixtures("precision")
def test_sum_and_product_are_recordable_as_building_blocks():
    a = Value((1, 2, 3, 1), np.dtype(np.float64))
    b = Value((1, 3, 2, 1), np.dtype(np.float64))
    with Builder((a, b)) as builder:
        x, y = TensorTrain((a,)), TensorTrain((b,))
        program = builder.finish(
            (*tensor_train_add(x, y.T).cores, *tensor_train_matmul(x, y).cores)
        )
    assert [result.value.shape for result in program.results] == [(1, 2, 3, 1), (1, 2, 2, 1)]
    assert sum(instruction.work.flops for instruction in program.body) == 6 + 2 * 3 * 2


@pytest.mark.usefixtures("precision")
def test_integral_and_mixed_core_dtypes():
    integer = np.array([[1, -3], [0, 2]], dtype=np.int16)
    real = np.array([[1.5, 0], [0.5, 2.5]], dtype=np.float32)
    for second, dtype in ((integer, np.int16), (real, np.float32)):
        cores = (integer[None, :, :, None], second[None, :, :, None])
        a = tensor_train(cores)
        assert a.dtype == dtype
        matrix = dense_reference(cores)
        vector = np.arange(4, dtype=dtype)
        queries = stx.apply(a, vector), stx.diagonal(a), stx.trace(a)
        expected = (matrix @ vector, np.diag(matrix), np.trace(matrix, dtype=dtype))
        for answer, value in zip(
            stx.compute(queries, rules=RULES, return_result=True), expected, strict=True
        ):
            assert answer.ok
            assert_close(answer.value, value)


@pytest.mark.usefixtures("precision")
def test_jax_grad_jvp_and_transpose_consistency():
    rng = np.random.default_rng(567)
    dtype = np.complex128
    shapes = ((1, 2, 2, 2), (2, 2, 2, 1))
    cores = tuple(jnp.asarray(random_array(rng, shape, dtype)) for shape in shapes)
    delta = tuple(jnp.asarray(random_array(rng, shape, dtype)) for shape in shapes)
    rhs = jnp.asarray(random_array(rng, (4, 2), dtype))
    delta_rhs = jnp.asarray(random_array(rng, rhs.shape, dtype))

    def observed(cores, rhs):
        a = tensor_train(cores)
        queries = stx.apply(a.H, rhs), stx.diagonal(a.conj()), stx.trace(a.T)
        return tuple(
            answer.value
            for answer in stx.compute(
                queries, rules=RULES, limits=stx.Limits(form=0), return_result=True
            )
        )

    def expected(cores, rhs):
        matrix = dense_reference(cores, jnp)
        return matrix.conj().T @ rhs, jnp.diag(matrix.conj()), jnp.trace(matrix)

    points, directions = (cores, rhs), (delta, delta_rhs)
    outputs, tangent = jax.jvp(observed, points, directions)
    reference, reference_tangent = jax.jvp(expected, points, directions)
    for actual, exact in zip((*outputs, *tangent), (*reference, *reference_tangent), strict=True):
        assert_close(actual, exact)
    seed = tuple(jnp.asarray(random_array(rng, item.shape, dtype)) for item in outputs)

    def paired(function):
        return lambda *args: sum(
            jnp.vdot(w, v).real for w, v in zip(seed, function(*args), strict=True)
        )

    gradient = jax.grad(paired(observed), argnums=(0, 1))(*points)
    reference_gradient = jax.grad(paired(expected), argnums=(0, 1))(*points)
    for actual, exact in zip(
        jax.tree.leaves(gradient), jax.tree.leaves(reference_gradient), strict=True
    ):
        assert_close(actual, exact)
    # JAX's complex gradient uses a bilinear transpose.
    adjoint = sum(
        jnp.sum(g * v).real
        for g, v in zip(jax.tree.leaves(gradient), jax.tree.leaves(directions), strict=True)
    )
    forward = sum(jnp.vdot(w, v).real for w, v in zip(seed, tangent, strict=True))
    assert_close(adjoint, forward)


@pytest.mark.usefixtures("precision")
def test_jax_jit_and_vmap_use_the_cores_as_pytree_leaves():
    rng = np.random.default_rng(12)
    cores = tuple(jnp.asarray(rng.normal(size=shape)) for shape in ((1, 2, 3, 2), (2, 4, 2, 1)))
    a = tensor_train(cores)
    rhs = jnp.asarray(rng.normal(size=(5, a.shape[1])))

    @jax.jit
    def action(operator, rhs):
        return jax.vmap(lambda b: stx.compute(stx.apply(operator, b), rules=RULES))(rhs)

    assert_close(action(a, rhs), rhs @ dense_reference(cores).T)


@pytest.mark.usefixtures("precision")
def test_torch_execution_and_autograd():
    torch = pytest.importorskip("torch")
    rng = np.random.default_rng(63)
    shapes = ((1, 2, 2, 3), (3, 3, 3, 1))
    cores = tuple(
        torch.tensor(random_array(rng, shape, np.complex128), requires_grad=True)
        for shape in shapes
    )
    rhs = torch.tensor(random_array(rng, (6, 2), np.complex128), requires_grad=True)
    a = tensor_train(cores)
    dense = torch.einsum("aijb,bklc->ikjl", *cores).reshape(6, 6)
    queries = stx.apply(a.H, rhs), stx.trace(a), stx.diagonal(a.conj())
    answers = stx.compute(queries, rules=RULES, limits=stx.Limits(form=0), return_result=True)
    expected = dense.mH @ rhs, torch.trace(dense), dense.conj().diagonal()
    for answer, value in zip(answers, expected, strict=True):
        assert answer.ok
        torch.testing.assert_close(answer.value, value)

    def loss(parts):
        return sum((value.real.square() + value.imag.square()).sum() for value in parts)

    grads = torch.autograd.grad(loss(tuple(answer.value for answer in answers)), (*cores, rhs))
    reference = torch.autograd.grad(loss(expected), (*cores, rhs))
    for grad, expected_grad in zip(grads, reference, strict=True):
        torch.testing.assert_close(grad, expected_grad)


@pytest.mark.usefixtures("precision")
@pytest.mark.parametrize(
    ("shapes", "message"),
    [
        ((), "at least one core"),
        (((1, 2, 1),), "rank 4"),
        (((2, 2, 2, 1),), "first.*rank 1"),
        (((1, 2, 2, 2),), "last.*rank 1"),
        (((1, 2, 2, 3), (2, 2, 2, 1)), "before core 1 has ranks 3 and 2"),
        (((1, 2, 2, 0), (0, 2, 2, 1)), "positive bond ranks"),
    ],
)
def test_core_shape_validation(shapes, message):
    with pytest.raises(ValueError, match=message):
        tensor_train([np.zeros(shape) for shape in shapes])


@pytest.mark.usefixtures("precision")
@pytest.mark.parametrize("dtype", [bool, object, str])
def test_requires_arithmetic_dtype(dtype):
    with pytest.raises(TypeError, match="arithmetic"):
        tensor_train((np.zeros((1, 2, 2, 1), dtype=dtype),))


@pytest.mark.usefixtures("precision")
def test_sum_and_product_require_aligned_modes():
    a = tensor_train((np.zeros((1, 2, 3, 1)), np.zeros((1, 3, 2, 1))))
    b = tensor_train((np.zeros((1, 3, 2, 1)), np.zeros((1, 2, 3, 1))))
    with pytest.raises(ValueError, match="matching row and column sizes"):
        tensor_train_add(a, b)
    with pytest.raises(ValueError, match="matching contracted sizes"):
        tensor_train_matmul(a, a)


@pytest.mark.usefixtures("precision")
def test_norm_bound_keeps_finite_core_scales():
    core = np.array([1e200, 2e200, -3e200, 0]).reshape(1, 2, 2, 1)
    a = tensor_train((core, core * 0 + 1e-200))
    assert_close(a.norm_bound(), np.float64(2 * np.sqrt(14)))


@pytest.mark.usefixtures("precision")
def test_tensor_train_composes_with_ergonomics_and_randomized_methods():
    rng = np.random.default_rng(77)
    cores = (
        jnp.asarray(random_array(rng, (1, 4, 4, 2), np.float64)),
        jnp.asarray(random_array(rng, (2, 4, 4, 1), np.float64)),
    )
    a = stx.tensor_train(cores)
    dense = dense_reference(tuple(map(np.asarray, cores)))

    # Structure-preserving cast, identity_like, indexing, and left vector matmul (#41)
    cast = a.astype(np.float32)
    assert isinstance(cast, TensorTrain) and cast.dtype == np.float32
    assert stx.identity_like(a).shape == (16, 16) and stx.identity_like(a).dtype == np.float64

    rows, cols = [0, 3, 7, 15], [1, 4, 9]
    x = jnp.asarray(rng.standard_normal(3))
    sub = stx.compute(a[rows, cols] @ x, limits=stx.Limits(form=0), return_result=True)
    assert sub.ok
    np.testing.assert_allclose(sub.value, dense[np.ix_(rows, cols)] @ np.asarray(x), atol=1e-12)

    v = jnp.asarray(rng.standard_normal(16))
    left = stx.compute(v @ a, limits=stx.Limits(form=0), return_result=True)
    assert left.ok
    np.testing.assert_allclose(left.value, np.asarray(v) @ dense, atol=1e-12)

    # Randomized SVD and Nystrom-preconditioned CG (#21) without forming the 16x16 matrix
    key = jax.random.key(3)
    s = stx.compute(
        stx.svdvals(a, k=3, method=stx.RandomizedSVD(oversampling=4), key=key),
        limits=stx.Limits(form=0),
        return_result=True,
    )
    assert s.ok
    expected_s = np.linalg.svd(dense, compute_uv=False)[:3]
    np.testing.assert_allclose(s.value, expected_s, rtol=1e-2)

    spd = stx.assume(a.H @ a + stx.identity_like(a), stx.positive_definite)
    sol = stx.compute(
        stx.solve(spd, v, method=stx.CG(rtol=1e-10, preconditioner=stx.Nystrom(6, key=key))),
        limits=stx.Limits(form=0),
        return_result=True,
    )
    assert sol.ok
    np.testing.assert_allclose(
        sol.value, np.linalg.solve(dense.T @ dense + np.eye(16), np.asarray(v)), rtol=1e-8
    )


def test_tensor_train_apply_and_trace():
    left = np.array([[2.0, 1.0], [0.0, 3.0]])
    right = np.array([[4.0, -1.0], [2.0, 5.0]])
    operator = tensor_train((left[None, :, :, None], right[None, :, :, None]))
    assert type(operator).__module__ == "structax.structures.tensor_trains"
    matrix = np.kron(left, right)
    rhs = np.arange(4, dtype=np.float64)
    answers = stx.compute(
        (operator @ rhs, stx.trace(operator)), limits=stx.Limits(form=0), return_result=True
    )
    assert all(answer.ok for answer in answers)
    np.testing.assert_allclose(answers[0].value, matrix @ rhs)
    np.testing.assert_allclose(answers[1].value, np.trace(matrix))


@pytest.mark.usefixtures("precision")
@pytest.mark.parametrize(
    *representative_cases(
        (
            "shapes",
            [
                ((1, 3, 2, 1),),
                ((1, 2, 5, 2), (2, 4, 2, 1)),
                ((1, 2, 2, 3), (3, 3, 3, 2), (2, 2, 2, 1)),
                ((1, 2, 3, 2), (2, 1, 2, 3), (3, 2, 2, 2), (2, 3, 1, 1)),
            ],
        ),
        ("dtype", DTYPES),
    )
)
def test_apply_in_every_orientation_smoke(shapes, dtype):
    test_apply_in_every_orientation(shapes, dtype)


@pytest.mark.usefixtures("precision")
@pytest.mark.parametrize(*representative_cases(("dtype", DTYPES)))
def test_trace_and_diagonal_in_every_orientation_smoke(dtype):
    test_trace_and_diagonal_in_every_orientation(dtype)
