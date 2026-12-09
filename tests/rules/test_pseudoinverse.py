import jax
import jax.numpy as jnp
import numpy as np
import pytest
from support.cases import representative_cases

import structax as stx
from structax.operators import (
    Inverse,
    Pseudoinverse,
    Zero,
    bounded,
    null_space,
    orth_complement,
    pinv,
    same,
)

jax.config.update("jax_enable_x64", True)


def _complex_samples(rng, shape):
    return rng.normal(size=shape) + 1j * rng.normal(size=shape)


def _matrix(operator):
    return np.asarray(stx.to_dense(operator, limits=stx.Limits(form=100)))


@pytest.mark.parametrize(("shape", "rank"), [((4, 2), 2), ((2, 4), 2), ((3, 3), 3), ((4, 3), 2)])
def test_moore_penrose_identities_for_complex_dense_matrices(shape, rank):
    rng = np.random.default_rng(77)
    m, n = shape
    matrix = _complex_samples(rng, (m, rank)) @ _complex_samples(rng, (rank, n))
    a = stx.dense(jnp.asarray(matrix))
    options = {"rank": rank} if rank < min(shape) else {}
    inverse = pinv(a, **options)
    assert isinstance(inverse, Pseudoinverse)
    assert inverse.shape == shape[::-1]
    p = _matrix(inverse)
    ap, pa = matrix @ p, p @ matrix
    for actual, expected in (
        (p, np.linalg.pinv(matrix)),
        (ap @ matrix, matrix),
        (pa @ p, p),
        (ap, ap.conj().T),
        (pa, pa.conj().T),
        (_matrix(pinv(a.H, **options)), p.conj().T),
        (_matrix(pinv(a.T, **options)), p.T),
    ):
        np.testing.assert_allclose(actual, expected, atol=2e-13, rtol=2e-13)
    assert same(inverse.H, pinv(a.H, **options))
    assert same(inverse.T, pinv(a.T, **options))


def test_exact_normal_form_and_truncated_double_pseudoinverse():
    a = stx.diag(jnp.array([2 + 3j, 0, 0.01]))
    assert pinv(pinv(a)) is a
    assert same(pinv((2 + 3j) * a), (1 / (2 + 3j)) * pinv(a))
    unit = stx.identity(3)
    assert pinv(unit) is unit
    zero = Zero((2, 4))
    assert same(pinv(zero), zero.T)
    assert isinstance(pinv(stx.assume(a, stx.invertible)), Inverse)
    assert isinstance(pinv(stx.assume(a, stx.positive_definite)), Inverse)
    np.testing.assert_allclose(
        _matrix(pinv(pinv(a, rtol=0.01))), np.diag([2 + 3j, 0, 0]), atol=2e-14
    )
    dynamic_zero = jnp.array(0.0) * a
    np.testing.assert_array_equal(_matrix(pinv(dynamic_zero)), np.zeros(a.shape))


def test_isometric_unitary_and_empty_pseudoinverses():
    q, _ = np.linalg.qr(_complex_samples(np.random.default_rng(99), (5, 3)))
    tall = stx.orthonormal(jnp.asarray(q))
    for operator in (tall, tall.H, stx.fourier(5)):
        assert same(pinv(operator), operator.H)
        np.testing.assert_allclose(_matrix(pinv(operator)), _matrix(operator).conj().T)
    a = stx.dense(jnp.empty((0, 4)))
    fit = stx.compute(pinv(a, rank=0) @ jnp.empty((0,)), return_result=True)
    assert fit.ok
    np.testing.assert_array_equal(fit.value, jnp.zeros(4))


@pytest.mark.parametrize("options", [{}, {"rtol": 0.26}, {"rank": 4}])
def test_structured_kronecker_and_direct_sums_under_a_formation_limit(options):
    left = np.array([[2.0, 1.0], [0, 3], [0, 0]])
    right = np.array([[1 + 2j, 0, 0], [0, 0.9, 0]])
    tensor = stx.kron(stx.dense(jnp.asarray(left)), stx.dense(jnp.asarray(right)))
    block = stx.block_diag(
        stx.dense(jnp.asarray(left)), stx.dense(jnp.asarray(right)), Zero((1, 2))
    )
    limits = stx.Limits(form=6)
    for a, matrix in (
        (tensor, np.kron(left, right)),
        (
            block,
            np.block(
                [
                    [left, np.zeros((3, 5))],
                    [np.zeros((2, 2)), right, np.zeros((2, 2))],
                    [np.zeros((1, 7))],
                ]
            ),
        ),
    ):
        b = jnp.arange(1.0, a.shape[0] + 1)
        query = pinv(a, **options) @ b
        plan = stx.plan(query, limits=limits)
        answer = plan(query, return_result=True)
        assert answer.ok
        assert a.shape[0] * a.shape[1] > limits.form
        np.testing.assert_allclose(
            answer.value,
            np.linalg.pinv(matrix, rcond=options.get("rtol", 1e-14)) @ b,
            atol=2e-13,
            rtol=2e-13,
        )
        if not options:
            assert {"lstsq_kron", "lstsq_direct_sum", "least_squares_isometric"}.intersection(
                rule.name for rule in plan.rules_used
            )


def test_null_space_and_range_complement_are_fixed_shape_projectors():
    rng = np.random.default_rng(9)
    matrix = _complex_samples(rng, (4, 2)) @ _complex_samples(rng, (2, 5))
    a = stx.dense(jnp.asarray(matrix))
    right, left = null_space(a, rank=2), orth_complement(a, rank=2)
    assert not bounded(pinv(a))
    assert bounded(null_space(pinv(a)))
    assert right.shape == (5, 5)
    assert left.shape == (4, 4)
    for projector in (right, left):
        assert same(projector, projector.H)
        p = _matrix(projector)
        np.testing.assert_allclose(p @ p, p, atol=2e-14)
        np.testing.assert_allclose(p.conj().T, p, atol=2e-14)
    np.testing.assert_allclose(matrix @ _matrix(right), 0, atol=2e-14)
    np.testing.assert_allclose(_matrix(left) @ matrix, 0, atol=2e-14)
    np.testing.assert_allclose(_matrix(right.T), _matrix(right).T, atol=2e-14)

    # An inverse-based subtraction would amplify roundoff by the condition number.
    ill_conditioned = stx.dense(jnp.array([[1.0, 1], [1, 1 + 1e-12]]))
    np.testing.assert_allclose(_matrix(null_space(ill_conditioned)), 0, atol=1e-15)


def test_joint_planning_shares_svd_and_keeps_cutoff_global():
    a = stx.dense(jnp.array([[3.0, 0, 0], [0, 1.0, 0]]))
    b = jnp.array([7.0, 11.0])
    x = jnp.ones(3)
    queries = pinv(a, rtol=1 / 3) @ b, stx.lstsq(a, b, rtol=1 / 3), null_space(a, rtol=1 / 3) @ x
    plan = stx.plan(queries)
    assert sum(step.op == "svd" for step in plan._program.body) == 1
    inverse, fit, projection = plan(queries, return_result=True)
    assert inverse.ok and fit.ok and projection.ok
    np.testing.assert_allclose(inverse.value, fit.value, atol=1e-15)
    np.testing.assert_allclose(inverse.value, [7 / 3, 0, 0], atol=1e-15)
    np.testing.assert_allclose(projection.value, [0, 1, 1], atol=1e-15)


@pytest.mark.parametrize("constructor", [pinv, null_space])
def test_rank_status_is_checked_at_runtime_in_a_jitted_plan(constructor):
    @jax.jit
    def compute(entries):
        return stx.compute(constructor(stx.diag(entries), rank=2) @ jnp.ones(3), return_result=True)

    for values, expected in (
        ([3.0, 1.0, 0.0], stx.Status.OK),
        ([3.0, 1.0, 1e-17], stx.Status.VIOLATED),
        ([3.0, 0.0, 0.0], stx.Status.VIOLATED),
        ([3.0, 2.0, 1.0], stx.Status.VIOLATED),
        ([3.0, 1e-17, 0.0], stx.Status.UNRESOLVED),
    ):
        answer = compute(jnp.asarray(values))
        assert answer.status == expected
        if expected != stx.Status.OK:
            assert np.isnan(answer.value).all()
    query = constructor(stx.diag(jnp.array([3.0, 1.0, 0])), rank=2) @ jnp.ones(3)
    assert any(p.name == "rank=2" for _, p in stx.plan(query).verified)


@pytest.mark.slow
@pytest.mark.parametrize(
    ("shape", "rank", "rtol"),
    [((4, 2), None, None), ((2, 4), None, None), ((4, 3), 2, None), ((4, 3), None, 0.25)],
)
@pytest.mark.parametrize("constructor", [pinv, null_space])
def test_jitted_forward_and_reverse_derivatives(shape, rank, rtol, constructor):
    rng = np.random.default_rng(85)
    m, n = shape

    def samples(shape):
        return _complex_samples(rng, shape)

    if rank is not None:
        left, dl = samples((m, rank)), samples((m, rank))
        right, dr = samples((rank, n)), samples((rank, n))
        a, da = left @ right, dl @ right + left @ dr

        def curve(t):
            return (left + t * dl) @ (right + t * dr)
    else:
        a, da = samples(shape), samples(shape)
        if rtol is not None:
            a = np.pad(np.diag([4.0, 0.6, 0.3]).astype(complex), ((0, 1), (0, 0)))

        def curve(t):
            return a + t * da

    b, db = (
        samples((m if constructor is pinv else n, 2)),
        samples((m if constructor is pinv else n, 2)),
    )
    bar = jnp.asarray(samples((n, 2)))

    @jax.jit
    def f(matrix, rhs):
        return stx.compute(constructor(stx.dense(matrix), rank=rank, rtol=rtol) @ rhs)

    def reference(t):
        matrix = curve(t)
        inverse = np.linalg.pinv(matrix, rcond=rtol if rtol is not None else 1e-14)
        operator = inverse if constructor is pinv else np.eye(n) - inverse @ matrix
        return operator @ (b + t * db)

    point = jnp.asarray(a), jnp.asarray(b)
    _, tangent = jax.jvp(f, point, (da, db))
    step = 1e-6
    np.testing.assert_allclose(
        tangent, (reference(step) - reference(-step)) / (2 * step), atol=2e-8, rtol=2e-8
    )
    abar, bbar = jax.vjp(f, *point)[1](bar.conj())
    for direction in (da, samples(shape)):
        _, change = jax.jvp(f, point, (direction, db))
        np.testing.assert_allclose(
            jnp.vdot(bar, change).real,
            (jnp.sum(abar * direction) + jnp.sum(bbar * db)).real,
            atol=2e-11,
            rtol=2e-11,
        )


@pytest.mark.parametrize("cutoff", [None, 0.5])
def test_rank_boundary_tangents_and_cotangents_are_nan(cutoff):
    matrix = jnp.diag(jnp.asarray([2.0, 0 if cutoff is None else 1]))
    b = jnp.ones(2)

    def value(a):
        return stx.compute(pinv(stx.dense(a), rtol=cutoff) @ b)

    assert np.isfinite(value(matrix)).all()
    assert np.isnan(jax.jvp(value, (matrix,), (jnp.eye(2),))[1]).all()
    assert np.isnan(jax.grad(lambda a: jnp.sum(value(a)))(matrix)).all()
    query = pinv(stx.diag(jnp.array([2.0, 1e-20]))) @ b
    assert stx.compute(query, return_result=True).status == stx.Status.UNRESOLVED


def test_pytorch_complex_rank_deficient_pseudoinverse_and_projector():
    torch = pytest.importorskip("torch")
    rng = np.random.default_rng(14)
    left, right = _complex_samples(rng, (4, 2)), _complex_samples(rng, (2, 3))
    dl, dr = _complex_samples(rng, left.shape), _complex_samples(rng, right.shape)
    b, db = _complex_samples(rng, (4,)), _complex_samples(rng, (4,))
    bar = _complex_samples(rng, (3,))
    matrix = left @ right
    a = torch.tensor(matrix, requires_grad=True)
    rhs = torch.tensor(b, requires_grad=True)
    operator = stx.dense(a)
    fit = stx.compute(pinv(operator, rank=2) @ rhs, return_result=True)
    assert fit.ok
    projector = stx.compute(null_space(operator, rank=2) @ torch.tensor(bar), return_result=True)
    assert projector.ok
    np.testing.assert_allclose(fit.value.detach(), np.linalg.pinv(matrix) @ b, atol=2e-14)
    np.testing.assert_allclose(
        projector.value.detach(), bar - np.linalg.pinv(matrix) @ matrix @ bar, atol=2e-14
    )
    abar, bbar = torch.autograd.grad(fit.value, (a, rhs), grad_outputs=torch.tensor(bar))
    derivative = np.vdot(abar.numpy(), dl @ right + left @ dr) + np.vdot(bbar.numpy(), db)

    def reference(t):
        return np.vdot(bar, np.linalg.pinv((left + t * dl) @ (right + t * dr)) @ (b + t * db)).real

    step = 1e-6
    np.testing.assert_allclose(
        derivative.real, (reference(step) - reference(-step)) / (2 * step), atol=2e-8, rtol=2e-8
    )


def test_invalid_rank_and_cutoff_are_rejected_before_planning():
    a = stx.identity(2)
    for options in (
        {"rank": -1},
        {"rank": 3},
        {"rank": 1, "rtol": 0.1},
        {"rtol": -1},
        {"rtol": np.inf},
    ):
        with pytest.raises(ValueError):
            pinv(a, **options)
    with pytest.raises(TypeError, match="static nonnegative integer"):
        pinv(a, rank=1.0)


@pytest.mark.parametrize(
    *representative_cases(
        ("constructor", [pinv, null_space]),
        (
            ("shape", "rank", "rtol"),
            [((4, 2), None, None), ((2, 4), None, None), ((4, 3), 2, None), ((4, 3), None, 0.25)],
        ),
    )
)
def test_jitted_forward_and_reverse_derivatives_smoke(shape, rank, rtol, constructor):
    test_jitted_forward_and_reverse_derivatives(shape, rank, rtol, constructor)
