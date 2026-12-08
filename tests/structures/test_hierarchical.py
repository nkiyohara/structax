"""Exact hierarchical matrices, direct factors and their transformations."""

from dataclasses import replace
from importlib import import_module
from math import prod

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from support.arrays import host, native
from support.cases import representative_cases
from support.hierarchical import LIMITS, RULES, make_hodlr, make_hss, random_array

import structax as sx
from structax import kernels
from structax.backends import by_name, canonical_dtype
from structax.backends.hierarchical import register_hierarchical
from structax.structures import hierarchical
from structax.structures.hierarchical import HODLR, HSS, HSSULV, HODLRFactor, hodlr, hss, rules
from structax.structures.hierarchical import rules as hierarchical_rules

ORIENTATIONS = (
    (lambda a: a, lambda a: a),
    (lambda a: a.T, lambda a: a.T),
    (lambda a: a.H, lambda a: a.conj().T),
    (lambda a: a.conj(), lambda a: a.conj()),
)


@pytest.fixture
def double_precision():
    with jax.enable_x64():
        yield


@pytest.fixture(autouse=False)
def solvable_shapes(monkeypatch):
    # Standalone extension tests use the same whitelist entries as the Wave Gate.
    if all(rule in sx.rules.default_rules.rules for rule in hierarchical_rules):
        return
    shapes = sx.rules.shapes
    original = shapes._solvable

    def solvable(a):
        return (a,) if isinstance(a, (HODLRFactor, HSSULV)) else original(a)

    monkeypatch.setattr(shapes, "_solvable", solvable)
    monkeypatch.setattr(shapes, "solvable", replace(shapes.solvable, parts=solvable))


def compute(q):
    return sx.compute(q, limits=LIMITS, rules=RULES)


def plan(q):
    return sx.plan(q, limits=LIMITS, rules=RULES)


def close(got, want):
    np.testing.assert_allclose(got, want, rtol=2e-11, atol=2e-11)


@pytest.mark.slow
@pytest.mark.usefixtures("double_precision")
@pytest.mark.usefixtures("solvable_shapes")
@pytest.mark.parametrize("constructor,data", [(hodlr, make_hodlr), (hss, make_hss)])
@pytest.mark.parametrize(
    ("levels", "dtype", "nonuniform", "general"),
    [
        (2, np.float64, False, False),
        (3, np.complex128, False, True),
        pytest.param(4, np.complex128, True, True, marks=pytest.mark.slow),
    ],
)
def test_actions(constructor, data, levels, dtype, nonuniform, general):
    args, matrix = data(levels, dtype, nonuniform=nonuniform, general=general)
    a = constructor(*args)
    rhs = random_array(np.random.default_rng(9), (len(matrix), 3), dtype)
    assert a.shape == matrix.shape
    assert a.dtype == matrix.dtype
    for orient, ref_orient in ORIENTATIONS:
        op, dense = orient(a), ref_orient(matrix)
        answers = compute((sx.apply(op, rhs), sx.diagonal(op), sx.trace(op)))
        assert all(ans.ok for ans in answers)
        close(answers[0].value, dense @ rhs)
        close(op.matvec(rhs[:, 0]), dense @ rhs[:, 0])
        close(answers[1].value, np.diag(dense))
        close(answers[2].value, np.trace(dense))
        assert op.norm_bound() >= np.linalg.norm(dense, ord=2) * (1 - 1e-12)


@pytest.mark.usefixtures("double_precision")
@pytest.mark.usefixtures("solvable_shapes")
@pytest.mark.parametrize("constructor,data", [(hodlr, make_hodlr), (hss, make_hss)])
def test_operators_are_pytrees(constructor, data):
    args, matrix = data(1, np.float64)
    a = constructor(*args)
    rhs = jnp.arange(len(matrix), dtype=matrix.dtype)
    close(jax.jit(lambda op, x: op.matvec(x))(a, rhs), matrix @ rhs)


@pytest.mark.slow
@pytest.mark.usefixtures("double_precision")
@pytest.mark.usefixtures("solvable_shapes")
@pytest.mark.parametrize("nonuniform", [False, True])
def test_cholesky_solve_det_and_samples(nonuniform):
    args, matrix = make_hodlr(2, np.complex128, nonuniform=nonuniform)
    a = hodlr(*args)
    rhs = random_array(np.random.default_rng(3), (len(matrix), 2), np.complex128)
    key = jax.random.key(34)
    q = (
        sx.solve(a, rhs),
        sx.logdet(a),
        sx.slogdet(a),
        sx.sample(a, key, count=3),
        sx.sample(sx.inv(a), key, count=3),
    )
    planned = plan(q)
    assert "hodlr_cholesky" in planned.explain()
    assert {sx.hermitian, sx.positive_definite} <= {prop for _, prop in planned.verified}
    solve, logdet, slogdet, sample, inverse_sample = planned(q)
    assert all(np.all(x.ok) for x in (solve, logdet, slogdet, sample, inverse_sample))
    close(solve.value, np.linalg.solve(matrix, rhs))
    assert np.all(solve.diagnostics.backward_error < 1e-13)
    close(logdet.value, np.linalg.slogdet(matrix)[1])
    close(slogdet.value, np.linalg.slogdet(matrix))

    factored = sx.factor(a, serve=(sx.solve, sx.logdet, sx.sample), limits=LIMITS, rules=RULES)
    (root,) = sx.rules.shapes.root.parts(factored.form)
    assert isinstance(root, HODLRFactor)
    root_matrix = root.matvec(np.eye(len(matrix), dtype=matrix.dtype))
    close(root_matrix @ root_matrix.conj().T, matrix)
    normal = kernels.normal(key, shape=(len(matrix), 3), dtype=matrix.dtype)
    close(sample.value, root_matrix @ normal)
    close(inverse_sample.value, np.linalg.solve(root_matrix.conj().T, normal))
    transposed = compute(sx.solve(a.T, rhs))
    assert transposed.ok
    close(transposed.value, np.linalg.solve(matrix.T, rhs))


@pytest.mark.slow
@pytest.mark.usefixtures("double_precision")
@pytest.mark.usefixtures("solvable_shapes")
@pytest.mark.parametrize("general", [False, True])
@pytest.mark.parametrize("dtype", [np.float64, np.complex128])
def test_ulv_solve_and_det(general, dtype):
    args, matrix = make_hss(3, dtype, general=general, nonuniform=general)
    a = hss(*args)
    rhs = random_array(np.random.default_rng(8), (len(matrix), 2), dtype)
    q = (sx.solve(a, rhs), sx.slogdet(a), sx.logabsdet(a))
    planned = plan(q)
    assert "hss_ulv" in planned.explain()
    solve, slogdet, logabsdet = planned(q)
    assert all(np.all(result.ok) for result in (solve, slogdet, logabsdet))
    close(solve.value, np.linalg.solve(matrix, rhs))
    assert np.all(solve.diagnostics.backward_error < 1e-13)
    close(slogdet.value, np.linalg.slogdet(matrix))
    close(logabsdet.value, np.linalg.slogdet(matrix)[1])

    factored = sx.factor(a, serve=(sx.solve, sx.slogdet), limits=LIMITS, rules=RULES)
    assert isinstance(factored.form, HSSULV)
    for orient, ref_orient in ORIENTATIONS:
        op, dense = orient(factored.form), ref_orient(matrix)
        solve, determinant = compute((sx.solve(op, rhs), sx.slogdet(op)))
        assert np.all(solve.ok) and determinant.ok
        close(solve.value, np.linalg.solve(dense, rhs))
        close(determinant.value, np.linalg.slogdet(dense))


@pytest.mark.usefixtures("double_precision")
@pytest.mark.usefixtures("solvable_shapes")
def test_failed_factors():
    block = np.eye(2)
    u = np.ones((2, 1))
    indefinite = hodlr((block, block), (((u, u),),), sx.positive_definite)
    empty = u[:, :0]
    bad_promise = hodlr((block, block), ((((empty, empty), (u, u)),),), sx.positive_definite)
    for a in (indefinite, bad_promise):
        for ans in compute((sx.solve(a, np.ones(4)), sx.logdet(a))):
            assert ans.status == sx.Status.VIOLATED
            assert np.isnan(ans.value).all()

    zeros = np.zeros_like(block)
    singular = hss((block, zeros), (u, u), None, ((np.zeros((1, 1)),),))
    solve, slogdet, logabsdet = compute(
        (sx.solve(singular, np.ones(4)), sx.slogdet(singular), sx.logabsdet(singular))
    )
    assert all(answer.status == sx.Status.UNRESOLVED for answer in (solve, slogdet, logabsdet))
    assert all(np.isnan(v).all() for v in (solve.value, *slogdet.value, logabsdet.value))

    negative = hss((-block, -block), (u, u), None, ((np.zeros((1, 1)),),))
    positive_phase = compute(sx.slogdet(negative))
    assert positive_phase.ok and positive_phase.value[0] == 1
    logdet = compute(sx.logdet(sx.assume(negative, sx.positive_definite)))
    assert logdet.status == sx.Status.VIOLATED and np.isnan(logdet.value)


@pytest.mark.usefixtures("double_precision")
@pytest.mark.usefixtures("solvable_shapes")
def test_ulv_determinant_tracks_a_pivot_and_complex_phase():
    block = np.array([[0, 1j], [1, 0]])
    empty = np.empty((2, 0), dtype=complex)
    a = hss(
        (block, block.conj().T + 1j * np.eye(2)),
        (empty, empty),
        None,
        ((np.empty((0, 0), dtype=complex),),),
    )
    ref = np.block(
        [[block, np.zeros_like(block)], [np.zeros_like(block), block.conj().T + 1j * np.eye(2)]]
    )
    b = np.arange(4.0) + 1j
    solve, determinant = compute((sx.solve(a, b), sx.slogdet(a)))
    assert solve.ok and determinant.ok
    close(solve.value, np.linalg.solve(ref, b))
    close(determinant.value, np.linalg.slogdet(ref))


@pytest.mark.usefixtures("double_precision")
@pytest.mark.usefixtures("solvable_shapes")
def test_uncompressed_ulv_root_respects_form_limit():
    block = np.array([[2.0]])
    basis = np.array([[1.0]])
    a = hss((block, block), (basis, basis), None, ((basis,),))
    q = sx.solve(a, np.ones(2))
    with pytest.raises(sx.PlanningError, match="the limit is 0"):
        plan(q)
    result = sx.compute(q, rules=RULES, limits=sx.Limits(form=4))
    assert result.ok
    close(result.value, np.full(2, 1 / 3))


@pytest.mark.slow
@pytest.mark.usefixtures("double_precision")
@pytest.mark.usefixtures("solvable_shapes")
@pytest.mark.parametrize("kind", ["hodlr", "hss"])
def test_jax_derivatives(kind):
    d = jnp.array([[3.0, 0.2], [0.2, 2.0]])
    e = jnp.array([[2.0, 0.1], [0.1, 3.0]])
    v = jnp.array([[0.1], [0.3]])
    rhs = jnp.arange(1.0, 5.0)

    def structured(u):
        if kind == "hodlr":
            a = hodlr((d, e), (((u, v),),), sx.positive_definite)
        else:
            a = hss((d, e), (u, v), None, ((jnp.ones((1, 1)),),))
        positive = sx.assume(a, sx.positive_definite)
        results = compute(
            (
                sx.apply(a, rhs),
                sx.solve(a, rhs),
                sx.logdet(positive),
                sx.slogdet(a),
                sx.quad(sx.inv(a), rhs),
            )
        )
        apply, solve, logdet, slogdet, quad = (answer.value for answer in results)
        return apply, solve, logdet, slogdet[1], quad

    def reference(u):
        matrix = jnp.block([[d, u @ v.T], [v @ u.T, e]])
        inverse = jnp.linalg.solve(matrix, rhs)
        logdet = jnp.linalg.slogdet(matrix)[1]
        return matrix @ rhs, inverse, logdet, logdet, rhs @ inverse

    def scalar(fun, u):
        return sum(jnp.sum(x) for x in fun(u))

    u = jnp.array([[0.2], [-0.1]])
    direction = jnp.array([[0.3], [-0.2]])
    value, tangent = jax.jvp(structured, (u,), (direction,))
    expected, expected_tangent = jax.jvp(reference, (u,), (direction,))
    for row in (value, jax.jit(structured)(u)):
        for actual, wanted in zip(row, expected, strict=True):
            close(actual, wanted)
    for actual, wanted in zip(tangent, expected_tangent, strict=True):
        close(actual, wanted)
    close(jax.grad(lambda x: scalar(structured, x))(u), jax.grad(lambda x: scalar(reference, x))(u))


@pytest.mark.slow
@pytest.mark.usefixtures("double_precision")
@pytest.mark.usefixtures("solvable_shapes")
@pytest.mark.parametrize("constructor,data", [(hodlr, make_hodlr), (hss, make_hss)])
def test_structured_cost(constructor, data):
    args, matrix = data(6, np.float64, leaf_size=8)
    a = constructor(*args)
    n = len(matrix)
    planned = plan((sx.solve(a, np.ones(n)), sx.slogdet(a)))
    cost = planned.cost()
    work = (cost.factor, *cost.queries.values(), cost.checks)
    assert sum(w.flops for w in work) < n**3 / 3
    assert sum(w.memory for w in work) < n**2
    kernels_in_plan = [ins for ins in planned.program.body if ins.op == "matmul"]
    assert all(max(prod(x.shape) for x in ins.outputs) < n**2 for ins in kernels_in_plan)


@pytest.mark.usefixtures("double_precision")
@pytest.mark.usefixtures("solvable_shapes")
def test_uniform_hodlr_action_batches_each_level():
    levels = 4
    args, matrix = make_hodlr(levels, np.float64)
    planned = plan(sx.apply(hodlr(*args), np.ones(len(matrix))))
    products = [ins for ins in planned.program.body if ins.op == "matmul"]
    assert len(products) <= 4 * levels + 1
    assert any(len(ins.outputs[0].shape) == 3 for ins in products)


@pytest.mark.usefixtures("double_precision")
@pytest.mark.usefixtures("solvable_shapes")
def test_torch_cpu():
    torch = pytest.importorskip("torch")
    for constructor, data in ((hodlr, make_hodlr), (hss, make_hss)):
        args, matrix = data(2, np.complex128)

        def torch_array(x):
            if isinstance(x, tuple):
                return tuple(map(torch_array, x))
            return torch.from_numpy(x) if isinstance(x, np.ndarray) else x

        a = constructor(*torch_array(args))
        rhs = torch.ones((len(matrix), 2), dtype=torch.complex128)
        q = (sx.apply(a, rhs), sx.solve(a, rhs), sx.slogdet(a))
        apply, solve, det = compute(q)
        assert bool(torch.all(apply.ok)) and bool(torch.all(solve.ok)) and bool(det.ok)
        close(apply.value.numpy(), matrix @ rhs.numpy())
        close(solve.value.numpy(), np.linalg.solve(matrix, rhs.numpy()))
        close(tuple(x.numpy() for x in det.value), np.linalg.slogdet(matrix))


@pytest.fixture(autouse=False)
def hierarchical_backends():
    for name in ("numpy", "jax", "torch"):
        try:
            backend = by_name(name)
        except (ImportError, sx.Unsupported):
            continue
        register_hierarchical(backend, canonical_dtype)
    with jax.enable_x64():
        yield


def _hierarchical_compute(query):
    return sx.compute(query, limits=sx.Limits(form=0))


@pytest.mark.slow
@pytest.mark.usefixtures("hierarchical_backends")
@pytest.mark.parametrize("kind", ["hodlr", "hss"])
@pytest.mark.parametrize("dtype", [np.float64, np.complex128])
def test_selected_inverse(kind, dtype):
    builder, data = (hodlr, make_hodlr) if kind == "hodlr" else (hss, make_hss)
    args, dense = data(3, dtype)
    op = sx.assume(builder(*args), sx.positive_definite)
    rhs = np.ones(len(dense), dtype=dtype)
    queries = (sx.solve(op, rhs), sx.logdet(op), sx.diagonal(sx.inv(op)), sx.trace(sx.inv(op)))
    plan = sx.plan(queries, limits=sx.Limits(form=0))
    assert "column_loop" not in plan.explain()
    results = plan(queries)
    assert all(np.all(x.ok) for x in results)
    expected = np.linalg.inv(dense)
    for result, reference in zip(
        results,
        (expected @ rhs, np.linalg.slogdet(dense)[1], np.diag(expected), np.trace(expected)),
        strict=True,
    ):
        np.testing.assert_allclose(result.value, reference, atol=1e-10, rtol=1e-10)


@pytest.mark.usefixtures("hierarchical_backends")
def test_hss_root_samples():
    args, dense = make_hss(2, np.complex128)
    op = sx.assume(hss(*args), sx.positive_definite)
    factor = sx.factor(op, serve=(sx.solve, sx.logdet, sx.sample), limits=sx.Limits(form=0))
    (root,) = sx.rules.shapes.root.parts(factor.form)
    matrix = np.asarray(root.matvec(np.eye(len(dense), dtype=dense.dtype)))
    np.testing.assert_allclose(matrix @ matrix.conj().T, dense, atol=1e-11)
    determinant = _hierarchical_compute(sx.slogdet(root))
    np.testing.assert_allclose(determinant.value, np.linalg.slogdet(matrix), atol=1e-11)
    queries = (
        sx.sample(op, jax.random.key(8), count=4),
        sx.sample(sx.inv(op), jax.random.key(8), count=4),
    )
    for result in _hierarchical_compute(queries):
        assert result.ok


@pytest.mark.slow
@pytest.mark.usefixtures("hierarchical_backends")
@pytest.mark.parametrize("general", [False, True])
@pytest.mark.parametrize("backend", ["numpy", "jax", "torch"])
def test_general_hss_selected(general, backend):
    args, dense = make_hss(3, np.complex128, general=general, nonuniform=general)
    if backend == "torch":
        pytest.importorskip("torch")
    op = hss(*native(args, backend))
    q = (
        sx.solve(op, native(np.ones(len(dense), dtype=complex), backend)),
        sx.slogdet(op),
        sx.diagonal(sx.inv(op)),
        sx.trace(sx.inv(op)),
    )
    with sx.use_backend(backend):
        results = _hierarchical_compute(q)
    assert all(np.all(host(x.ok)) for x in results)
    inverse = np.linalg.inv(dense)
    for result, expected in zip(
        results,
        (
            inverse @ np.ones(len(dense)),
            np.linalg.slogdet(dense),
            np.diag(inverse),
            np.trace(inverse),
        ),
        strict=True,
    ):
        value = (
            tuple(host(x) for x in result.value)
            if isinstance(result.value, tuple)
            else host(result.value)
        )
        np.testing.assert_allclose(value, expected, atol=1e-10)


@pytest.mark.slow
@pytest.mark.usefixtures("hierarchical_backends")
@pytest.mark.parametrize(
    "count",
    [
        1,
        2,
        3,
        pytest.param(5, marks=pytest.mark.slow),
        pytest.param(6, marks=pytest.mark.slow),
        pytest.param(7, marks=pytest.mark.slow),
        pytest.param(9, marks=pytest.mark.slow),
        pytest.param(10, marks=pytest.mark.slow),
    ],
)
@pytest.mark.parametrize("kind", ["hodlr", "hss"])
def test_arbitrary_leaves_and_compression(count, kind):
    from structax.structures.hierarchical import hodlr_compress, hss_compress

    n = count * 3
    x = np.arange(n, dtype=float)
    dense = 4 * np.eye(n) + np.exp(-abs(x[:, None] - x[None, :]) / 5)
    builder = hodlr_compress if kind == "hodlr" else hss_compress
    with sx.use_backend("numpy"):
        op = builder(
            sx.dense(dense, sx.hermitian),
            splits=(3,) * count,
            rank=2,
            key=np.array(4),
            oversampling=2,
        )
        np.testing.assert_allclose(op.matvec(np.eye(n)), dense, atol=1e-10)
        positive = sx.assume(op, sx.positive_definite)
        shifted = sx.assume(positive + sx.diag(np.ones(n)), sx.positive_definite)
        for a, ref in ((positive, dense), (shifted, dense + np.eye(n))):
            queries = (
                sx.solve(a, np.ones(n)),
                sx.logdet(a),
                sx.slogdet(a),
                sx.diagonal(a),
                sx.diagonal(sx.inv(a)),
                sx.trace(sx.inv(a)),
                sx.sample(a, np.array(5), count=2),
            )
            results = _hierarchical_compute(queries)
            assert all(x.ok for x in results)
            expected = (
                np.linalg.solve(ref, np.ones(n)),
                np.linalg.slogdet(ref)[1],
                np.linalg.slogdet(ref),
                np.diag(ref),
                np.diag(np.linalg.inv(ref)),
                np.trace(np.linalg.inv(ref)),
            )
            for result, value in zip(results[:-1], expected, strict=True):
                np.testing.assert_allclose(result.value, value, atol=1e-9)


@pytest.mark.slow
@pytest.mark.usefixtures("hierarchical_backends")
@pytest.mark.parametrize("backend", ["numpy", "jax", "torch"])
@pytest.mark.parametrize("kind", ["hodlr", "hss"])
@pytest.mark.parametrize("dtype", [np.float64, np.complex128])
def test_backend_selected_and_covariance(backend, kind, dtype):
    if backend == "torch":
        pytest.importorskip("torch")
    builder, data = (hodlr, make_hodlr) if kind == "hodlr" else (hss, make_hss)
    args, dense = data(1, dtype)
    key = jax.random.key(42) if backend == "jax" else native(np.array(42), backend)
    with sx.use_backend(backend):
        op = sx.assume(builder(*native(args, backend)), sx.positive_definite)
        rhs = native(np.ones(len(dense), dtype=dtype), backend)
        q = (
            sx.solve(op, rhs),
            sx.logdet(op),
            sx.diagonal(sx.inv(op)),
            sx.sample(op, key, count=12000),
            sx.sample(sx.inv(op), key, count=12000),
        )
        planned = sx.plan(q, limits=sx.Limits(form=0))
        text = planned.explain()
        assert "column_loop" not in text
        results = planned(q)
        assert all(np.all(host(x.ok)) for x in results)
        inverse = np.linalg.inv(dense)
        np.testing.assert_allclose(host(results[2].value), np.diag(inverse), atol=1e-10)
        for result, covariance in ((results[3], dense), (results[4], inverse)):
            samples = host(result.value)
            np.testing.assert_allclose(
                samples @ samples.conj().T / samples.shape[1],
                covariance,
                atol=0.04 * np.max(np.diag(covariance).real),
                rtol=0.04,
            )


@pytest.mark.slow
@pytest.mark.usefixtures("hierarchical_backends")
@pytest.mark.parametrize("kind", ["hodlr", "hss", "hss_general"])
@pytest.mark.parametrize("backend", ["jax", "torch"])
@pytest.mark.parametrize("complex_values", [False, True])
def test_selected_derivative(kind, backend, complex_values):
    if backend == "jax":
        import jax.numpy as xp
    else:
        xp = pytest.importorskip("torch")
    with sx.use_backend(backend):
        d = native(np.array([[3.0, 0.2], [0.2, 2.0]]), backend)
        v = native(np.array([[0.1], [0.3]]) + (0.07j if complex_values else 0), backend)
        u = native(np.array([[0.2], [-0.1]]) + (0.04j if complex_values else 0), backend)
        if complex_values:
            d = native(np.array([[3.0, 0.2], [0.2, 2.0]], dtype=complex), backend)

        def function(u):
            if kind == "hodlr":
                op = hodlr((d, d), (((u, v),),), sx.positive_definite)
            else:
                op = hss((d, d), (u, v), None, ((native(np.ones((1, 1)), backend),),))
                if kind == "hss":
                    op = sx.assume(op, sx.positive_definite)
            return _hierarchical_compute(sx.diagonal(sx.inv(op))).value.real.sum()

        def reference(u):
            upper = u @ v.conj().T
            matrix = xp.concatenate(
                (xp.concatenate((d, upper), axis=1), xp.concatenate((upper.conj().T, d), axis=1)),
                axis=0,
            )
            return xp.linalg.inv(matrix).diagonal().real.sum()

        if backend == "jax":
            np.testing.assert_allclose(jax.jit(function)(u), reference(u), atol=1e-10)
            np.testing.assert_allclose(jax.grad(function)(u), jax.grad(reference)(u), atol=1e-9)
            direction = xp.ones_like(u)
            np.testing.assert_allclose(
                jax.jvp(function, (u,), (direction,))[1],
                jax.jvp(reference, (u,), (direction,))[1],
                atol=1e-9,
            )
        else:
            u.requires_grad_()
            actual = xp.autograd.grad(function(u), u)[0]
            expected = xp.autograd.grad(reference(u), u)[0]
            np.testing.assert_allclose(host(actual), host(expected), atol=1e-9)


@pytest.mark.usefixtures("hierarchical_backends")
@pytest.mark.parametrize("backend", ["numpy", "jax", "torch"])
def test_hss_false_pd_promise(backend):
    if backend == "torch":
        pytest.importorskip("torch")
    with sx.use_backend(backend):
        d = native(-np.eye(3), backend)
        u = native(np.ones((3, 1)), backend)
        b = native(np.zeros((1, 1)), backend)
        op = sx.assume(hss((d, d), (u, u), None, ((b,),)), sx.positive_definite)
        key = jax.random.key(0) if backend == "jax" else native(np.array(0), backend)
        for result in _hierarchical_compute(
            (sx.logdet(op), sx.diagonal(sx.inv(op)), sx.sample(op, key))
        ):
            assert int(host(result.status)) in (sx.Status.VIOLATED, sx.Status.UNRESOLVED)
            assert np.isnan(host(result.value)).all()


@pytest.mark.slow
@pytest.mark.usefixtures("hierarchical_backends")
@pytest.mark.parametrize("kind", ["hodlr", "hss"])
@pytest.mark.parametrize("backend", ["numpy", "jax", "torch"])
def test_matrix_free_compression_determinism(kind, backend):
    from structax.structures.hierarchical import hodlr_compress, hss_compress

    if backend == "torch":
        pytest.importorskip("torch")
    n = 18
    x = np.arange(n)
    phase = np.exp(0.2j * x)
    dense = (
        4 * np.eye(n)
        + phase[:, None] * np.exp(-abs(x[:, None] - x[None, :]) / 5) * phase.conj()[None, :]
    )
    builder = hodlr_compress if kind == "hodlr" else hss_compress
    with sx.use_backend(backend):
        matrix = native(dense, backend)
        key = jax.random.key(9) if backend == "jax" else native(np.array(9), backend)
        calls = []

        def action(x):
            calls.append(x.shape)
            assert len(x.shape) == 1 or x.shape[1] < n
            return matrix @ x

        op = sx.linear(action, (n, n), np.complex128, sx.hermitian, adjoint=action)
        first = builder(op, splits=(6, 6, 6), rank=2, key=key, oversampling=2)
        second = builder(op, splits=(6, 6, 6), rank=2, key=key, oversampling=2)
        identity = native(np.eye(n, dtype=complex), backend)
        np.testing.assert_allclose(host(first.matvec(identity)), dense, atol=1e-10)
        np.testing.assert_array_equal(host(first.matvec(identity)), host(second.matvec(identity)))
        assert calls


@pytest.mark.slow
@pytest.mark.usefixtures("hierarchical_backends")
@pytest.mark.parametrize("kind", ["hodlr", "hss"])
def test_shared_factor_and_cost_scaling(kind):
    builder, data = (hodlr, make_hodlr) if kind == "hodlr" else (hss, make_hss)
    costs = []
    with sx.use_backend("numpy"):
        for depth in (3, 4):
            args, dense = data(depth, np.float64, leaf_size=6)
            op = sx.assume(builder(*args), sx.positive_definite)
            base = (sx.solve(op, np.ones(len(dense))), sx.logdet(op))
            joint = (
                *base,
                sx.diagonal(sx.inv(op)),
                sx.trace(sx.inv(op)),
                sx.sample(op, np.array(4)),
            )
            base_plan = sx.plan(base, limits=sx.Limits(form=0))
            joint_plan = sx.plan(joint, limits=sx.Limits(form=0))
            for primitive in ("cholesky", "qr", "lu"):
                assert sum(i.op == primitive for i in base_plan.program.body) == sum(
                    i.op == primitive for i in joint_plan.program.body
                )
            assert "column_loop" not in sx.explain(joint, limits=sx.Limits(form=0))
            cost = sx.cost(joint, limits=sx.Limits(form=0))
            total = sum(part.flops for part in (cost.factor, *cost.queries.values(), cost.checks))
            costs.append(total)
            assert total < len(dense) ** 3
        assert costs[1] / costs[0] < (3 if kind == "hodlr" else 2.4)


@pytest.mark.usefixtures("hierarchical_backends")
@pytest.mark.parametrize(
    "count", [3, pytest.param(5, marks=pytest.mark.slow), pytest.param(10, marks=pytest.mark.slow)]
)
def test_general_unbalanced_hss(count):
    from structax.structures.hierarchical import hss_compress

    rng = np.random.default_rng(84)
    n = 6 * count
    u = (rng.normal(size=(n, 2)) + 1j * rng.normal(size=(n, 2))) / 20
    v = (rng.normal(size=(n, 2)) + 1j * rng.normal(size=(n, 2))) / 20
    dense = 3 * np.eye(n) + u @ v.conj().T
    with sx.use_backend("numpy"):
        op = hss_compress(sx.dense(dense), splits=(6,) * count, rank=2, key=np.array(8))
        np.testing.assert_allclose(op.matvec(np.eye(n)), dense, atol=1e-11)
        for a, matrix in ((op, dense), (op.T, dense.T), (op.H, dense.conj().T)):
            diagonal, trace, solve = _hierarchical_compute(
                (sx.diagonal(sx.inv(a)), sx.trace(sx.inv(a)), sx.solve(a, np.ones(n)))
            )
            assert diagonal.ok and trace.ok and solve.ok
            inverse = np.linalg.inv(matrix)
            np.testing.assert_allclose(diagonal.value, np.diag(inverse), atol=1e-11)
            np.testing.assert_allclose(trace.value, np.trace(inverse), atol=1e-11)
            np.testing.assert_allclose(solve.value, inverse @ np.ones(n), atol=1e-11)


PACKAGE = "structax.structures.hierarchical"


def test_public_exports():
    operators = import_module(PACKAGE + ".operators")
    rule_module = import_module(PACKAGE + ".rules")
    exports = {
        "HODLR",
        "HSS",
        "HODLRFactor",
        "HSSRoot",
        "HSSULV",
        "hodlr",
        "hodlr_compress",
        "hss",
        "hss_compress",
        "rules",
    }
    assert set(hierarchical.__all__) == exports
    for name in exports:
        value = getattr(hierarchical, name)
        assert value is getattr(rule_module if name == "rules" else operators, name)
    assert all(
        cls.__module__ == PACKAGE + ".operators" for cls in (HODLR, HSS, HODLRFactor, HSSULV)
    )
    assert rules == rule_module.rules


@pytest.mark.slow
@pytest.mark.parametrize("kind", ["hodlr", "hss"])
@pytest.mark.parametrize("complex_entries", [False, True])
@pytest.mark.parametrize("columns", [None, 2])
def test_direct_package_solve_and_logdet(kind, complex_entries, columns):
    with jax.enable_x64():
        left = np.array([[4.0, 0.2], [0.2, 3.0]])
        right = np.array([[3.0, -0.1], [-0.1, 5.0]])
        u = np.array([[0.2], [-0.1]])
        v = np.array([[0.3], [0.1]])
        if complex_entries:
            u = u + 0.1j
            v = v - 0.2j
        upper = u @ v.conj().T
        dense = np.block([[left, upper], [upper.conj().T, right]])
        if kind == "hodlr":
            operator = hodlr((left, right), (((u, v),),), sx.positive_definite)
        else:
            operator = hss(
                (left, right),
                (u, v),
                None,
                ((np.ones((1, 1)),),),
                (),
                None,
                sx.positive_definite,
            )
        rhs = np.arange(1.0, 5.0) if columns is None else np.arange(1.0, 9.0).reshape(4, 2)
        if complex_entries:
            rhs = rhs + 0.3j
        queries = (sx.solve(operator, rhs), sx.logdet(operator), sx.slogdet(operator))
        planned = sx.plan(queries, limits=sx.Limits(form=0))
        assert (
            "hodlr_cholesky" in planned.explain()
            if kind == "hodlr"
            else ("hss_cholesky" in planned.explain() or "hss_ulv" in planned.explain())
        )
        solution, logdet, slogdet = planned(queries)
        assert all(np.all(answer.ok) for answer in (solution, logdet, slogdet))
        np.testing.assert_allclose(
            solution.value, np.linalg.solve(dense, rhs), rtol=1e-12, atol=1e-12
        )
        phase, magnitude = np.linalg.slogdet(dense)
        np.testing.assert_allclose(logdet.value, magnitude, rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(slogdet.value, (phase, magnitude), rtol=1e-12, atol=1e-12)


@pytest.mark.usefixtures("double_precision")
@pytest.mark.usefixtures("solvable_shapes")
@pytest.mark.parametrize(
    *representative_cases(
        (
            ("levels", "dtype", "nonuniform", "general"),
            [
                (2, np.float64, False, False),
                (3, np.complex128, False, True),
                pytest.param(4, np.complex128, True, True, marks=pytest.mark.slow),
            ],
        ),
        ("constructor,data", [(hodlr, make_hodlr), (hss, make_hss)]),
    )
)
def test_actions_smoke(constructor, data, levels, dtype, nonuniform, general):
    test_actions(constructor, data, levels, dtype, nonuniform, general)


@pytest.mark.usefixtures("double_precision")
@pytest.mark.usefixtures("solvable_shapes")
@pytest.mark.parametrize(
    *representative_cases(("dtype", [np.float64, np.complex128]), ("general", [False, True]))
)
def test_ulv_solve_and_det_smoke(general, dtype):
    test_ulv_solve_and_det(general, dtype)


@pytest.mark.usefixtures("hierarchical_backends")
@pytest.mark.parametrize(
    *representative_cases(("dtype", [np.float64, np.complex128]), ("kind", ["hodlr", "hss"]))
)
def test_selected_inverse_smoke(kind, dtype):
    test_selected_inverse(kind, dtype)


@pytest.mark.usefixtures("hierarchical_backends")
@pytest.mark.parametrize(
    *representative_cases(("backend", ["numpy", "jax", "torch"]), ("general", [False, True]))
)
def test_general_hss_selected_smoke(general, backend):
    test_general_hss_selected(general, backend)


@pytest.mark.usefixtures("hierarchical_backends")
@pytest.mark.parametrize(
    *representative_cases(
        ("kind", ["hodlr", "hss"]),
        (
            "count",
            [
                1,
                2,
                3,
                pytest.param(5, marks=pytest.mark.slow),
                pytest.param(6, marks=pytest.mark.slow),
                pytest.param(7, marks=pytest.mark.slow),
                pytest.param(9, marks=pytest.mark.slow),
                pytest.param(10, marks=pytest.mark.slow),
            ],
        ),
    )
)
def test_arbitrary_leaves_and_compression_smoke(count, kind):
    test_arbitrary_leaves_and_compression(count, kind)


@pytest.mark.usefixtures("hierarchical_backends")
@pytest.mark.parametrize(
    *representative_cases(
        ("dtype", [np.float64, np.complex128]),
        ("kind", ["hodlr", "hss"]),
        ("backend", ["numpy", "jax", "torch"]),
    )
)
def test_backend_selected_and_covariance_smoke(backend, kind, dtype):
    test_backend_selected_and_covariance(backend, kind, dtype)


@pytest.mark.usefixtures("hierarchical_backends")
@pytest.mark.parametrize(
    *representative_cases(
        ("complex_values", [False, True]),
        ("backend", ["jax", "torch"]),
        ("kind", ["hodlr", "hss", "hss_general"]),
    )
)
def test_selected_derivative_smoke(kind, backend, complex_values):
    test_selected_derivative(kind, backend, complex_values)


@pytest.mark.usefixtures("hierarchical_backends")
@pytest.mark.parametrize(
    *representative_cases(("backend", ["numpy", "jax", "torch"]), ("kind", ["hodlr", "hss"]))
)
def test_matrix_free_compression_determinism_smoke(kind, backend):
    test_matrix_free_compression_determinism(kind, backend)


@pytest.mark.usefixtures("double_precision")
@pytest.mark.usefixtures("solvable_shapes")
@pytest.mark.parametrize(*representative_cases(("nonuniform", [False, True])))
def test_cholesky_solve_det_and_samples_smoke(nonuniform):
    test_cholesky_solve_det_and_samples(nonuniform)


@pytest.mark.usefixtures("double_precision")
@pytest.mark.usefixtures("solvable_shapes")
@pytest.mark.parametrize(*representative_cases(("kind", ["hodlr", "hss"]), count=None))
def test_jax_derivatives_smoke(kind):
    test_jax_derivatives(kind)


@pytest.mark.usefixtures("double_precision")
@pytest.mark.usefixtures("solvable_shapes")
@pytest.mark.parametrize(
    *representative_cases(("constructor,data", [(hodlr, make_hodlr), (hss, make_hss)]))
)
def test_structured_cost_smoke(constructor, data):
    test_structured_cost(constructor, data)


@pytest.mark.usefixtures("hierarchical_backends")
@pytest.mark.parametrize(*representative_cases(("kind", ["hodlr", "hss"]), count=None))
def test_shared_factor_and_cost_scaling_smoke(kind):
    test_shared_factor_and_cost_scaling(kind)


@pytest.mark.parametrize(
    *representative_cases(
        ("columns", [None, 2]), ("complex_entries", [False, True]), ("kind", ["hodlr", "hss"])
    )
)
def test_direct_package_solve_and_logdet_smoke(kind, complex_entries, columns):
    test_direct_package_solve_and_logdet(kind, complex_entries, columns)
