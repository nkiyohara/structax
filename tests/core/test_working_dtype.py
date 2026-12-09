"""Operation precision, boundary dtypes, and derivatives across all backends."""

from dataclasses import FrozenInstanceError

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import structax as stx
from structax.queries import promoted_working_dtype

WIDE = stx.Limits(working_dtype="float64")


@pytest.fixture(params=("numpy", "jax", "torch"))
def backend(request):
    name = request.param
    if name == "torch":
        torch = pytest.importorskip("torch")
    with jax.enable_x64(), stx.use_backend(name):
        if name == "torch":
            yield name, torch.tensor
        else:
            yield name, np.asarray if name == "numpy" else jnp.asarray


def host(value):
    if hasattr(value, "detach"):
        return value.detach().numpy()
    return np.asarray(value)


def problem(complex=False):
    rng = np.random.default_rng(2)
    q, _ = np.linalg.qr(rng.normal(size=(8, 8)))
    a = (q * np.geomspace(1, 1e-6, 8)) @ q.T
    b = rng.normal(size=8)
    if complex:
        phase = np.exp(1j * np.arange(8))
        a = phase[:, None] * a * phase.conj()[None, :]
        b = b + 1j * rng.normal(size=8)
    dtype = "complex64" if complex else "float32"
    a, b = a.astype(dtype), b.astype(dtype)
    wide = "complex128" if complex else "float64"
    return a, b, np.linalg.solve(a.astype(wide), b.astype(wide))


@pytest.mark.parametrize("complex", (False, True))
def test_elevated_solve_and_checks(backend, complex):
    _, array = backend
    a, b, reference = problem(complex)
    assert 5e5 < np.linalg.cond(a) < 2e6
    query = stx.solve(stx.dense(array(a)), array(b))
    ordinary = stx.compute(query, return_result=True)
    planned = stx.plan(query, limits=WIDE)
    result = planned(query, return_result=True)
    assert bool(result.ok)
    assert host(result.value).dtype == a.dtype
    np.testing.assert_allclose(host(result.value), reference, rtol=8e-8, atol=0.02)
    if bool(ordinary.ok):
        assert np.linalg.norm(host(ordinary.value) - reference) > 30 * np.linalg.norm(
            host(result.value) - reference
        )
    assert float(result.diagnostics.backward_error) < 1e-14
    working = planned._assembled.working
    expected = np.dtype("complex128" if complex else "float64")
    assert all(v.dtype == expected for v in working.program.inputs)
    assert any(ins.op == "astype" for ins in planned._program.body)
    assert planned._program.results[0].value.dtype == a.dtype
    assert planned.cost().factor.flops > 0


@pytest.mark.parametrize("target", ("float32", "complex128"))
def test_wider_inputs_and_explicit_complex_precision(backend, target):
    _, array = backend
    dtype = "float64" if target == "float32" else "float32"
    a = array(np.array([[3, 1], [1, 2]], dtype=dtype))
    b = array(np.array([1, 2], dtype=dtype))
    query = stx.solve(stx.dense(a), b)
    planned = stx.plan(query, limits=stx.Limits(working_dtype=target))
    result = planned(query, return_result=True)
    assert bool(result.ok)
    assert host(result.value).dtype == np.dtype(dtype)
    np.testing.assert_allclose(host(result.value), [0, 1], atol=1e-14)
    working = planned._assembled.working.program
    assert working.inputs[0].dtype == np.dtype("float64" if target == "float32" else target)


@pytest.mark.parametrize("name", ("jax", "torch"))
@pytest.mark.parametrize("complex", (False, True))
def test_both_ad_directions_retain_unrounded_answers(name, complex):
    if name == "torch":
        torch = pytest.importorskip("torch")
    a, b, x = problem(complex)
    rng = np.random.default_rng(13)
    da = (rng.normal(size=a.shape) * 1e-5).astype(a.dtype)
    db = rng.normal(size=b.shape).astype(b.dtype)
    seed = rng.normal(size=b.shape).astype(b.dtype)
    wide = np.complex128 if complex else np.float64
    a64, b64 = a.astype(wide), b.astype(wide)
    tangent_ref = np.linalg.solve(a64, db.astype(wide) - da.astype(wide) @ x)

    def solve(a, b):
        return stx.compute(stx.solve(stx.dense(a), b), limits=WIDE)

    with jax.enable_x64(), stx.use_backend(name):
        if name == "jax":
            inputs = tuple(map(jnp.asarray, (a, b)))
            directions = tuple(map(jnp.asarray, (da, db)))
            value, tangent = jax.jit(lambda a, b, da, db: jax.jvp(solve, (a, b), (da, db)))(
                *inputs, *directions
            )
            gradients = jax.jit(
                jax.grad(lambda a, b: jnp.real(jnp.vdot(seed, solve(a, b))), (0, 1))
            )(*inputs)
            references = jax.grad(
                lambda a, b: jnp.real(jnp.vdot(seed, jnp.linalg.solve(a, b))), (0, 1)
            )(jnp.asarray(a64), jnp.asarray(b64))
        else:
            inputs = tuple(torch.tensor(v, requires_grad=True) for v in (a, b))
            directions = tuple(torch.tensor(v) for v in (da, db))
            value, tangent = torch.func.jvp(solve, inputs, directions)
            loss = torch.vdot(torch.tensor(seed), solve(*inputs)).real
            loss.backward()
            gradients = tuple(v.grad for v in inputs)
            reference_inputs = tuple(torch.tensor(v, requires_grad=True) for v in (a64, b64))
            reference_loss = torch.vdot(
                torch.tensor(seed.astype(wide)), torch.linalg.solve(*reference_inputs)
            ).real
            references = torch.autograd.grad(reference_loss, reference_inputs)
        assert host(value).dtype == host(tangent).dtype == a.dtype
        np.testing.assert_allclose(host(tangent), tangent_ref, rtol=2e-7, atol=0.1)
        for gradient, reference, original in zip(gradients, references, (a, b), strict=True):
            assert host(gradient).dtype == original.dtype
            np.testing.assert_allclose(host(gradient), host(reference), rtol=2e-7, atol=0.1)


def test_selection_coordinates_and_random_keys_stay_discrete(backend):
    name, array = backend
    indices = array(np.array([2, 0], dtype="int32"))
    values = array(np.array([1, 2, 3], dtype="float32"))
    query = stx.select(indices, 3) @ values
    planned = stx.plan(query, limits=WIDE)
    result = planned(query, return_result=True)
    assert bool(result.ok)
    np.testing.assert_array_equal(host(result.value), [3, 1])
    discrete = [v for v in planned._program.inputs if v.dtype.kind in "iu"]
    assert discrete
    assert not any(
        ins.op == "astype" and ins.inputs[0] in discrete and ins.outputs[0].dtype.kind in "fc"
        for ins in planned._program.body
    )
    key = jax.random.key(4) if name == "jax" else array(np.array(4, dtype="int64"))
    query = stx.sample(stx.diag(values, stx.positive_definite), key)
    planned = stx.plan(query, limits=WIDE)
    keys = [v for v in planned._program.inputs if v.dtype == "key"]
    assert keys
    assert not any(ins.op == "astype" and ins.inputs[0] in keys for ins in planned._program.body)
    result = planned(query, return_result=True)
    assert bool(result.ok)
    assert host(result.value).dtype == np.float32


def test_cast_back_overflow_is_checked_even_without_residual_checks(backend):
    _, array = backend
    query = stx.solve(
        stx.diag(array(np.array([1e-20], dtype="float32"))),
        array(np.array([1e20], dtype="float32")),
    )
    with np.errstate(over="ignore"):
        result = stx.compute(query, limits=WIDE, check=False, return_result=True)
    assert not bool(result.ok)
    assert np.isnan(host(result.value)).all()


@pytest.mark.parametrize("target", ("float64", "complex128"))
def test_jax_requires_x64_at_plan_time(target):
    with jax.enable_x64(False), stx.use_backend("jax"):
        query = stx.solve(stx.diag(jnp.ones(3, dtype=jnp.float32)), jnp.ones(3, dtype=jnp.float32))
        with pytest.raises(stx.PlanningError, match="jax_enable_x64"):
            stx.plan(query, limits=stx.Limits(working_dtype=target))


@pytest.mark.parametrize("invalid", ("int32", "bool", "invalid", np.int64, object, "float128", 3))
def test_limits_reject_invalid_working_dtype(invalid):
    with pytest.raises(ValueError, match="working_dtype.*floating or complex"):
        stx.Limits(working_dtype=invalid)


@pytest.mark.parametrize("value", ("float64", np.float64, np.dtype("float64"), float))
def test_limits_normalized_frozen_hashable(value):
    limits = stx.Limits(working_dtype=value)
    assert limits.working_dtype == "float64"
    assert limits == WIDE and hash(limits) == hash(WIDE)
    assert limits != stx.Limits()
    with pytest.raises(FrozenInstanceError):
        limits.working_dtype = "float32"


@pytest.mark.parametrize(
    "base,target,expected",
    (
        ("float32", None, "float32"),
        ("float16", "float64", "float64"),
        ("bfloat16", "float64", "float64"),
        ("int32", "float64", "float64"),
        ("complex64", "float64", "complex128"),
        ("float64", "float32", "float64"),
        ("float32", "complex128", "complex128"),
    ),
)
def test_kind_preserving_promotion(base, target, expected):
    assert np.dtype(promoted_working_dtype(np.dtype(base), target)) == np.dtype(expected)


def test_working_dtype_separates_plan_cache_keys():
    with stx.use_backend("numpy"):
        query = stx.solve(stx.diag(np.ones(2, dtype="float32")), np.ones(2, dtype="float32"))
        ordinary = stx.plan(query)
        elevated = stx.plan(query, limits=WIDE)
        assert ordinary is not elevated
        assert elevated is stx.plan(query, limits=stx.Limits(working_dtype=np.float64))


def test_joint_queries_factors_and_sparse_coordinates(backend):
    _, array = backend
    a = array(np.array([[3, 1], [1, 2]], dtype="float32"))
    b = array(np.array([1, 2], dtype="float32"))
    operator = stx.dense(a, stx.positive_definite)
    queries = (stx.solve(operator, b), stx.logdet(operator), stx.slogdet(operator))
    planned = stx.plan(queries, limits=WIDE)
    solve, logdet, slogdet = planned(queries, return_result=True)
    assert all(bool(result.ok) for result in (solve, logdet, slogdet))
    for value in (solve.value, logdet.value, *slogdet.value):
        assert host(value).dtype == np.float32
    np.testing.assert_allclose(host(logdet.value), np.log(5), rtol=1e-7)
    np.testing.assert_allclose(host(slogdet.value[1]), np.log(5), rtol=1e-7)
    factored = stx.factor(operator, limits=WIDE)
    result = stx.compute(stx.solve(factored, b), limits=WIDE, return_result=True)
    assert bool(result.ok)
    np.testing.assert_allclose(host(result.value), [0, 1], atol=1e-7)

    values = array(np.array([2, 3, 4], dtype="float32"))
    rows = array(np.array([0, 1, 2], dtype="int32"))
    cols = array(np.array([2, 0, 1], dtype="int32"))
    query = stx.sparse(values, rows, cols, (3, 3)) @ values
    planned = stx.plan(query, limits=WIDE)
    result = planned(query, return_result=True)
    assert bool(result.ok)
    np.testing.assert_array_equal(host(result.value), [8, 6, 12])
    assert all(v.dtype.kind in "iu" for v in planned._assembled.working.program.inputs[1:3])


@pytest.mark.parametrize("name", ("jax", "torch"))
def test_real_derivatives_with_explicit_complex_working_dtype(name):
    if name == "torch":
        torch = pytest.importorskip("torch")
    limits = stx.Limits(working_dtype="complex128")

    def loss(d):
        return stx.compute(stx.logdet(stx.diag(d, stx.positive_definite)), limits=limits)

    with jax.enable_x64(), stx.use_backend(name):
        if name == "jax":
            d = jnp.array([2, 3], dtype=jnp.float32)
            gradient = jax.grad(loss)(d)
            value, tangent = jax.jvp(loss, (d,), (jnp.ones_like(d),))
        else:
            d = torch.tensor([2, 3], dtype=torch.float32, requires_grad=True)
            value, tangent = torch.func.jvp(loss, (d,), (torch.ones_like(d),))
            loss(d).backward()
            gradient = d.grad
        assert host(value).dtype == host(tangent).dtype == host(gradient).dtype == np.float32
        np.testing.assert_allclose(host(gradient), [1 / 2, 1 / 3], rtol=1e-7)
        np.testing.assert_allclose(host(tangent), 5 / 6, rtol=1e-7)


def test_resource_caps_keep_public_bindings_and_derivative_limits():
    with stx.use_backend("numpy"):
        query = stx.solve(stx.dense(np.eye(3, dtype="float32")), np.ones(3, dtype="float32"))
        limits = stx.Limits(working_dtype="float64", memory=10000, flops=10000)
        planned = stx.plan(query, limits=limits)
        assert planned._graph.inputs == planned._program.inputs
        assert planned._assembled.working.graph.limits == limits
        assert bool(planned(query, return_result=True).ok)
        with pytest.raises(stx.PlanningError):
            stx.plan(query, limits=stx.Limits(working_dtype="float64", flops=1))


@pytest.mark.parametrize("complex", (False, True))
def test_elevated_contraction_solve_and_residual(backend, complex):
    _, array = backend
    a, b, reference = problem(complex)
    op = stx.einsum("ij->ij", array(a))
    result = stx.compute(stx.solve(op, array(b)), limits=WIDE, return_result=True)
    assert bool(result.ok) and host(result.value).dtype == a.dtype
    assert host(result.diagnostics.backward_error).dtype == np.float64
    np.testing.assert_allclose(host(result.value), reference, rtol=8e-8, atol=0.02)
    assert float(result.diagnostics.backward_error) < 1e-14


def test_contraction_budget_includes_optional_residual():
    with stx.use_backend("numpy"):
        q = stx.solve(stx.einsum("ij->ij", np.eye(2)), np.ones(2))
        cheap, checked = (stx.cost(q, check=c) for c in (False, True))
        assert checked.checks.flops > cheap.checks.flops
        total = (
            cheap.factor.flops + sum(w.flops for w in cheap.queries.values()) + cheap.checks.flops
        )
        budget = int(np.ceil(float(total)))
        np.testing.assert_array_equal(
            stx.compute(q, check=False, limits=stx.Limits(flops=budget)), 1
        )
        with pytest.raises(stx.PlanningError):
            stx.plan(q, check=True, limits=stx.Limits(flops=budget))


def test_direct_relational_executable_respects_working_precision():
    from structax.egraph import EGraph, make_runner
    from structax.egraph.lower import lower_query

    with stx.use_backend("numpy"):
        a, b, reference = problem()
        graph = EGraph()
        root = lower_query(graph, stx.solve(stx.einsum("ij->ij", a), b))
        (result,) = make_runner(graph, root, WIDE)()
        np.testing.assert_allclose(result.unwrap(), reference, rtol=8e-8, atol=0.02)
        assert result.value.dtype == np.float32
        assert result.diagnostics.backward_error.dtype == np.float64


def test_relational_precision_boundary_checks_cast_overflow_and_jax_configuration():
    with stx.use_backend("numpy"), np.errstate(over="ignore"):
        a = stx.einsum("ij->ij", np.array([[1e-20]], dtype="f"))
        q = stx.solve(a, np.array([1e20], dtype="f"))
        result = stx.compute(q, limits=WIDE, check=False, return_result=True)
        assert result.status == stx.Status.UNRESOLVED and np.isnan(result.value).all()
    with jax.enable_x64(False):
        q = stx.einsum("i->i", jnp.ones(2, dtype="f"))
        with pytest.raises(stx.PlanningError, match="jax_enable_x64"):
            stx.plan(q, limits=WIDE)
