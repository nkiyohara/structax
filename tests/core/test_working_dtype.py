"""Operation precision, boundary dtypes, and derivatives across all backends."""

from dataclasses import FrozenInstanceError

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from support.arrays import to_host_array

import structax as stx
from structax.checks import solve_tolerance, tolerance
from structax.queries import promoted_working_dtype

WIDE = stx.Limits(working_dtype="float64")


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
    array = backend.array
    a, b, reference = problem(complex)
    assert 5e5 < np.linalg.cond(a) < 2e6
    query = stx.solve(stx.dense(array(a)), array(b))
    ordinary = stx.results(query)
    planned = stx.plan(query, limits=WIDE)
    result = planned.results(query)
    assert bool(result.ok)
    assert to_host_array(result.value).dtype == a.dtype
    np.testing.assert_allclose(to_host_array(result.value), reference, rtol=8e-8, atol=0.02)
    if bool(ordinary.ok):
        assert np.linalg.norm(to_host_array(ordinary.value) - reference) > 30 * np.linalg.norm(
            to_host_array(result.value) - reference
        )
    returned = to_host_array(result.value).astype(reference.dtype)
    residual = b.astype(reference.dtype) - a.astype(reference.dtype) @ returned
    expected = np.linalg.norm(residual) / (
        np.max(np.abs(a.astype(reference.dtype))) * np.linalg.norm(returned)
        + np.linalg.norm(b.astype(reference.dtype))
    )
    assert expected > 1e-14
    np.testing.assert_allclose(float(result.diagnostics.backward_error), expected, rtol=1e-6)
    working = planned._assembled.working
    expected = np.dtype("complex128" if complex else "float64")
    assert all(v.dtype == expected for v in working.program.inputs)
    assert any(ins.op == "astype" for ins in planned._program.body)
    assert planned._program.results[0].value.dtype == a.dtype
    assert planned.cost().factor.flops > 0


@pytest.mark.parametrize("target", ("float32", "complex128"))
def test_wider_inputs_and_explicit_complex_precision(backend, target):
    array = backend.array
    dtype = "float64" if target == "float32" else "float32"
    a = array(np.array([[3, 1], [1, 2]], dtype=dtype))
    b = array(np.array([1, 2], dtype=dtype))
    query = stx.solve(stx.dense(a), b)
    planned = stx.plan(query, limits=stx.Limits(working_dtype=target))
    result = planned.results(query)
    assert bool(result.ok)
    assert to_host_array(result.value).dtype == np.dtype(dtype)
    np.testing.assert_allclose(to_host_array(result.value), [0, 1], atol=1e-14)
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
        assert to_host_array(value).dtype == to_host_array(tangent).dtype == a.dtype
        np.testing.assert_allclose(to_host_array(tangent), tangent_ref, rtol=2e-7, atol=0.1)
        for gradient, reference, original in zip(gradients, references, (a, b), strict=True):
            assert to_host_array(gradient).dtype == original.dtype
            np.testing.assert_allclose(
                to_host_array(gradient), to_host_array(reference), rtol=2e-7, atol=0.1
            )


def test_selection_coordinates_and_random_keys_stay_discrete(backend):
    name, array = backend.name, backend.array
    indices = array(np.array([2, 0], dtype="int32"))
    values = array(np.array([1, 2, 3], dtype="float32"))
    query = stx.selection(indices, 3) @ values
    planned = stx.plan(query, limits=WIDE)
    result = planned.results(query)
    assert bool(result.ok)
    np.testing.assert_array_equal(to_host_array(result.value), [3, 1])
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
    result = planned.results(query)
    assert bool(result.ok)
    assert to_host_array(result.value).dtype == np.float32


def test_cast_back_overflow_is_checked_even_without_residual_checks(backend):
    array = backend.array
    query = stx.solve(
        stx.diag(array(np.array([1e-20], dtype="float32"))),
        array(np.array([1e20], dtype="float32")),
    )
    with np.errstate(over="ignore"):
        result = stx.results(query, limits=WIDE, verify_residuals=False)
    assert not bool(result.ok)
    assert np.isnan(to_host_array(result.value)).all()


@pytest.mark.usefixtures("jax_x64_disabled")
@pytest.mark.parametrize("target", ("float64", "complex128"))
def test_jax_requires_x64_at_plan_time(target):
    with stx.use_backend("jax"):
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
    array = backend.array
    a = array(np.array([[3, 1], [1, 2]], dtype="float32"))
    b = array(np.array([1, 2], dtype="float32"))
    operator = stx.dense(a, stx.positive_definite)
    queries = (stx.solve(operator, b), stx.logdet(operator), stx.slogdet(operator))
    planned = stx.plan(queries, limits=WIDE)
    solve, logdet, slogdet = planned.results(queries)
    assert all(bool(result.ok) for result in (solve, logdet, slogdet))
    for value in (solve.value, logdet.value, *slogdet.value):
        assert to_host_array(value).dtype == np.float32
    np.testing.assert_allclose(to_host_array(logdet.value), np.log(5), rtol=1e-7)
    np.testing.assert_allclose(to_host_array(slogdet.value[1]), np.log(5), rtol=1e-7)
    factored = stx.factor(operator, limits=WIDE)
    result = stx.results(stx.solve(factored, b), limits=WIDE)
    assert bool(result.ok)
    np.testing.assert_allclose(to_host_array(result.value), [0, 1], atol=1e-7)

    values = array(np.array([2, 3, 4], dtype="float32"))
    rows = array(np.array([0, 1, 2], dtype="int32"))
    cols = array(np.array([2, 0, 1], dtype="int32"))
    query = stx.sparse(values, rows, cols, (3, 3)) @ values
    planned = stx.plan(query, limits=WIDE)
    result = planned.results(query)
    assert bool(result.ok)
    np.testing.assert_array_equal(to_host_array(result.value), [8, 6, 12])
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
        assert (
            to_host_array(value).dtype
            == to_host_array(tangent).dtype
            == to_host_array(gradient).dtype
            == np.float32
        )
        np.testing.assert_allclose(to_host_array(gradient), [1 / 2, 1 / 3], rtol=1e-7)
        np.testing.assert_allclose(to_host_array(tangent), 5 / 6, rtol=1e-7)


def test_resource_caps_keep_public_bindings_and_derivative_limits():
    with stx.use_backend("numpy"):
        query = stx.solve(stx.dense(np.eye(3, dtype="float32")), np.ones(3, dtype="float32"))
        limits = stx.Limits(working_dtype="float64", max_stored_entries=10000, max_flops=10000)
        planned = stx.plan(query, limits=limits)
        assert planned._graph.inputs == planned._program.inputs
        assert planned._assembled.working.graph.limits == limits
        assert bool(planned.results(query).ok)
        with pytest.raises(stx.PlanningError):
            stx.plan(query, limits=stx.Limits(working_dtype="float64", max_flops=1))


@pytest.mark.parametrize("complex", (False, True))
def test_elevated_contraction_solve_and_residual(backend, complex):
    array = backend.array
    a, b, reference = problem(complex)
    op = stx.einsum("ij->ij", array(a))
    result = stx.results(stx.solve(op, array(b)), limits=WIDE)
    assert bool(result.ok) and to_host_array(result.value).dtype == a.dtype
    assert to_host_array(result.diagnostics.backward_error).dtype == np.float64
    np.testing.assert_allclose(to_host_array(result.value), reference, rtol=8e-8, atol=0.02)
    returned = to_host_array(result.value).astype(reference.dtype)
    residual = b.astype(reference.dtype) - a.astype(reference.dtype) @ returned
    expected = np.linalg.norm(residual) / (
        np.max(np.abs(a.astype(reference.dtype))) * np.linalg.norm(returned)
        + np.linalg.norm(b.astype(reference.dtype))
    )
    assert expected > 1e-14
    np.testing.assert_allclose(float(result.diagnostics.backward_error), expected, rtol=1e-6)


def test_contraction_budget_includes_optional_residual():
    with stx.use_backend("numpy"):
        q = stx.solve(stx.einsum("ij->ij", np.eye(2)), np.ones(2))
        cheap, checked = (stx.cost(q, verify_residuals=c) for c in (False, True))
        assert checked.checks.flops > cheap.checks.flops
        total = (
            cheap.factor.flops + sum(w.flops for w in cheap.queries.values()) + cheap.checks.flops
        )
        budget = int(np.ceil(float(total)))
        np.testing.assert_array_equal(
            stx.compute(q, verify_residuals=False, limits=stx.Limits(max_flops=budget)), 1
        )
        with pytest.raises(stx.PlanningError):
            stx.plan(q, verify_residuals=True, limits=stx.Limits(max_flops=budget))


def test_direct_network_executable_respects_working_precision():
    with stx.use_backend("numpy"):
        a, b, reference = problem()
        query = stx.solve(stx.einsum("ij->ij", a), b)
        plan = stx.plan(query, limits=WIDE)
        result = plan.results(query)
        np.testing.assert_allclose(result.unwrap(), reference, rtol=8e-8, atol=0.02)
        assert result.value.dtype == np.float32
        assert result.diagnostics.backward_error.dtype == np.float64


@pytest.mark.usefixtures("jax_x64_disabled")
def test_network_precision_boundary_checks_cast_overflow_and_jax_configuration():
    with stx.use_backend("numpy"), np.errstate(over="ignore"):
        a = stx.einsum("ij->ij", np.array([[1e-20]], dtype="f"))
        q = stx.solve(a, np.array([1e20], dtype="f"))
        result = stx.results(q, limits=WIDE, verify_residuals=False)
        assert result.status == stx.Status.UNRESOLVED and np.isnan(result.value).all()
    q = stx.einsum("i->i", jnp.ones(2, dtype="f"))
    with pytest.raises(stx.PlanningError, match="jax_enable_x64"):
        stx.plan(q, limits=WIDE)


def test_public_solve_rechecks_underflow_column_by_column(backend):
    d = backend.array(np.array([1e30], dtype=np.float32))
    b = backend.array(np.array([[1e-20, 1e30]], dtype=np.float32))
    q = stx.solve(stx.diag(d), b)
    r = stx.results(q, limits=WIDE)
    np.testing.assert_array_equal(to_host_array(r.status), [stx.Status.UNRESOLVED, stx.Status.OK])
    np.testing.assert_array_equal(to_host_array(r.value), [[np.nan, 1.0]])
    np.testing.assert_array_equal(to_host_array(r.diagnostics.backward_error), [1.0, 0.0])
    np.testing.assert_array_equal(
        to_host_array(r.diagnostics.residual_norm), [float(np.float32(1e-20)), 0.0]
    )


@pytest.mark.parametrize("n", (127, 128, 129))
def test_rounded_zero_fails_even_when_the_dimension_budget_reaches_one(backend, n):
    d = np.full(n, 4096, np.float16)
    b = np.zeros((n, 2), np.float16)
    b[0] = [1, 2**-14]
    query = stx.solve(stx.diag(backend.array(d)), backend.array(b))
    result = stx.results(query, limits=stx.Limits(working_dtype="float32"))

    # The exact first entries are 2^-12 and 2^-26. Only the second rounds to zero.
    np.testing.assert_array_equal(
        to_host_array(result.status), [stx.Status.OK, stx.Status.UNRESOLVED]
    )
    expected = np.zeros_like(b)
    expected[0, 0] = 2**-12
    expected[:, 1] = np.nan
    np.testing.assert_array_equal(to_host_array(result.value), expected, strict=True)
    np.testing.assert_array_equal(to_host_array(result.diagnostics.backward_error), [0, 1])
    np.testing.assert_array_equal(to_host_array(result.diagnostics.residual_norm), [0, 2**-14])


@pytest.mark.parametrize("n", (127, 128, 129))
def test_large_solve_accepts_normal_rounding_but_rejects_partial_underflow(n):
    d = np.full(n, 3 * 1024, np.float16)
    b = np.zeros((n, 2), np.float16)
    b[0] = [1024, 2**-13]
    with stx.use_backend("numpy"):
        result = stx.results(stx.solve(stx.diag(d), b), limits=stx.Limits(working_dtype="float32"))

    # 1/3 rounds to 1365/4096. The other column rounds from 2/3 of the
    # smallest subnormal to one subnormal, giving a backward error of 1/5.
    np.testing.assert_array_equal(result.status, [stx.Status.OK, stx.Status.UNRESOLVED])
    assert result.value[0, 0] == 1365 / 4096
    assert np.isnan(result.value[:, 1]).all()
    np.testing.assert_allclose(result.diagnostics.backward_error, [1 / 8191, 1 / 5], rtol=1e-7)


def test_float32_solve_tolerance_at_the_first_vacuous_budget():
    n = 2**20
    before, at, after = (solve_tolerance(k, np.float32) for k in (n - 1, n, n + 1))
    assert tolerance(n, np.float32) == 1
    # All three real thresholds round to the same float32.
    assert before == at == after == float(np.float32(1 / (1 + 2**11.5)))
    assert 4 * np.finfo(np.float32).eps < at < 2**-11.5


def test_float16_solve_tolerance_is_monotone_and_never_rounds_to_one():
    cuts = [solve_tolerance(n, np.float16) for n in (127, 128, 129)]
    # With ε = 2^-10 the reciprocal budget is 128/n + 32.
    assert cuts == [float(np.float16(1 / (128 / n + 32))) for n in (127, 128, 129)]
    assert 0 < cuts[0] <= cuts[1] <= cuts[2] < 1 / 5
    assert cuts[2] - cuts[0] == np.spacing(np.float16(cuts[0]))
    for n in (8192, 2**30, 2**62):
        assert cuts[-1] <= np.float16(solve_tolerance(n, np.float16)) <= 2**-5


@pytest.mark.parametrize("dtype", [np.float16, np.float32, np.float64])
def test_solve_tolerance_is_monotone_across_binary_exponent_changes(dtype):
    # Around 2^53 even the host can lose bits when rounding the dimension.
    sizes = sorted({2**k + i for k in range(3, 63) for i in range(-8, 9)})
    cuts = [solve_tolerance(n, dtype) for n in sizes]
    assert cuts[0] == 0
    assert cuts == sorted(cuts)
    assert cuts[-1] <= np.sqrt(np.finfo(dtype).eps) < 1


@pytest.mark.parametrize("rtol", [None, 1e-3])
@pytest.mark.parametrize("rows", [127, 128, 129])
def test_least_squares_checks_only_the_residual_in_the_range(rows, rtol):
    a = np.zeros((rows, 1), np.float16)
    a[0, 0] = 3072
    b = np.zeros((rows, 3), np.float16)
    b[0, :2] = [1024, 2**-13]
    b[1, 2] = 1  # Orthogonal to the range. Zero is the correct minimizer.
    with stx.use_backend("numpy"):
        q = stx.lstsq(stx.dense(a, stx.properties.full_column_rank), b, rtol=rtol)
        result = stx.results(q, limits=stx.Limits(working_dtype="float32"))

    np.testing.assert_array_equal(
        result.status, [stx.Status.OK, stx.Status.UNRESOLVED, stx.Status.OK]
    )
    np.testing.assert_array_equal(result.value, [[1365 / 4096, np.nan, 0]])
    # For a single singular direction the two normalized tests coincide.
    np.testing.assert_allclose(result.diagnostics.backward_error, [1 / 8191, 1 / 5, 0], rtol=2e-6)


def test_typed_random_keys_cannot_be_matrix_entries():
    keys = jax.random.split(jax.random.key(0), 2)
    with pytest.raises(TypeError, match="random key"):
        stx.diag(keys)
