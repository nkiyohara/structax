"""Public policies remain explicit across planning and domain boundaries."""

import inspect

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import structax as sx
from structax import curvature, implicit, riccati, serialization
from structax.distributions import Gaussian, StudentT
from structax.queries import Apply


@pytest.fixture(params=["numpy", "jax", "torch"])
def backend(request):
    name = request.param
    if name == "torch":
        torch = pytest.importorskip("torch")

        def array(x):
            return torch.as_tensor(np.asarray(x), dtype=torch.float64)
    else:
        array = np.asarray if name == "numpy" else jnp.asarray
    with sx.use_backend(name):
        yield name, array


def test_solver_families_and_shifted_chebyshev(backend):
    _, array = backend
    assert not isinstance(sx.Chebyshev(), sx.CG)
    assert not isinstance(sx.FlexibleCG(), sx.CG)
    assert not isinstance(sx.BlockCG(), sx.CG)
    assert not isinstance(sx.BiCGSTAB(), sx.GMRES)
    assert not isinstance(sx.FlexibleGMRES(), sx.GMRES)
    assert not isinstance(sx.BlockGMRES(), sx.GMRES)
    assert "restart" not in inspect.signature(sx.BiCGSTAB).parameters
    operator = sx.diag(array([1.0, 2.0, 3.0]), sx.positive_definite)
    queries = sx.shifted_solves(
        operator,
        array([1.0, 1.0, 1.0]),
        [0.1, 0.2],
        method=sx.Chebyshev(bounds=(1.0, 4.0), preconditioner=None),
    )
    planned = sx.plan(queries)
    assert "shared_shifted_lanczos" not in {rule.name for rule in planned.rules_used}
    assert sx.Chebyshev in planned.methods
    assert sx.ok(planned(queries))


@pytest.mark.parametrize("method", [sx.CG, sx.MINRES, sx.GMRES, sx.BiCGSTAB])
def test_distribution_solver_is_not_silently_discarded(backend, method):
    _, array = backend
    operator = sx.dense(array([[2.0, 0.1], [0.1, 3.0]]), sx.positive_definite)
    model = Gaussian.from_precision(
        operator, linear=array([1.0, 1.0]), method=method(max_iterations=0, preconditioner=None)
    )
    assert model.mean().status == sx.Status.NOT_CONVERGED


@pytest.mark.parametrize("method", ["cg", object(), sx.RandomizedSVD()])
def test_distribution_rejects_unsupported_policies(method):
    with pytest.raises((TypeError, ValueError), match="method"):
        Gaussian.from_covariance(sx.diag(np.ones(2)), method=method)
    with pytest.raises((TypeError, ValueError), match="method"):
        StudentT.from_scale(3, sx.diag(np.ones(2)), method=method)
    with pytest.raises(ValueError, match="does not support"):
        Gaussian.from_covariance(sx.diag(np.ones(2)), method={Apply: sx.SLQ(4)})


def test_distribution_keys_and_density_uncertainty(backend):
    _, array = backend
    operator = sx.dense(array([[2.0, 1.0], [1.0, 3.0]]), sx.positive_definite)
    model = Gaussian.from_covariance(operator, method=sx.SLQ(10, steps=2))
    x = array([0.0, 0.0])
    with pytest.raises(ValueError, match="explicit caller key"):
        model.log_prob(x)
    with pytest.raises(ValueError, match="explicit caller key"):
        model.log_prob_queries(x)
    queries = model.log_prob_queries(x, key=17)
    determinant = sx.compute(queries[-1])
    density = model.log_prob(x, key=17)
    np.testing.assert_allclose(
        np.asarray(density.diagnostics.standard_error),
        0.5 * np.asarray(determinant.diagnostics.standard_error),
    )
    np.testing.assert_allclose(model.log_prob(x, key=17).value, density.value)
    variance = Gaussian.from_covariance(operator, method=sx.Hutchinson(8))
    with pytest.raises(ValueError, match="key"):
        variance.variance()
    assert variance.variance(key=13).ok
    with pytest.raises(ValueError, match="key"):
        model.kl_divergence(model)
    assert model.kl_divergence(model, key=13).diagnostics.standard_error is None


def test_distribution_rules_provenance_and_private_signature(backend):
    _, array = backend
    custom = sx.rules.default_rules.without("solve_cg")
    loc = sx.Result(array([0.0, 0.0]), np.int32(0), sx.Diagnostics(origin="given mean"))
    model = Gaussian.from_covariance(sx.diag(array([1.0, 2.0])), mean=loc, rules=custom)
    saved = model.factor()
    assert saved._rules is custom
    assert saved.log_prob(array([0.0, 0.0])).diagnostics.origin == "given mean"
    student = StudentT.from_scale(4, model.operator, rules=custom).factor()
    assert student.rules is custom
    assert not any(name.startswith("_") for name in inspect.signature(Gaussian).parameters)
    assert "operator" in inspect.signature(Gaussian.pushforward).parameters


def test_condition_estimates_are_named_and_exact_spectral_default(backend):
    _, array = backend
    matrix = np.random.default_rng(42).normal(size=(4, 4))
    operator = sx.dense(array(matrix))
    query = sx.cond(operator, method=sx.HagerHigham())
    planned = sx.plan(query)
    assert planned.methods == (sx.HagerHigham,)
    assert "exact" not in repr(planned)
    assert planned(query).ok
    assert np.allclose(sx.compute(sx.cond(operator, ord=2)).unwrap(), np.linalg.cond(matrix, 2))
    with pytest.raises(sx.PlanningError, match="HagerHigham"):
        sx.plan(sx.cond(operator))


@pytest.mark.parametrize("setting", [None, "direct"])
def test_fixed_point_direct_derivative_budget(setting):
    args = (lambda x, p: 0.5 * x + p, jnp.zeros(2), jnp.ones(2))
    answer = implicit.fixed_point(*args, derivative_method=setting)
    np.testing.assert_allclose(answer.unwrap(), [2.0, 2.0], atol=1e-8)
    derivative = jax.jacfwd(
        lambda p: implicit.fixed_point(args[0], args[1], p, derivative_method=setting).value
    )(args[2])
    np.testing.assert_allclose(derivative, 2 * np.eye(2), atol=1e-8)


@pytest.mark.parametrize("bad", [-1.0, np.inf, np.nan])
def test_dynamic_scalar_guards(backend, bad):
    _, array = backend
    operator = curvature.gauss_newton(sx.dense(array(np.eye(2))), damping=array(bad))
    answer = sx.compute(sx.matrix(operator))
    assert answer.status == sx.Status.VIOLATED
    assert np.isnan(np.asarray(answer.value)).all()
    jacobian = curvature.layernorm_jacobian(array([1.0, 2.0]), eps=array(bad))
    assert sx.compute(sx.matrix(jacobian)).status == sx.Status.VIOLATED


@pytest.mark.parametrize("count", [True, 1.5, -1])
def test_sample_count_is_checked_at_query_creation(count):
    with pytest.raises((TypeError, ValueError), match="count"):
        sx.sample(sx.diag(np.ones(2)), np.asarray(0), count=count)


def test_target_protocol_is_checked_at_construction():
    with pytest.raises(TypeError, match="target"):
        sx.Limits(target={})

    class Unhashable:
        name = "target"
        __hash__ = None

        def estimate(self, *args, **kwargs):
            return 0

    with pytest.raises(TypeError, match="hashable"):
        sx.Limits(target=Unhashable())


@pytest.mark.parametrize("name", ["numpy", "torch"])
def test_low_precision_lapack_refused_by_plan(name):
    if name == "torch":
        torch = pytest.importorskip("torch")

        def array(x):
            return torch.tensor(x, dtype=torch.float16)
    else:

        def array(x):
            return np.asarray(x, dtype=np.float16)

    with sx.use_backend(name):
        a, b = array([[2.0, 0.1], [0.1, 3.0]]), array([1.0, 1.0])
        query = sx.solve(sx.dense(a, sx.positive_definite), b)
        with pytest.raises(sx.PlanningError, match="float32"):
            sx.plan(query)
        assert sx.plan(query, limits=sx.Limits(working_dtype="float32"))(query).ok
        wider_rhs = b.float() if name == "torch" else b.astype(np.float32)
        mixed = sx.solve(sx.triangular(a, lower=True), wider_rhs)
        np.testing.assert_allclose(
            np.asarray(sx.plan(mixed)(mixed).unwrap()),
            np.linalg.solve(np.tril(np.asarray(a, dtype=float)), np.ones(2)),
            rtol=1e-6,
        )
        batched = sx.batch(lambda a, b: sx.solve(sx.dense(a), b), a[None], b[None])
        with pytest.raises(sx.PlanningError, match="float32"):
            sx.plan(batched)


def test_recursive_unwrap_and_numerical_error():
    diagnostics = sx.Diagnostics(origin="nested solve")
    failed = sx.Result(np.nan, sx.Status.UNRESOLVED, diagnostics)
    outer = sx.Result({"nested": [failed]}, sx.Status.OK, sx.Diagnostics())
    assert outer.unwrap()["nested"][0] is failed  # Local checks remain local.
    with pytest.raises(sx.NumericalError) as failure:
        sx.unwrap(outer)
    assert isinstance(failure.value, (RuntimeError, sx.StructaxError))
    assert failure.value.status is sx.Status.UNRESOLVED
    assert failure.value.diagnostics is diagnostics
    good = sx.Result(np.asarray(2.0), sx.Status.OK, sx.Diagnostics())
    assert sx.unwrap({"nested": sx.Result([good, 7], sx.Status.OK, diagnostics)}) == {
        "nested": [2.0, 7]
    }
    assert "'nested':" in repr(outer) and "() object" not in repr(outer)
    with pytest.raises(ValueError, match="unknown diagnostic"):
        sx.rules.measure("standrad_error", np.asarray(1.0))


def test_public_api_has_one_spelling_and_explicit_keywords():
    assert not any(hasattr(sx, name) for name in ("stack", "batched", "lazy_nystrom"))
    assert not hasattr(implicit, "root")
    assert {"load_or_save_plan", "plan_cache_key"}.isdisjoint(serialization.__all__)
    for function in (sx.explain, sx.cost):
        assert not any(
            p.kind is p.VAR_KEYWORD for p in inspect.signature(function).parameters.values()
        )
        with pytest.raises(TypeError, match="tune"):
            function(sx.matrix(sx.identity(2)), tune=True)
    assert list(inspect.signature(sx.save_operator).parameters) == ["operator", "path"]
    assert list(inspect.signature(sx.save_plan_metadata).parameters) == ["plan", "path"]
    assert "paths" in inspect.signature(sx.Plan.cost).parameters
    assert "rules" in inspect.signature(sx.to_dense).parameters
    assert "rules" in inspect.signature(riccati.care).parameters
    assert "rules" in inspect.signature(riccati.dare).parameters
    assert isinstance(implicit.BFGS(), sx.Method)
    assert implicit.LBFGS(history_size=3).describe() == "LBFGS(history_size=3)"
    with pytest.raises(ValueError, match="history_size"):
        implicit.LBFGS(history_size=True)


def test_direct_sum_shape_only_and_builder_keyword_symmetry():
    arrays = np.stack([np.eye(2), 2 * np.eye(2)])
    with sx.use_backend("numpy"):
        operator = sx.direct_sum(sx.dense, arrays)
        np.testing.assert_allclose(sx.to_dense(operator), np.diag([1.0, 1.0, 2.0, 2.0]))
    with pytest.raises((TypeError, AttributeError)):
        sx.direct_sum(lambda a: sx.dense(a if a[0, 0] > 0 else -a), arrays)
    for condition in (bool, lambda a: a == 0, lambda a: a != 0):
        with pytest.raises(TypeError, match="shape-only"):
            sx.direct_sum(lambda a: sx.dense(a if condition(a) else a), arrays)
    for builder in (sx.hankel, sx.block_toeplitz):
        assert inspect.signature(builder).parameters["row"].kind is inspect.Parameter.KEYWORD_ONLY
    assert list(inspect.signature(sx.block_tridiagonal).parameters)[:2] == ["diagonal", "lower"]
    assert (
        inspect.signature(sx.block_tridiagonal).parameters["upper"].kind
        is inspect.Parameter.KEYWORD_ONLY
    )
    assert inspect.signature(sx.identity).parameters["dtype"].kind is inspect.Parameter.KEYWORD_ONLY


def test_dynamic_requirements_and_recursive_checks_under_jit():
    from jax.experimental import checkify

    @jax.jit
    def curvature_result(damping):
        operator = curvature.gauss_newton(sx.dense(jnp.eye(2)), damping=damping)
        return sx.compute(sx.matrix(operator))

    assert curvature_result(jnp.array(0.25)).ok
    invalid = curvature_result(jnp.array(-1.0))
    assert invalid.status == sx.Status.VIOLATED
    assert jnp.isnan(invalid.value).all()

    @jax.tree_util.register_pytree_node_class
    class Container:
        def __init__(self, value):
            self.value = value

        def tree_flatten(self):
            return (self.value,), None

        @classmethod
        def tree_unflatten(cls, auxiliary, children):
            return cls(children[0])

    def checked(code):
        inner = sx.Result(jnp.array(2.0), code, sx.Diagnostics(origin="inner"))
        outer = sx.Result(Container(inner), jnp.int32(0), sx.Diagnostics())
        return sx.unwrap(outer, mode="checkify").value

    run = jax.jit(checkify.checkify(checked))
    error, value = run(jnp.int32(0))
    assert error.get() is None and value == 2
    error, _ = run(jnp.int32(sx.Status.VIOLATED))
    assert "inner" in error.get()


@pytest.mark.parametrize("method", [sx.HutchPP(6), sx.XTrace(6), sx.XDiag(6)])
def test_other_distribution_estimators_require_caller_keys(method):
    with sx.use_backend("numpy"):
        model = Gaussian.from_covariance(sx.diag(np.array([1.0, 2.0])), method=method)
        with pytest.raises(ValueError, match="explicit caller key"):
            if isinstance(method, sx.XDiag):
                model.variance()
            else:
                model.kl_divergence(model)


def test_complex_density_standard_error_and_student_variance_scaling():
    with sx.use_backend("numpy"):
        operator = sx.dense(np.array([[2.0, 0.5j], [-0.5j, 3.0]]), sx.positive_definite)
        model = Gaussian.from_covariance(operator, method=sx.SLQ(10, steps=2))
        x = np.zeros(2, dtype=complex)
        determinant = sx.compute(model.log_prob_queries(x, key=7)[-1])
        density = model.log_prob(x, key=7)
        assert density.diagnostics.standard_error == determinant.diagnostics.standard_error
        scale = sx.dense(np.array([[2.0, 0.5], [0.5, 3.0]]), sx.positive_definite)
        student = StudentT.from_scale(4, scale, method=sx.Hutchinson(12))
        gaussian = Gaussian.from_covariance(scale, method=sx.Hutchinson(12))
        np.testing.assert_allclose(
            student.variance(key=7).diagnostics.standard_error,
            2 * gaussian.variance(key=7).diagnostics.standard_error,
        )
