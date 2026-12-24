"""Public policies remain explicit across planning and domain boundaries."""

import inspect

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import structax as stx
from structax import curvature, implicit, riccati, serialization
from structax.distributions import Gaussian, StudentT
from structax.queries import Apply


def test_solver_families_and_shifted_chebyshev(backend):
    array = backend.array
    assert not isinstance(stx.methods.Chebyshev(), stx.methods.CG)
    assert not isinstance(stx.methods.FlexibleCG(), stx.methods.CG)
    assert not isinstance(stx.methods.BlockCG(), stx.methods.CG)
    assert not isinstance(stx.methods.BiCGSTAB(), stx.methods.GMRES)
    assert not isinstance(stx.methods.FlexibleGMRES(), stx.methods.GMRES)
    assert not isinstance(stx.methods.BlockGMRES(), stx.methods.GMRES)
    assert "restart" not in inspect.signature(stx.methods.BiCGSTAB).parameters
    operator = stx.diag(array([1.0, 2.0, 3.0]), stx.positive_definite)
    queries = stx.linalg.shifted_solves(
        operator,
        array([1.0, 1.0, 1.0]),
        [0.1, 0.2],
        method=stx.methods.Chebyshev(interval=(1.0, 4.0), preconditioner=None),
    )
    planned = stx.plan(queries)
    assert "shared_shifted_lanczos" not in {rule.name for rule in planned.rules_used}
    assert stx.methods.Chebyshev in planned.methods
    assert stx.api.worst_status(planned.results(queries)) == stx.Status.OK


@pytest.mark.parametrize(
    "method", [stx.methods.CG, stx.methods.MINRES, stx.methods.GMRES, stx.methods.BiCGSTAB]
)
def test_distribution_solver_is_not_silently_discarded(backend, method):
    array = backend.array
    operator = stx.dense(array([[2.0, 0.1], [0.1, 3.0]]), stx.positive_definite)
    model = Gaussian.from_precision(
        operator, linear=array([1.0, 1.0]), method=method(max_iterations=0, preconditioner=None)
    )
    assert model.mean.results().status == stx.Status.NOT_CONVERGED


@pytest.mark.parametrize("method", ["cg", object(), stx.methods.RandomizedSVD()])
def test_distribution_rejects_unsupported_policies(method):
    with pytest.raises((TypeError, ValueError), match="method"):
        Gaussian.from_covariance(stx.diag(np.ones(2)), method=method)
    with pytest.raises((TypeError, ValueError), match="method"):
        StudentT.from_scale(3, stx.diag(np.ones(2)), method=method)
    with pytest.raises(ValueError, match="does not support"):
        Gaussian.from_covariance(stx.diag(np.ones(2)), method={Apply: stx.methods.SLQ(4)})


def test_distribution_keys_and_density_uncertainty(backend):
    array = backend.array
    operator = stx.dense(array([[2.0, 1.0], [1.0, 3.0]]), stx.positive_definite)
    model = Gaussian.from_covariance(operator, method=stx.methods.SLQ(10, num_steps=2))
    x = array([0.0, 0.0])
    with pytest.raises(ValueError, match="explicit caller key"):
        model.log_prob(x)
    with pytest.raises(ValueError, match="explicit caller key"):
        model.log_prob_terms(x)
    queries = model.log_prob_terms(x, key=17)
    determinant = stx.results(queries[-1])
    density = model.log_prob.results(x, key=17)
    np.testing.assert_allclose(
        np.asarray(density.diagnostics.standard_error),
        0.5 * np.asarray(determinant.diagnostics.standard_error),
    )
    np.testing.assert_allclose(model.log_prob(x, key=17), density.value)
    variance = Gaussian.from_covariance(operator, method=stx.methods.Hutchinson(8))
    with pytest.raises(ValueError, match="key"):
        variance.variance()
    assert variance.variance.results(key=13).ok
    with pytest.raises(ValueError, match="key"):
        model.kl_divergence(model)
    assert model.kl_divergence.results(model, key=13).diagnostics.standard_error is None


def test_distribution_rules_provenance_and_private_signature(backend):
    array = backend.array
    custom = stx.api.default_rules.without("solve_cg")
    loc = stx.Result(array([0.0, 0.0]), np.int32(0), stx.Diagnostics(origin="given mean"))
    model = Gaussian.from_covariance(stx.diag(array([1.0, 2.0])), mean=loc, rules=custom)
    saved = model.factor()
    assert saved._rules is custom
    assert saved.log_prob.results(array([0.0, 0.0])).diagnostics.origin == "given mean"
    student = StudentT.from_scale(4, model.operator, rules=custom).factor()
    assert student.rules is custom
    assert not any(name.startswith("_") for name in inspect.signature(Gaussian).parameters)
    assert "operator" in inspect.signature(Gaussian.pushforward).parameters


@pytest.mark.parametrize("condition", [stx.linalg.cond, stx.linalg.rcond])
def test_condition_estimates_are_named_and_exact_spectral_default(backend, condition):
    array = backend.array
    matrix = np.random.default_rng(42).normal(size=(4, 4))
    operator = stx.dense(array(matrix))
    estimator = stx.methods.HagerHigham()
    query = condition(operator, method=estimator)
    assert query.ord == condition(operator, ord=None, method=estimator).ord == 1
    planned = stx.plan(query)
    assert planned.methods == (stx.methods.HagerHigham,)
    assert "exact" not in repr(planned)
    assert planned.results(query).ok
    expected = np.linalg.cond(matrix, 2)
    if condition is stx.linalg.rcond:
        expected = 1 / expected
    assert condition(operator).ord == condition(operator, ord=None).ord == 2
    assert np.allclose(stx.compute(condition(operator), errors="raise"), expected)
    with pytest.raises(ValueError, match="requires ord=1"):
        condition(operator, ord=2, method=estimator)
    with pytest.raises(stx.PlanningError, match="HagerHigham"):
        stx.plan(condition(operator, ord=1))


@pytest.mark.parametrize("setting", [None, "direct"])
def test_fixed_point_direct_derivative_budget(setting):
    args = (lambda x, p: 0.5 * x + p, jnp.zeros(2), jnp.ones(2))
    answer = implicit.fixed_point.results(*args, derivative_method=setting)
    np.testing.assert_allclose(answer.unwrap(), [2.0, 2.0], atol=1e-8)
    derivative = jax.jacfwd(
        lambda p: implicit.fixed_point(args[0], args[1], p, derivative_method=setting)
    )(args[2])
    np.testing.assert_allclose(derivative, 2 * np.eye(2), atol=1e-8)


@pytest.mark.parametrize("bad", [-1.0, np.inf, np.nan])
@pytest.mark.filterwarnings("error::RuntimeWarning")
def test_dynamic_scalar_guards(backend, bad):
    array = backend.array
    operator = curvature.gauss_newton(stx.dense(array(np.eye(2))), damping=array(bad))
    answer = stx.results(stx.linalg.dense_entries(operator))
    assert answer.status == stx.Status.VIOLATED
    assert np.isnan(np.asarray(answer.value)).all()
    jacobian = curvature.layer_norm_jacobian(array([1.0, 2.0]), eps=array(bad))
    assert stx.results(stx.linalg.dense_entries(jacobian)).status == stx.Status.VIOLATED


@pytest.mark.filterwarnings("error::RuntimeWarning")
def test_zero_residual_cannot_rescue_a_singular_diagonal(backend):
    diagonal = stx.diag(backend.array([1.0, 0.0, 2.0]))
    rhs = backend.array([[1.0, 1.0], [0.0, 1.0], [2.0, 2.0]])
    result = stx.results(stx.solve(diagonal, rhs))
    np.testing.assert_array_equal(result.status, [stx.Status.UNRESOLVED] * 2)
    np.testing.assert_allclose(result.diagnostics.residual_norm, [0.0, 1.0])
    assert np.isnan(np.asarray(result.value)).all()


@pytest.mark.parametrize("builder", [curvature.layer_norm_jacobian, curvature.rms_norm_jacobian])
@pytest.mark.filterwarnings("error::RuntimeWarning")
def test_zero_normalization_scale_stays_unresolved(backend, builder):
    x = backend.array(np.zeros(3, dtype=np.float32))
    answer = stx.results(stx.linalg.dense_entries(builder(x, eps=0.0)))
    assert answer.status == stx.Status.UNRESOLVED
    assert answer.value.dtype == x.dtype
    assert np.isnan(np.asarray(answer.value)).all()


@pytest.mark.parametrize("count", [True, 1.5, -1])
def test_sample_count_is_checked_at_query_creation(count):
    with pytest.raises((TypeError, ValueError), match="num_samples"):
        stx.sample(stx.diag(np.ones(2)), np.asarray(0), num_samples=count)


def test_target_protocol_is_checked_at_construction():
    with pytest.raises(TypeError, match="cost_model"):
        stx.Limits(cost_model={})

    class Unhashable:
        name = "target"
        __hash__ = None

        def price(self, cost):
            return 0

    with pytest.raises(TypeError, match="hashable"):
        stx.Limits(cost_model=Unhashable())


@pytest.mark.parametrize("name", ["numpy", "torch"])
def test_low_precision_lapack_refused_by_plan(name):
    if name == "torch":
        torch = pytest.importorskip("torch")

        def array(x):
            return torch.tensor(x, dtype=torch.float16)
    else:

        def array(x):
            return np.asarray(x, dtype=np.float16)

    with stx.use_backend(name):
        a, b = array([[2.0, 0.1], [0.1, 3.0]]), array([1.0, 1.0])
        query = stx.solve(stx.dense(a, stx.positive_definite), b)
        with pytest.raises(stx.PlanningError, match="float32"):
            stx.plan(query)
        assert stx.plan(query, limits=stx.Limits(working_dtype="float32")).results(query).ok
        wider_rhs = b.float() if name == "torch" else b.astype(np.float32)
        mixed = stx.solve(stx.triangular(a, lower=True), wider_rhs)
        np.testing.assert_allclose(
            np.asarray(stx.plan(mixed)(mixed, errors="raise")),
            np.linalg.solve(np.tril(np.asarray(a, dtype=float)), np.ones(2)),
            rtol=1e-6,
        )
        batched = stx.batch(lambda a, b: stx.solve(stx.dense(a), b), a[None], b[None])
        with pytest.raises(stx.PlanningError, match="float32"):
            stx.plan(batched)


def test_recursive_unwrap_and_numerical_error():
    diagnostics = stx.Diagnostics(origin="nested solve")
    failed = stx.Result(np.nan, stx.Status.UNRESOLVED, diagnostics)
    outer = stx.Result({"nested": [failed]}, stx.Status.OK, stx.Diagnostics())
    assert outer.unwrap()["nested"][0] is failed  # Local checks remain local.
    with pytest.raises(stx.NumericalError) as failure:
        stx.values(outer, errors="raise")
    assert isinstance(failure.value, (RuntimeError, stx.StructaxError))
    assert failure.value.status is stx.Status.UNRESOLVED
    assert failure.value.diagnostics is diagnostics
    good = stx.Result(np.asarray(2.0), stx.Status.OK, stx.Diagnostics())
    assert stx.values(
        {"nested": stx.Result([good, 7], stx.Status.OK, diagnostics)}, errors="raise"
    ) == {"nested": [2.0, 7]}
    assert "'nested':" in repr(outer) and "() object" not in repr(outer)
    with pytest.raises(ValueError, match="unknown diagnostic"):
        stx.rules.measure("standrad_error", np.asarray(1.0))


def test_public_api_has_one_spelling_and_explicit_keywords():
    assert stx.tensor_ops.stack is stx.algebra.stack
    assert not any(hasattr(stx, name) for name in ("batched", "lazy_nystrom"))
    assert not hasattr(implicit, "root")
    assert {"load_or_save_plan", "plan_cache_key"}.isdisjoint(serialization.__all__)
    for function in (stx.explain, stx.cost):
        assert not any(
            p.kind is p.VAR_KEYWORD for p in inspect.signature(function).parameters.values()
        )
        with pytest.raises(TypeError, match="tune"):
            function(stx.linalg.dense_entries(stx.identity(2)), tune=stx.api.Tuning())
    assert list(inspect.signature(stx.serialization.save_operator).parameters) == [
        "operator",
        "path",
        "codecs",
        "library",
    ]
    assert list(inspect.signature(stx.serialization.save_plan_metadata).parameters) == [
        "plan",
        "path",
    ]
    assert "paths" not in inspect.signature(stx.api.Plan.cost).parameters
    assert "rules" in inspect.signature(stx.to_dense).parameters
    assert "rules" in inspect.signature(riccati.solve_continuous_are).parameters
    assert "rules" in inspect.signature(riccati.solve_discrete_are).parameters
    assert isinstance(implicit.BFGS(), stx.methods.Method)
    assert implicit.LBFGS(history_size=3).describe() == "LBFGS(history_size=3)"
    with pytest.raises(ValueError, match="history_size"):
        implicit.LBFGS(history_size=True)


def test_direct_sum_shape_only_and_builder_keyword_symmetry():
    arrays = np.stack([np.eye(2), 2 * np.eye(2)])
    with stx.use_backend("numpy"):
        operator = stx.structures.mapped_direct_sum(stx.dense, arrays)
        np.testing.assert_allclose(stx.to_dense(operator), np.diag([1.0, 1.0, 2.0, 2.0]))
    with pytest.raises((TypeError, AttributeError)):
        stx.structures.mapped_direct_sum(lambda a: stx.dense(a if a[0, 0] > 0 else -a), arrays)
    for condition in (bool, lambda a: a == 0, lambda a: a != 0):
        with pytest.raises(TypeError, match="shape-only"):
            stx.structures.mapped_direct_sum(lambda a: stx.dense(a if condition(a) else a), arrays)
    for builder in (stx.structures.hankel, stx.structures.block_toeplitz):
        assert inspect.signature(builder).parameters["row"].kind is inspect.Parameter.KEYWORD_ONLY
    assert list(inspect.signature(stx.structures.block_tridiagonal).parameters)[:2] == [
        "diagonal",
        "lower",
    ]
    assert (
        inspect.signature(stx.structures.block_tridiagonal).parameters["upper"].kind
        is inspect.Parameter.POSITIONAL_OR_KEYWORD
    )
    assert (
        inspect.signature(stx.identity).parameters["dtype"].kind is inspect.Parameter.KEYWORD_ONLY
    )


def test_dynamic_requirements_and_recursive_checks_under_jit():
    from jax.experimental import checkify

    @jax.jit
    def curvature_result(damping):
        operator = curvature.gauss_newton(stx.dense(jnp.eye(2)), damping=damping)
        return stx.results(stx.linalg.dense_entries(operator))

    assert curvature_result(jnp.array(0.25)).ok
    invalid = curvature_result(jnp.array(-1.0))
    assert invalid.status == stx.Status.VIOLATED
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
        inner = stx.Result(jnp.array(2.0), code, stx.Diagnostics(origin="inner"))
        outer = stx.Result(Container(inner), jnp.int32(0), stx.Diagnostics())
        return outer.unwrap(mode="checkify").value.unwrap(mode="checkify")

    run = jax.jit(checkify.checkify(checked))
    error, value = run(jnp.int32(0))
    assert error.get() is None and value == 2
    error, _ = run(jnp.int32(stx.Status.VIOLATED))
    assert "inner" in error.get()


@pytest.mark.parametrize(
    "method", [stx.methods.HutchPP(6), stx.methods.XTrace(6), stx.methods.XDiag(6)]
)
def test_other_distribution_estimators_require_caller_keys(method):
    with stx.use_backend("numpy"):
        model = Gaussian.from_covariance(stx.diag(np.array([1.0, 2.0])), method=method)
        with pytest.raises(ValueError, match="explicit caller key"):
            if isinstance(method, stx.methods.XDiag):
                model.variance()
            else:
                model.kl_divergence(model)


def test_complex_density_standard_error_and_student_variance_scaling():
    with stx.use_backend("numpy"):
        operator = stx.dense(np.array([[2.0, 0.5j], [-0.5j, 3.0]]), stx.positive_definite)
        model = Gaussian.from_covariance(operator, method=stx.methods.SLQ(10, num_steps=2))
        x = np.zeros(2, dtype=complex)
        determinant = stx.results(model.log_prob_terms(x, key=7)[-1])
        density = model.log_prob.results(x, key=7)
        assert density.diagnostics.standard_error == determinant.diagnostics.standard_error
        scale = stx.dense(np.array([[2.0, 0.5], [0.5, 3.0]]), stx.positive_definite)
        student = StudentT.from_scale(4, scale, method=stx.methods.Hutchinson(12))
        gaussian = Gaussian.from_covariance(scale, method=stx.methods.Hutchinson(12))
        np.testing.assert_allclose(
            student.variance.results(key=7).diagnostics.standard_error,
            2 * gaussian.variance.results(key=7).diagnostics.standard_error,
        )
