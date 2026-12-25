"""The same query builder can run eagerly, under transforms, or as a fixed plan."""

import copy
import inspect
import pickle
from collections import namedtuple
from dataclasses import dataclass
from functools import partial

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import structax as stx
from structax.api import clear_plan_caches
from structax.fields import PyTreeNode, static
from structax.result import values


@pytest.mark.parametrize("backend", ["numpy", "jax", "torch"])
@pytest.mark.parametrize("configured", [False, True])
def test_execution_and_inspection(backend, configured):
    xp = pytest.importorskip("torch") if backend == "torch" else {"jax": jnp, "numpy": np}[backend]
    diagonal, rhs = xp.asarray([2.0, 4.0]), xp.asarray([6.0, 8.0])
    options = (
        dict(verify_residuals=False, limits=stx.Limits(max_dense_entries=0)) if configured else {}
    )

    def build(K, *, errors, verify_residuals, limits, rules, self):
        """Request two GP terms."""
        return {"terms": [stx.solve(K, errors), stx.logdet(K)]}

    # Every builder keyword, including the execution options, is forwarded unchanged.
    run = stx.compute(**options)(build) if configured else stx.compute(build)
    assert run.__wrapped__ is build
    assert (run.__name__, run.__doc__) == (build.__name__, build.__doc__)
    assert inspect.signature(run) == inspect.signature(build)
    kwargs = dict(errors=rhs, verify_residuals=None, limits=None, rules=None, self=None)
    with stx.use_backend(backend):
        K = stx.diag(diagonal, stx.positive_definite)
        queries = run.build_queries(K, **kwargs)
        assert run.plan(K, **kwargs)._assembled is stx.plan(queries, **options)._assembled
        assert run.plan(K, **kwargs).explain() == run.explain(K, **kwargs)
        assert run.explain(K, **kwargs) == stx.explain(queries, names=[(rhs, "errors")], **options)
        assert run.cost(K, **kwargs) == stx.cost(queries, **options)
        raw = run(K, **kwargs)["terms"]
        assert isinstance(raw[0], type(rhs))
        np.testing.assert_allclose(raw[0], [3.0, 2.0])
        np.testing.assert_allclose(raw[1], np.log(8))
        checked = run.results(K, **kwargs)
        assert checked["terms"][0].ok
        np.testing.assert_allclose(stx.values(checked, errors="raise")["terms"][0], raw[0])

        @stx.compute
        def checked_solve(K, b):
            return stx.solve(K, b)

        assert isinstance(checked_solve.results(K, rhs), stx.Result)


def test_compute_callable_repr():
    def build(diagonal, x):
        return stx.diag(diagonal) @ x

    class Apply:
        def __call__(self, x):
            return build(diagonal, x)

    diagonal = np.array([2.0, 4.0])
    x = np.array([3.0, 5.0])
    with stx.use_backend("numpy"):
        for builder, args, display in (
            (build, (diagonal, x), "build(diagonal, x)"),
            (partial(build, diagonal), (x,), "partial(x)"),
            (Apply(), (x,), "Apply(x)"),
            (Apply().__call__, (x,), "__call__(x)"),
        ):
            run = stx.compute(builder)
            np.testing.assert_allclose(run(*args), [6.0, 20.0])
            assert repr(run) == f"<compute function {display}>"


def test_compute_repr_without_builtin_signature():
    run = stx.compute(partial(max, key=id))
    with stx.use_backend("numpy"):
        query = stx.solve(stx.diag(np.ones(2)), np.ones(2))
        np.testing.assert_allclose(run([query]), [1.0, 1.0])
    assert repr(run) == "<compute function partial(...)>"


def test_cache_under_jit_and_grad():
    @jax.jit
    @stx.compute
    def solve(K, y):
        return stx.solve(K, y)

    diagonal = jnp.array([2.0, 4.0, 5.0])
    K, y = stx.diag(diagonal), jnp.ones_like(diagonal)
    clear_plan_caches()
    with stx.api.record_plans() as recording:
        np.testing.assert_allclose(solve(K, y), y / diagonal)
        np.testing.assert_allclose(solve(K, 2 * y), 2 * y / diagonal)
        grad = jax.grad(lambda d: solve(stx.diag(d), y).sum())(diagonal)
    np.testing.assert_allclose(grad, -y / diagonal**2)
    assert recording.plans == (stx.plan(stx.solve(K, y)),)


def test_shapes_and_operator_structures_have_independent_plans():
    @stx.compute
    def gp_terms(K, y):
        return stx.solve(K, y), stx.logdet(K)

    d = np.array([2.0, 4.0])
    y = np.ones(2)
    with stx.use_backend("numpy"):
        ops = (
            stx.diag(d, stx.positive_definite),
            stx.dense(np.diag(d), stx.positive_definite),
            stx.kron(stx.diag(d[:1], stx.positive_definite), stx.diag(d, stx.positive_definite)),
            stx.diag(np.ones(3), stx.positive_definite),
        )
        plans = []
        for K in ops:
            rhs = np.ones(K.shape[0])
            fixed = gp_terms.plan(K, rhs)
            assert fixed is gp_terms.plan(K, rhs * 2)
            assert all(fixed is not other for other in plans)
            plans.append(fixed)
            x, ld = gp_terms(K, rhs)
            matrix = stx.to_dense(K)
            np.testing.assert_allclose(x, np.linalg.solve(matrix, rhs))
            np.testing.assert_allclose(ld, np.linalg.slogdet(matrix)[1])
        for other in ops[1:]:
            with pytest.raises(ValueError, match="structure"):
                plans[0](gp_terms.build_queries(other, np.ones(other.shape[0])))
        with stx.api.record_plans() as rejected, pytest.raises(ValueError):
            gp_terms(ops[0], np.ones(3))
        assert not rejected.calls
        assert gp_terms.plan(ops[0], y) is plans[0]
        np.testing.assert_allclose(plans[0](gp_terms.build_queries(ops[0], y))[0], y / d)


def test_plan_mixes_contractions_and_regular_queries():
    @stx.compute(verify_residuals=False, limits=stx.Limits(max_dense_entries=4))
    def terms(a):
        return stx.einsum("ij,ji->", a, a), stx.trace(stx.diag(a[0]))

    a = np.array([[1.0, 2.0], [3.0, 4.0]])
    with stx.use_backend("numpy"):
        expected = (np.trace(a @ a), a[0].sum())
        for raw in (terms(a), terms.plan(a)(terms.build_queries(a))):
            np.testing.assert_allclose(raw, expected)
        checked = terms.results(a)
        assert all(item.ok for item in checked)
        np.testing.assert_allclose(stx.values(checked, errors="raise"), expected)


def test_failed_values_match_eager_jit_and_vmap():
    @stx.compute
    def solve(d):
        return stx.solve(stx.diag(d), jnp.ones_like(d))

    d = jnp.array([0.0, 1.0])
    eager = solve(d)
    assert np.isnan(eager).all()
    np.testing.assert_array_equal(jax.jit(solve)(d), eager)
    mapped = jax.jit(jax.vmap(solve))(jnp.stack([d, d + 1]))
    np.testing.assert_array_equal(mapped[0], eager)
    np.testing.assert_array_equal(mapped[1], [1.0, 0.5])
    answer = solve.results(d)
    assert stx.Status(int(answer.status)) != stx.Status.OK
    assert isinstance(answer.diagnostics, stx.Diagnostics)
    np.testing.assert_array_equal(answer.value, eager)
    with pytest.raises(stx.NumericalError):
        answer.unwrap()


def test_filter_jit_on_module():
    eqx = pytest.importorskip("equinox")

    class Model(eqx.Module):
        diagonal: jax.Array

    @eqx.filter_jit
    @stx.compute
    def apply(model, x):
        return stx.diag(model.diagonal) @ x

    np.testing.assert_allclose(apply(Model(jnp.array([2.0, 4.0])), jnp.ones(2)), [2, 4])


@pytest.mark.torch
def test_torch_compile():
    torch = pytest.importorskip("torch")

    @torch.compile(backend="eager", fullgraph=True, isolate_recompiles=True)
    @stx.compute
    def apply(K, x):
        return K @ x

    d = torch.tensor([2.0, 4.0], requires_grad=True)
    x = torch.tensor([3.0, 5.0])
    result = apply(stx.diag(d), x)
    torch.testing.assert_close(result, d * x)
    torch.testing.assert_close(torch.autograd.grad(result.sum(), d)[0], x)


@pytest.mark.torch
def test_fullgraph_raise_checks_each_invocation():
    torch = pytest.importorskip("torch")

    @torch.compile(fullgraph=True, isolate_recompiles=True, backend="aot_eager")
    @stx.compute(errors="raise")
    def solve(d, y):
        return stx.inv(stx.diag(d)) @ y

    rhs = torch.tensor([2.0, 6.0])
    torch.testing.assert_close(solve(torch.tensor([1.0, 3.0]), rhs), torch.tensor([2.0, 2.0]))
    with pytest.raises(RuntimeError, match="Structax result failed"):
        solve(torch.tensor([0.0, 3.0]), rhs)


def test_values_preserves_nested_containers_and_static_fields():
    @dataclass(frozen=True)
    class Record(PyTreeNode):
        entries: tuple
        label: str = static()

    pair = namedtuple("Pair", "first second")
    failure = stx.Result(np.nan, stx.Status.UNRESOLVED, stx.Diagnostics())
    outer = stx.Result(Record(pair([failure], {"x": failure}), "model"), 0, stx.Diagnostics())
    record = values(outer)
    assert isinstance(record, Record) and record.label == "model"
    assert isinstance(record.entries, pair)
    assert np.isnan(record.entries.first[0]) and np.isnan(record.entries.second["x"])


def test_bound_computed_method_and_inspection():
    eqx = pytest.importorskip("equinox")

    class Model(eqx.Module):
        diagonal: jax.Array

        @stx.compute
        def f(self, x):
            return stx.diag(self.diagonal) @ x

    model, x = Model(jnp.array([2.0, 4.0])), jnp.ones(2)
    np.testing.assert_allclose(model.f(x), [2, 4])
    np.testing.assert_allclose(model.f.results(x).unwrap(), [2, 4])
    query = model.f.build_queries(x)
    assert model.f.explain(x) == stx.explain(query, names=[(x, "x")])
    assert model.f.cost(x) == stx.cost(query, names=[(x, "x")])


def test_values_preserves_aliases_and_result_free_subtrees():
    untouched = {"arrays": [np.arange(2)]}
    result = stx.Result(untouched, 0, stx.Diagnostics())
    nested = [result]
    a, b, c, d = values((result, result, nested, nested))
    assert a is b is untouched and c is d and c[0] is a
    assert values(untouched) is untouched
    operator = stx.diag(np.arange(2.0))
    r = stx.Result(operator, 0, stx.Diagnostics())
    a, b = values((r, r))
    assert a is b is operator


@pytest.mark.torch
def test_torch_compile_contraction_and_fixed_plan():
    torch = pytest.importorskip("torch")

    @stx.compute
    def multiply(x, y):
        return stx.einsum("ij,j->i", x, y)

    x = torch.arange(6.0, requires_grad=True).reshape(2, 3)
    y = torch.tensor([1.0, 2.0, 3.0])
    expected = x @ y
    for actual in (
        torch.compile(multiply, backend="eager", isolate_recompiles=True)(x, y),
        multiply.plan(x, y).compile(backend="eager")(multiply.build_queries(x, y)),
    ):
        torch.testing.assert_close(actual, expected)
        torch.testing.assert_close(torch.autograd.grad(actual.sum(), x)[0], y.expand_as(x))


def test_raw_exact_failure_reports_numerical_error():
    @stx.compute
    def counts(a):
        return stx.linalg.inertia(stx.dense(a, stx.hermitian))

    with stx.use_backend("numpy"):
        a = np.diag([np.nan, 1.0])
        assert counts.results(a).status == stx.Status.UNRESOLVED
        with pytest.raises(stx.NumericalError) as err:
            counts(a)
        assert err.value.status == stx.Status.UNRESOLVED
        x = np.array([2**62 + 3, 0], dtype=np.int64)
        np.testing.assert_array_equal(stx.compute(stx.einsum("i->i", x)), x, strict=True)


@pytest.mark.parametrize("errors", ["nan", "raise"])
@pytest.mark.parametrize("valid", [True, False])
def test_result_policy_agrees_across_execution_entry_points(errors, valid):
    diagonal = np.array([2.0 if valid else 0.0, 1.0])
    rhs = np.ones(2)

    @stx.compute(errors=errors)
    def builder():
        return stx.solve(stx.diag(diagonal), rhs)

    query = builder.build_queries()
    with stx.use_backend("numpy"):
        plan = builder.plan()
        raw = [
            builder,
            lambda: stx.compute(query, errors=errors),
            lambda: plan(query, errors=errors),
        ]
        for checked, call in zip(
            (builder.results(), stx.results(query), plan.results(query)), raw, strict=True
        ):
            if errors == "raise" and not valid:
                with pytest.raises(stx.NumericalError):
                    call()
                with pytest.raises(stx.NumericalError):
                    stx.values(checked, errors=errors)
            else:
                np.testing.assert_equal(call(), stx.values(checked, errors=errors))
    assert builder.errors == errors
    for name in ("rules", "limits", "errors", "verify_residuals"):
        with pytest.raises(AttributeError):
            setattr(builder, name, None)
    with pytest.raises(TypeError, match="decorate with @stx.compute"):
        stx.results(builder)


@pytest.mark.parametrize("errors", ["raise", "nan"])
@pytest.mark.parametrize(
    "family", ["gaussian", "student", "state_space", "riccati", "implicit", "scaling"]
)
def test_domain_functions_share_the_result_projection(errors, family):
    # Use a one-coordinate stable system, including for the implicit solvers' AD.
    backend = "jax" if family in ("implicit", "riccati") else "numpy"
    xp = jnp if backend == "jax" else np
    with stx.use_backend(backend), jax.enable_x64():
        point, eye = xp.ones(1), xp.eye(1)
        covariance = stx.diag(point)
        options = {"errors": errors}
        kwargs = {}
        numerical_options = {}
        if family == "gaussian":
            gaussian = stx.distributions.Gaussian.from_covariance(covariance, **options)
            calls = [
                (gaussian.mean, ()),
                (gaussian.variance, ()),
                (gaussian.expected_quadratic_form, (covariance,)),
                (gaussian.log_prob, (point,)),
                (gaussian.sample, (7,)),
                (gaussian.density_product, (gaussian,)),
                (gaussian.whiten, (point,)),
                (gaussian.unwhiten, (point,)),
                (gaussian.kl_divergence, (gaussian,)),
                (gaussian.wasserstein2_squared, (gaussian,)),
            ]
        elif family == "student":
            student = stx.distributions.StudentT.from_scale(5.0, covariance, **options)
            calls = [
                (student.mean, ()),
                (student.variance, ()),
                (student.log_prob, (point,)),
                (student.sample, (7,)),
            ]
        elif family == "state_space":
            states = stx.state_space.LinearGaussianStateSpace.from_continuous(
                -eye, eye, np.arange(2.0), eye, eye, **options
            )
            observations = np.ones((2, 1))
            calls = [
                (states.filter, (observations,)),
                (states.smooth, (observations,)),
                (states.log_likelihood, (observations,)),
                (states.bridge, (point, point)),
                (states.sample, (7,)),
            ]
        elif family == "riccati":
            kwargs = options
            calls = [
                (stx.riccati.solve_continuous_are, (-eye, eye, eye, eye)),
                (stx.riccati.solve_discrete_are, (0.5 * eye, eye, eye, eye)),
                (stx.riccati.solve_lyapunov_factor, (stx.dense(-eye), eye)),
                (stx.riccati.finite_horizon_lqr, (eye, eye, eye, eye)),
                (stx.state_space.van_loan_step, (-eye, eye, 0.25)),
            ]
        elif family == "implicit":
            kwargs = options
            calls = [
                (stx.implicit.find_root, (lambda x: x - 1, point)),
                (stx.implicit.fixed_point, (lambda x: x / 2 + 0.5, point)),
                (stx.implicit.minimize, (lambda x: ((x - 1) ** 2).sum(), point)),
            ]
        else:
            calls = [(stx.scaling.matrix_scaling, (point, point))]
            numerical_options = {"kernel": covariance}
            kwargs = options
        for function, args in calls:
            actual = function(*args, **numerical_options, **kwargs)
            checked = function.results(*args, **numerical_options)
            _same_domain_values(actual, stx.values(checked, **options))


def _same_domain_values(actual, expected):
    actual_leaves, tree = jax.tree.flatten(actual)
    expected_leaves, expected_tree = jax.tree.flatten(expected)
    assert tree == expected_tree
    for a, b in zip(actual_leaves, expected_leaves, strict=True):
        np.testing.assert_equal(np.asarray(a), np.asarray(b))


def test_domain_method_policy_is_bound_to_the_receiver():
    gaussian = stx.distributions.Gaussian
    method = gaussian.log_prob
    with stx.use_backend("numpy"):
        model = gaussian.from_covariance(stx.diag(np.ones(1)), errors="raise")
        assert inspect.signature(method).parameters["errors"].default is None
        assert inspect.signature(model.log_prob).parameters["errors"].default is None
        assert "errors" not in inspect.signature(model.log_prob.results).parameters
        assert "errors" in inspect.signature(stx.state_space.van_loan_step).parameters
        assert "errors" not in inspect.signature(stx.state_space.van_loan_step.results).parameters
        with pytest.raises(stx.NumericalError):
            method(model, np.array([np.nan]))


def test_values_projects_an_unmasked_result_by_column():
    data = np.arange(6.0).reshape((3, 2))
    result = stx.Result(data, np.array([0, stx.Status.VIOLATED]), stx.Diagnostics())
    projected = stx.values(result)
    np.testing.assert_array_equal(projected[:, 0], data[:, 0])
    assert np.isnan(projected[:, 1]).all()
    with pytest.raises(stx.NumericalError):
        stx.values(result, errors="raise")


def _positive_diagonal(d):
    return stx.diag(d, stx.positive_definite)


@pytest.mark.torch
def test_torch_fullgraph_compute_entry_points():
    import warnings

    torch = pytest.importorskip("torch")
    x = torch.tensor([2.0, 3.0])

    def build(offset):
        @torch.compile(fullgraph=True, isolate_recompiles=True, backend="eager")
        @stx.compute
        def f(d):
            return _positive_diagonal(d + offset) @ d

        return f

    class Plain:
        def __init__(self):
            self.d = x

        @stx.compute
        def apply(self, y):
            return _positive_diagonal(self.d) @ y

    class Model(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.d = torch.nn.Parameter(x.clone())

        @stx.compute
        def forward(self, y):
            return _positive_diagonal(self.d) @ y

    with warnings.catch_warnings(record=True) as seen:
        for offset, fn in enumerate([build(i) for i in range(10)]):
            for inputs in (x, torch.tensor([1.0, 2.0, 4.0])):
                torch.testing.assert_close(fn(inputs), inputs * (inputs + offset))
        plain, model = Plain(), Model()
        for fn in (lambda y: plain.apply(y), plain.apply, model):
            compiled = torch.compile(
                fn, backend="aot_eager", fullgraph=True, isolate_recompiles=True
            )
            for y in (x, x + 1):
                torch.testing.assert_close(compiled(y), x * y)
        plan = plain.apply.plan(x)
        compiled = torch.compile(plan, fullgraph=True, isolate_recompiles=True, backend="aot_eager")
        torch.testing.assert_close(compiled(plain.apply.build_queries(x)), x * x)
    assert not [
        w for w in seen if "Dynamo" in str(w.message) and "/src/structax/" in str(w.message)
    ]


def test_compute_diagram_forwards_builder_keywords():
    @stx.compute
    def build(*, checks, format):
        return stx.diag(checks) @ format

    with stx.use_backend("numpy"):
        graph = build.diagram(checks=np.ones(2), format=np.zeros(2)).source
        assert "checks: " in graph and "format: " in graph
        assert repr(build) == "<compute function build(*, checks, format)>"


# A compute function defined as `__call__` is a method like any other.


class CallableScale:
    def __init__(self, weight):
        self.weight = weight

    @stx.compute(optimize="joint", argnums=0)
    def __call__(self, x, shift=0.0):
        return stx.diag(self.weight + shift) @ x

    @stx.compute
    def apply(self, x: jax.Array):
        return stx.diag(self.weight) @ x


class InheritedScale(CallableScale):
    pass


@stx.compute(optimize="joint", argnums=0)
def standalone(a, x):
    return stx.diag(a) @ x


@dataclass
class RunConfig:
    solver: object = standalone


class StandaloneHolder:
    f = standalone


class CallAlias:
    g = CallableScale.__call__


@dataclass(slots=True)
class SlottedScale:
    weight: jax.Array

    @stx.compute
    def f(self, x):
        return stx.diag(self.weight) @ x


class OverreachingScale:
    def __init__(self, weight):
        self.weight = weight

    @stx.compute(optimize="joint", argnums=1)
    def __call__(self, x):
        return stx.diag(self.weight) @ x


class Pairing:
    def __init__(self, weight):
        self.weight = weight

    @stx.compute(optimize="joint")
    def __call__(self, other):
        return stx.diag(self.weight) @ other.weight


def _entry_points(model):
    """Each spelling of one call: implicit, through the instance and through the class."""
    return {
        "implicit": lambda *args, **kwargs: model(*args, **kwargs),
        "instance": model.__call__,
        "class": partial(type(model).__call__, model),
    }


@pytest.mark.parametrize("kind", [CallableScale, InheritedScale])
def test_compute_call_gives_every_entry_point_one_receiver(kind):
    weight, x = jnp.array([2.0, 3.0]), jnp.array([1.0, -1.0])
    model = kind(weight)
    names = []
    for name, call in _entry_points(model).items():
        np.testing.assert_allclose(call(x), weight * x)
        np.testing.assert_allclose(call(x, 1.0), (weight + 1) * x)
        np.testing.assert_allclose(call(x, shift=2.0), (weight + 2) * x)
        gradient = jax.grad(lambda w, call=call: call(x * w).sum())(jnp.array([1.0, 1.0]))
        np.testing.assert_allclose(gradient, weight * x)
        changed = jax.jit(lambda w, x, name=name: _entry_points(kind(w))[name](x))
        for current in (weight, 2 * weight):
            np.testing.assert_allclose(changed(current, x), current * x)
        names.append(name)
    assert names == ["implicit", "instance", "class"]
    # Inspection binds the receiver the same way: `argnums=0` selects `x`, never `self`.
    bound, unbound = model.__call__, kind.__call__
    planned = bound.plan(x)
    assert unbound.plan(model, x) is planned
    assert planned.objective.names == ("x", "shift")
    assert planned.objective.argnums == (0,)
    assert bound.explain(x) == unbound.explain(model, x)
    assert bound.cost(x) == unbound.cost(model, x)
    np.testing.assert_allclose(bound.results(x).unwrap(), unbound.results(model, x).unwrap())
    assert str(bound.program(x)) == str(unbound.program(model, x))
    fast, class_fast = (
        bound.with_options(verify_residuals=False),
        unbound.with_options(verify_residuals=False),
    )
    assert (
        fast.verify_residuals == class_fast.verify_residuals is False
        and bound.verify_residuals is True
    )
    assert fast.plan(x) is class_fast.plan(model, x) is not planned
    np.testing.assert_allclose(fast(x), class_fast(model, x))
    assert inspect.signature(bound) == inspect.signature(lambda x, shift=0.0: None)
    assert repr(bound) == "<compute function __call__(x, shift=0.0)>"
    assert bound.__name__ == "__call__"


def test_compute_call_rejects_argnums_beyond_its_receiver_free_signature():
    model, x = OverreachingScale(jnp.array([2.0, 3.0])), jnp.array([1.0, -1.0])
    calls = [*_entry_points(model).values(), model.__call__.plan]
    calls.append(partial(OverreachingScale.__call__.plan, model))
    for call in calls:
        with pytest.raises(ValueError, match="argnums index 1 is outside the bound signature"):
            call(x)


def test_compute_call_on_another_instance_binds_only_its_receiver():
    first, second = Pairing(jnp.array([2.0, 3.0])), Pairing(jnp.array([5.0, 7.0]))
    for name, call in _entry_points(first).items():
        np.testing.assert_allclose(call(second), [10.0, 21.0], err_msg=name)
    np.testing.assert_allclose(second(first), [10.0, 21.0])
    np.testing.assert_allclose(second(second), [25.0, 49.0])
    assert first.__call__.plan(second).objective.names == ("other",)

    class Holder:
        held = first.__call__

    # A bound compute function is not a descriptor: a class attribute stays bound.
    np.testing.assert_allclose(Holder().held(second), [10.0, 21.0])
    np.testing.assert_allclose(Holder.held(second), [10.0, 21.0])


def test_bound_compute_call_copies_and_pickles_without_touching_its_receiver():
    model, x = CallableScale(jnp.array([2.0, 3.0])), jnp.array([1.0, -1.0])
    state = dict(vars(model))
    bound = model.__call__
    assert not any(hasattr(bound, name) for name in ("__self__", "__func__", "__dict__"))
    assert copy.copy(bound) is bound
    assert pickle.loads(pickle.dumps(CallableScale.__call__)) is CallableScale.__call__
    fast = bound.with_options(verify_residuals=False)
    twins = [copy.deepcopy(bound), pickle.loads(pickle.dumps(bound))]
    twins += [copy.deepcopy(fast), pickle.loads(pickle.dumps(fast))]
    model.weight = jnp.array([4.0, 5.0])
    # Copies own a copy of the receiver; the original follows its own receiver.
    for twin in twins:
        np.testing.assert_allclose(twin(x), [2.0, -3.0])
    assert [twin.verify_residuals for twin in twins] == [True, True, False, False]
    np.testing.assert_allclose(bound(x), [4.0, -5.0])
    for call in _entry_points(model).values():
        call(x)
    assert vars(model).keys() == state.keys()


def test_bound_compute_functions_transform_directly_under_jax_jit():
    model, x = CallableScale(jnp.array([2.0, 3.0])), jnp.array([1.0, -1.0])
    for bound in (model.apply, model.__call__, model.apply.with_options(verify_residuals=False)):
        np.testing.assert_allclose(jax.jit(bound)(x), model.weight * x)
        np.testing.assert_allclose(jax.grad(lambda x, f=bound: f(x).sum())(x), model.weight)


def test_bound_compute_function_reports_its_definition_metadata():
    model = CallableScale(jnp.array([2.0, 3.0]))
    bound, definition = model.apply, CallableScale.apply
    assert bound.__qualname__ == definition.__qualname__ == "CallableScale.apply"
    assert bound.__module__ == definition.__module__ == __name__
    assert bound.__annotations__ == definition.__annotations__ == {"x": jax.Array}
    assert (bound.__name__, bound.__doc__) == ("apply", None)
    assert type(bound).__module__ == "structax.api.entry"


def test_class_level_compute_call_takes_its_receiver_by_keyword():
    model, x = CallableScale(jnp.array([2.0, 3.0])), jnp.array([1.0, -1.0])
    np.testing.assert_allclose(CallableScale.__call__(self=model, x=x), model.weight * x)
    np.testing.assert_allclose(CallableScale.apply(self=model, x=x), model.weight * x)
    assert CallableScale.__call__.plan(self=model, x=x) is model.__call__.plan(x)
    with pytest.raises(TypeError, match="missing its receiver"):
        CallableScale.__call__(x=x)


def test_storing_a_compute_function_on_a_class_leaves_it_unchanged():
    a, x = jnp.array([2.0, 3.0]), jnp.array([1.0, -1.0])
    # `standalone` is a field default and a class attribute elsewhere; `a` stays argument 0.
    for call in (standalone, RunConfig().solver, StandaloneHolder.f):
        np.testing.assert_allclose(call(a, x), a * x)
        assert call.plan(a, x).objective.names == ("a", "x")
        assert call.plan(a, x).objective.argnums == (0,)
    assert pickle.loads(pickle.dumps(standalone)) is standalone
    # An alias in another class does not take `__call__` from its defining class.
    assert CallAlias.g is CallableScale.__call__
    model = CallableScale(a)
    assert pickle.loads(pickle.dumps(CallableScale.__call__)) is CallableScale.__call__
    assert model.__call__.__reduce__() == (getattr, (model, "__call__"))
    assert CallAlias.g.plan(model, x).objective.names == ("x", "shift")


def test_compute_method_of_a_slotted_dataclass_pickles_and_switches_checks():
    model, x = SlottedScale(jnp.array([2.0, 3.0])), jnp.array([1.0, -1.0])
    assert pickle.loads(pickle.dumps(SlottedScale.f)) is SlottedScale.f
    np.testing.assert_allclose(SlottedScale.f(model, x), model.weight * x)
    fast = model.f.with_options(verify_residuals=False)
    assert fast.verify_residuals is False
    for bound in (model.f, fast):
        restored = pickle.loads(pickle.dumps(bound))
        assert restored.verify_residuals == bound.verify_residuals
        np.testing.assert_allclose(restored(x), model.weight * x)
        np.testing.assert_allclose(bound(x), model.weight * x)


def test_bound_compute_function_type_pickles_by_reference():
    kind = type(CallableScale(jnp.array([2.0, 3.0])).apply)
    assert type(kind.__module__) is str
    for protocol in range(pickle.HIGHEST_PROTOCOL + 1):
        assert pickle.loads(pickle.dumps(kind, protocol=protocol)) is kind
