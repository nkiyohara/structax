"""The same query builder can run eagerly, under transforms, or as a fixed plan."""

import inspect
from collections import namedtuple
from dataclasses import dataclass

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import structax as stx
from structax.api import clear_plan_caches
from structax.api.plans import _compile_rule_plan
from structax.fields import Structured, static
from structax.result import values


@pytest.mark.parametrize("backend", ["numpy", "jax", "torch"])
@pytest.mark.parametrize("configured", [False, True])
def test_execution_and_inspection(backend, configured):
    xp = pytest.importorskip("torch") if backend == "torch" else {"jax": jnp, "numpy": np}[backend]
    diagonal, rhs = xp.asarray([2.0, 4.0]), xp.asarray([6.0, 8.0])
    options = dict(check=False, limits=stx.Limits(form=0)) if configured else {}

    def build(K, *, return_result, check, limits, rules, self):
        """Request two GP terms."""
        return {"terms": [stx.solve(K, return_result), stx.logdet(K)]}

    # Every builder keyword, including the execution options, is forwarded unchanged.
    run = stx.compute(**options)(build) if configured else stx.compute(build)
    assert run.__wrapped__ is build
    assert (run.__name__, run.__doc__) == (build.__name__, build.__doc__)
    assert inspect.signature(run) == inspect.signature(build)
    kwargs = dict(return_result=rhs, check=None, limits=None, rules=None, self=None)
    with stx.use_backend(backend):
        K = stx.diag(diagonal, stx.positive_definite)
        queries = run.queries(K, **kwargs)
        assert run.plan(K, **kwargs) is stx.plan(queries, **options)
        assert run.explain(K, **kwargs) == stx.explain(queries, **options)
        assert run.cost(K, **kwargs) == stx.cost(queries, **options)
        raw = run(K, **kwargs)["terms"]
        assert isinstance(raw[0], type(rhs))
        np.testing.assert_allclose(raw[0], [3.0, 2.0])
        np.testing.assert_allclose(raw[1], np.log(8))
        checked = run.result(K, **kwargs)
        assert checked["terms"][0].ok
        np.testing.assert_allclose(stx.unwrap(checked)["terms"][0], raw[0])

        @stx.compute(return_result=True)
        def checked_solve(K, b):
            return stx.solve(K, b)

        assert isinstance(checked_solve(K, rhs), stx.Result)


def test_cache_under_jit_and_grad():
    @jax.jit
    @stx.compute
    def solve(K, y):
        return stx.solve(K, y)

    diagonal = jnp.array([2.0, 4.0, 5.0])
    K, y = stx.diag(diagonal), jnp.ones_like(diagonal)
    clear_plan_caches()
    np.testing.assert_allclose(solve(K, y), y / diagonal)
    np.testing.assert_allclose(solve(K, 2 * y), 2 * y / diagonal)
    grad = jax.grad(lambda d: solve(stx.diag(d), y).sum())(diagonal)
    np.testing.assert_allclose(grad, -y / diagonal**2)
    assert _compile_rule_plan.cache_info().misses == 1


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
                plans[0](gp_terms.queries(other, np.ones(other.shape[0])))
        before = _compile_rule_plan.cache_info()
        with pytest.raises(ValueError):
            gp_terms(ops[0], np.ones(3))
        assert _compile_rule_plan.cache_info() == before
        np.testing.assert_allclose(plans[0](gp_terms.queries(ops[0], y))[0], y / d)


def test_relational_plan_mixes_contractions_and_regular_queries():
    @stx.compute(check=False, limits=stx.Limits(form=4))
    def terms(a):
        return stx.einsum("ij,ji->", a, a), stx.trace(stx.diag(a[0]))

    a = np.array([[1.0, 2.0], [3.0, 4.0]])
    with stx.use_backend("numpy"):
        expected = (np.trace(a @ a), a[0].sum())
        for raw in (terms(a), terms.plan(a)(terms.queries(a))):
            np.testing.assert_allclose(raw, expected)
        checked = terms.result(a)
        assert all(item.ok for item in checked)
        np.testing.assert_allclose(stx.unwrap(checked), expected)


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
    answer = solve.result(d)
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


def test_torch_compile():
    torch = pytest.importorskip("torch")

    @torch.compile(backend="eager")
    @stx.compute
    def apply(K, x):
        return K @ x

    d = torch.tensor([2.0, 4.0], requires_grad=True)
    x = torch.tensor([3.0, 5.0])
    result = apply(stx.diag(d), x)
    torch.testing.assert_close(result, d * x)
    torch.testing.assert_close(torch.autograd.grad(result.sum(), d)[0], x)


def test_values_preserves_nested_containers_and_static_fields():
    @dataclass(frozen=True)
    class Record(Structured):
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
    np.testing.assert_allclose(model.f.result(x).unwrap(), [2, 4])
    plan = model.f.plan(x)
    assert model.f.explain(x) == plan.explain() and model.f.cost(x) == plan.cost()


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


def test_torch_compile_contraction_and_fixed_plan():
    torch = pytest.importorskip("torch")

    @stx.compute
    def multiply(x, y):
        return stx.einsum("ij,j->i", x, y)

    x = torch.arange(6.0, requires_grad=True).reshape(2, 3)
    y = torch.tensor([1.0, 2.0, 3.0])
    expected = x @ y
    for actual in (
        torch.compile(multiply, backend="eager")(x, y),
        multiply.plan(x, y).compile(backend="eager")(multiply.queries(x, y)),
    ):
        torch.testing.assert_close(actual, expected)
        torch.testing.assert_close(torch.autograd.grad(actual.sum(), x)[0], y.expand_as(x))


def test_raw_exact_failure_reports_numerical_error():
    @stx.compute
    def counts(a):
        return stx.inertia(stx.dense(a, stx.hermitian))

    with stx.use_backend("numpy"):
        a = np.diag([np.nan, 1.0])
        assert counts.result(a).status == stx.Status.UNRESOLVED
        with pytest.raises(stx.NumericalError) as err:
            counts(a)
        assert err.value.status == stx.Status.UNRESOLVED
        x = np.array([2**62 + 3, 0], dtype=np.int64)
        np.testing.assert_array_equal(stx.compute(stx.einsum("i->i", x)), x, strict=True)
