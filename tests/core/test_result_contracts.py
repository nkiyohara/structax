"""Nested results preserve shared values and apply each enclosing failure."""

from dataclasses import dataclass

import numpy as np
import pytest

import structax as stx
from structax.fields import PyTreeNode, static


def result(value, status=stx.Status.OK):
    return stx.Result(value, np.asarray(status, dtype=np.int32), stx.Diagnostics())


def test_distinct_nested_results_preserve_each_value_and_container():
    answers = stx.values(tuple(result({"val": result(np.asarray(float(i)))}) for i in range(12)))
    np.testing.assert_array_equal([answer["val"] for answer in answers], np.arange(12))
    assert len({id(answer) for answer in answers}) == len(answers)


def test_repeated_references_share_the_projection_in_the_same_status_scope():
    child = result(np.array([1.0, 2.0]))
    shared = {"val": child}
    parent = result([shared, shared, {"val": child}])
    first, second = stx.values((parent, parent))
    assert first is second and first[0] is first[1]
    assert first[0]["val"] is first[2]["val"]
    np.testing.assert_array_equal(first[0]["val"], child.value)


@dataclass(frozen=True)
class Record(PyTreeNode):
    data: object
    metadata: object = static()


@dataclass(frozen=True)
class Opaque(PyTreeNode):
    _result_tree_leaf = True
    data: object


def test_parent_failure_masks_nested_results_and_only_dynamic_record_fields():
    data = np.array([2.0, 3.0])
    good = result(data)
    opaque = Opaque(data)
    record = Record((data, opaque), metadata=good)
    failed = result((good, record), stx.Status.VIOLATED)
    ((nested, projected), unaffected) = stx.values((failed, good))
    assert np.isnan(nested).all() and np.isnan(projected.data[0]).all()
    assert projected.metadata is good and projected.data[1] is opaque
    np.testing.assert_array_equal(unaffected, data)
    with pytest.raises(stx.NumericalError) as caught:
        stx.values(failed, errors="raise")
    assert caught.value.status == stx.Status.VIOLATED


@pytest.mark.parametrize("dtype", [np.int32, np.bool_])
def test_failed_parent_of_exact_leaf_raises(dtype):
    failed = result(result(np.asarray(1, dtype=dtype)), stx.Status.VIOLATED)
    with pytest.raises(stx.NumericalError) as caught:
        stx.values(failed)
    assert caught.value.status == stx.Status.VIOLATED


@pytest.mark.parametrize("dtype", [np.int32, np.bool_])
def test_explicit_nan_accepts_exact_results_when_ok(dtype):
    tree = {"answers": [result(np.ones(2)), result(np.array(1, dtype=dtype))]}
    assert stx.values(tree, errors="nan")["answers"][1] == 1
    with pytest.raises(ValueError, match="errors"):
        stx.values(tree, errors=None)
    tree["answers"][1] = result(np.array(1, dtype=dtype), stx.Status.VIOLATED)
    with pytest.raises(stx.NumericalError, match="answers"):
        stx.values(tree, errors="nan")


def test_explicit_nan_allows_inexact_results_and_ignores_static_metadata():
    tree = result(Record(result(np.ones(2)), metadata=np.array(1)))
    assert stx.values(tree, errors="nan").metadata == 1
    np.testing.assert_array_equal(stx.values(tree, errors="nan").data, np.ones(2))


@pytest.mark.parametrize("kind", ["inertia", "einsum"])
def test_explicit_nan_validator_finds_exact_query_roots_in_mixed_trees(kind):
    a = stx.diag(np.array([1.0, -2.0]), stx.hermitian)
    query = stx.linalg.inertia(a) if kind == "inertia" else stx.einsum("i->i", np.arange(3))
    answers = stx.results({"trace": stx.trace(a), "exact": query})
    np.testing.assert_array_equal(
        stx.compute({"trace": stx.trace(a), "exact": query}, errors="nan")["exact"],
        answers["exact"].value,
    )
    np.testing.assert_array_equal(
        stx.values(answers, errors="nan")["exact"], answers["exact"].value
    )
    failed = result(answers["exact"].value, stx.Status.VIOLATED)
    with pytest.raises(stx.NumericalError, match="exact"):
        stx.values({**answers, "exact": failed}, errors="nan")


def test_batch_status_masks_whole_matrix_when_column_count_equals_batch_size():
    data = np.arange(27.0).reshape(3, 3, 3)
    whole = stx.values(result(data, [0, stx.Status.VIOLATED, 0]))
    assert np.isnan(whole[1]).all()
    np.testing.assert_equal(whole[[0, 2]], data[[0, 2]])
    status = np.diag([stx.Status.UNRESOLVED] * 3)
    columns = stx.values(result(data, status))
    np.testing.assert_equal(columns, np.where(status[:, None, :] == 0, data, np.nan))


def test_mapped_scalar_status_keeps_its_axis_for_square_batches_of_vectors():
    import jax
    import jax.numpy as jnp

    values = jnp.arange(9.0).reshape(3, 3)
    codes = jnp.array([0, stx.Status.VIOLATED, 0])
    answers = jax.vmap(lambda v, s: stx.Result(v, s, stx.Diagnostics()))(values, codes)
    assert answers.status_axes == ("batch",)
    np.testing.assert_array_equal(
        stx.values(answers), np.where(codes[:, None] == 0, values, np.nan)
    )


def test_raising_a_nested_result_reports_its_output_path():
    failed = result(np.array(2.0), stx.Status.UNRESOLVED)
    with pytest.raises(stx.NumericalError, match=r"output\['answers'\]\[1\].*UNRESOLVED"):
        stx.values({"answers": [result(np.ones(2)), failed]}, errors="raise")


def test_traced_failure_reports_concrete_measurements_and_its_output_path():
    import jax
    import jax.numpy as jnp

    @jax.jit
    def checked(code, residual):
        diagnostics = stx.Diagnostics(backward_error=residual, iterations=7, origin="solve")
        answer = stx.Result(jnp.array(2.0), code, diagnostics)
        return stx.values({"fit": answer}, errors="raise")["fit"]

    with pytest.raises(RuntimeError, match=r"output\['fit'\].*VIOLATED.*iterations=7") as error:
        checked(jnp.int32(stx.Status.VIOLATED), jnp.array(1e-3)).block_until_ready()
    assert "backward_error=()" not in str(error.value)
    assert "origin='solve'" in str(error.value)


def test_explicit_axes_disambiguate_square_values():
    data = np.ones((2, 2))
    status = np.array([0, 1])
    for axis in ("batch", "column"):
        result = stx.Result(data, status, stx.Diagnostics(), status_axes=(axis,))
        values = stx.values(result, errors="nan")
        assert np.isnan(values[1, 0]) == (axis == "batch")
        assert np.isnan(values[0, 1]) == (axis == "column")
    with pytest.raises(ValueError, match="status_axes"):
        stx.Result(data, status, stx.Diagnostics(), status_axes=("row",))


@pytest.mark.parametrize("name", ["jax", "torch"])
def test_mapped_column_status_preserves_both_roles(name):
    if name == "jax":
        from jax import numpy as xp
        from jax import vmap
    else:
        xp = pytest.importorskip(name)
        from torch import vmap

        from structax.backends import by_name

        by_name("torch")

    def answer(x, codes):
        return stx.Result(x, codes, stx.Diagnostics(), status_axes=("column",))

    data = xp.ones((2, 2, 2))
    codes = xp.asarray([[0, 1], [0, 0]])
    result = vmap(answer)(data, codes)
    assert result.status_axes == ("batch", "column")
    np.testing.assert_equal(
        np.asarray(stx.values(result)),
        np.where(np.asarray(codes)[:, None, :], np.nan, np.asarray(data)),
    )


def test_successful_integer_output_executes_sibling_callback():
    calls = []

    def action(x):
        calls.append(x)
        return 2 * x

    with stx.use_backend("numpy"):
        matrix = stx.linear(action, (2, 2), np.float64)
        a = stx.diag(np.array([2.0, 3.0]), stx.hermitian)

        @stx.compute(errors="nan")
        def mixed(x):
            return {"action": matrix @ x, "counts": stx.linalg.inertia(a)}

        b = np.arange(2.0)
        queries = mixed.build_queries(b)
        planned = mixed.plan(b)
        for call in (
            lambda: stx.compute(queries, errors="nan"),
            lambda: planned(queries, errors="nan"),
            lambda: mixed(b),
        ):
            actual = call()
            np.testing.assert_array_equal(actual["counts"], [2, 0, 0])
            np.testing.assert_array_equal(actual["action"], 2 * b)
            assert len(calls) == 1
            calls.clear()
        np.testing.assert_array_equal(mixed.results(b)["action"].unwrap(), 2 * b)
        assert len(calls) == 1


def test_numerical_rule_without_a_named_method_is_not_exact():
    from structax.operators import Diagonal
    from structax.queries import Trace
    from structax.rules import Rules, reduction

    @reduction(Trace, guarantee="numerical")
    def estimate(a: Diagonal):
        return a.values[0] * int(a.shape[0])

    query = stx.trace(stx.diag(np.arange(1.0, 5.0)))
    plan = stx.plan(query, rules=Rules((estimate,)))
    assert not plan.methods and not plan.exact
    np.testing.assert_equal(np.asarray(plan(query)), 4.0)
    exact = stx.plan(query)
    assert exact.exact
    np.testing.assert_equal(np.asarray(exact(query)), 10.0)


def test_worst_status_includes_stored_checks_and_respects_opaque_boundaries():
    from typing import NamedTuple

    from structax.operators import Guarded
    from structax.result import worst_status

    @dataclass(frozen=True, slots=True)
    class Estimate:
        status: object

    class Step(NamedTuple):
        status: object

    with stx.use_backend("numpy"):
        guarded = Guarded(stx.diag(np.ones(2)), np.array(1))
        failed = stx.factor(stx.dense(-np.eye(2), stx.positive_definite))
        assert worst_status(guarded) == stx.Status.NOT_CONVERGED
        assert worst_status(failed) == failed.status != stx.Status.OK
        assert worst_status(result(Estimate(np.array(2)))) == stx.Status.UNRESOLVED
        assert worst_status((guarded, Step(np.array([0, 3])))) == stx.Status.VIOLATED
        assert worst_status(Opaque(failed)) == failed.status
        assert worst_status({}) == stx.Status.OK


def test_foreign_computed_descriptor_is_not_a_check():
    import jax

    from structax.result import worst_status

    class Computed:
        def __get__(self, obj, owner):
            pytest.fail("evaluated computed status")

        def __set__(self, obj, value):
            pass

    @jax.tree_util.register_dataclass
    @dataclass
    class State:
        status: object

    State.status = Computed()
    state = State(np.array(3))
    assert worst_status(state) == stx.Status.OK
    with pytest.raises(TypeError, match="stored status"):
        stx.recover(state, state)
