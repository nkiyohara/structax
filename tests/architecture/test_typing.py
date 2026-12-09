"""The public query entry points and an optional shape-checking example."""

import shutil
import subprocess
import sys
from textwrap import dedent

import jax.numpy as jnp
import numpy as np
import pytest

import structax as stx


def _assert_same_tree(queries, answers):
    if isinstance(queries, stx.Query):
        assert isinstance(answers, stx.Result)
        np.testing.assert_array_equal(answers.value, stx.compute(queries))
        return
    assert type(queries) is type(answers)
    if isinstance(queries, dict):
        assert queries.keys() == answers.keys()
        queries, answers = queries.values(), answers.values()
    for child, result in zip(queries, answers, strict=True):
        _assert_same_tree(child, result)


def test_queries_keep_their_runtime_tree():
    operator = stx.diag(jnp.array([2.0, 3.0]), stx.positive_definite)
    solve = stx.solve(operator, jnp.ones(2))
    determinant = stx.logdet(operator)
    shapes = (
        solve,
        (solve, determinant),
        (solve, determinant, solve),
        (solve, determinant, solve, determinant),
        (solve,) * 5,
        [solve, determinant],
        {"solve": solve, "determinant": determinant},
        {"nested": [(solve, {"determinant": determinant})], "empty": []},
    )
    for queries in shapes:
        _assert_same_tree(queries, stx.compute(queries, return_result=True))
        _assert_same_tree(queries, stx.plan(queries)(queries, return_result=True))


@pytest.mark.parametrize("tool", ["mypy", "pyright"])
def test_consumer_static_result_types(tmp_path, tool):
    executable = shutil.which(tool)
    if executable is None:
        pytest.skip(f"{tool} is needed for the consumer type check")
    if tool == "mypy":
        checker = [executable, "--python-executable", sys.executable, "--follow-imports=silent"]
    else:
        checker = [executable, "--pythonpath", sys.executable]

    consumer = tmp_path / "consumer.py"
    source = dedent("""\
        from collections.abc import Mapping
        from typing import Any, assert_type

        import jax
        import jax.numpy as jnp
        import structax as stx
        from structax.api import Queries, Results

        K = stx.diag(jnp.array([2.0, 3.0]))
        b = jnp.ones(2)
        def product(left: stx.Operator, right: stx.Operator, vector: jax.Array) -> stx.Query:
            matrix = assert_type(left @ right, stx.Operator)
            return matrix @ vector

        stx.linear(lambda x, scale: scale * x, (2, 2), b.dtype, inputs=(b,))
        rhs, determinant = stx.solve(K, b), stx.logdet(K)
        answer = stx.compute(rhs, return_result=True)
        assert_type(answer, stx.Result[Any])
        answer.value
        answer.status
        answer.unwrap()

        pair = rhs, determinant
        left, right = stx.compute(pair, return_result=True)
        assert_type(left, stx.Result[Any])
        assert_type(right, stx.Result[Any])
        assert_type(stx.compute((rhs, rhs, rhs), return_result=True),
                    tuple[stx.Result[Any], stx.Result[Any], stx.Result[Any]])
        assert_type(stx.compute((rhs, rhs, rhs, rhs), return_result=True),
                    tuple[stx.Result[Any], stx.Result[Any], stx.Result[Any], stx.Result[Any]])
        homogeneous = [rhs, rhs]
        assert_type(stx.compute(homogeneous, return_result=True), list[stx.Result[Any]])

        def variable(queries: tuple[stx.Query, ...]) -> tuple[stx.Result[Any], ...]:
            return assert_type(stx.compute(queries, return_result=True),
                               tuple[stx.Result[Any], ...])

        def lookup(queries: Mapping[str, stx.Query]) -> stx.Result[Any]:
            return assert_type(stx.compute(queries, return_result=True)["rhs"], stx.Result[Any])

        assert_type(stx.compute({"rhs": rhs}, return_result=True)["rhs"], stx.Result[Any])
        assert_type(stx.compute({0: rhs}, return_result=True)[0], stx.Result[Any])

        assert_type(stx.compute({"nested": [(rhs, {"determinant": determinant})]},
                                return_result=True), Results)

        def nested(tree: Queries) -> Results:
            return assert_type(stx.compute(tree, return_result=True), Results)
        assert_type(stx.plan(rhs)(rhs, return_result=True), stx.Result[Any])
        assert_type(stx.plan(pair)(pair, return_result=True),
                    tuple[stx.Result[Any], stx.Result[Any]])
        assert_type(stx.plan(homogeneous)(homogeneous, return_result=True), list[stx.Result[Any]])
        assert_type(stx.plan({"rhs": rhs})({"rhs": rhs}, return_result=True)["rhs"],
                    stx.Result[Any])
        """)

    def check(source):
        consumer.write_text(source)
        return subprocess.run(
            [*checker, consumer.name], cwd=tmp_path, capture_output=True, text=True, timeout=90
        )

    positive = check(source)
    assert positive.returncode == 0, positive.stdout + positive.stderr
    invalid = [
        "answer.stauts",
        "stx.compute([1, 'bad'])",
        "stx.compute('bad')",
        "stx.compute({'nested': [['bad']]})",
    ]
    negative = check(source + "\n".join(invalid) + "\n")
    assert negative.returncode != 0
    diagnostics = negative.stdout + negative.stderr
    assert "stauts" in diagnostics
    for line in range(source.count("\n") + 1, source.count("\n") + len(invalid) + 1):
        assert f":{line}:" in diagnostics, diagnostics


def test_optional_jaxtyping_operator_and_vector_shape():
    pytest.importorskip("jaxtyping")
    from jax import Array
    from jaxtyping import Float, Shaped, jaxtyped

    operator_shape = Shaped[stx.Operator, "m n"]
    vector_shape = Float[Array, "n"]

    @jaxtyped(typechecker=None)
    def apply_checked(K: operator_shape, x: vector_shape):
        if not isinstance(K, operator_shape):
            raise TypeError("K must be an operator of shape (m, n)")
        if not isinstance(x, vector_shape):
            raise TypeError("x must be a float vector with length equal to K's column count")
        return stx.compute(stx.apply(K, x), return_result=True).unwrap()

    K = stx.dense(jnp.ones((2, 3)))
    np.testing.assert_array_equal(apply_checked(K, jnp.ones(3)), [3, 3])
    with pytest.raises(TypeError, match="length equal to K's column count"):
        apply_checked(K, jnp.ones(2))


def test_query_containers_accept_mappings_and_preserve_namedtuples():
    from collections import UserDict, namedtuple

    pair = namedtuple("Pair", "product trace")
    a = stx.diag(np.array([2.0, 3.0]))
    queries = UserDict({"both": pair(a @ np.ones(2), stx.trace(a))})
    plan = stx.plan(queries)
    assert plan is stx.plan(dict(queries))
    for results in (stx.compute(queries, return_result=True), plan(queries, return_result=True)):
        assert type(results) is dict
        assert type(results["both"]) is pair
        np.testing.assert_array_equal(results["both"].product.unwrap(), [2, 3])
        assert results["both"].trace.unwrap() == 5
