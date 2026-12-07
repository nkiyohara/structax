"""The public query entry points and an optional shape-checking example."""

import shutil
import subprocess
import sys
from textwrap import dedent

import jax.numpy as jnp
import numpy as np
import pytest

import structax as sx


def _assert_same_tree(queries, answers):
    if isinstance(queries, sx.Query):
        assert isinstance(answers, sx.Result)
        np.testing.assert_array_equal(answers.value, sx.compute(queries).value)
        return
    assert type(queries) is type(answers)
    if isinstance(queries, dict):
        assert queries.keys() == answers.keys()
        queries, answers = queries.values(), answers.values()
    for child, result in zip(queries, answers, strict=True):
        _assert_same_tree(child, result)


def test_queries_keep_their_runtime_tree():
    operator = sx.diag(jnp.array([2.0, 3.0]), sx.positive_definite)
    solve = sx.solve(operator, jnp.ones(2))
    determinant = sx.logdet(operator)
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
        _assert_same_tree(queries, sx.compute(queries))
        _assert_same_tree(queries, sx.plan(queries)(queries))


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
        import structax as sx
        from structax.api import Queries, Results

        K = sx.diag(jnp.array([2.0, 3.0]))
        b = jnp.ones(2)
        def product(left: sx.Operator, right: sx.Operator, vector: jax.Array) -> sx.Query:
            matrix = assert_type(left @ right, sx.Operator)
            return matrix @ vector

        sx.linear(lambda x, scale: scale * x, (2, 2), b.dtype, inputs=(b,))
        rhs, determinant = sx.solve(K, b), sx.logdet(K)
        answer = sx.compute(rhs)
        assert_type(answer, sx.Result[Any])
        answer.value
        answer.status
        answer.unwrap()

        pair = rhs, determinant
        left, right = sx.compute(pair)
        assert_type(left, sx.Result[Any])
        assert_type(right, sx.Result[Any])
        assert_type(sx.compute((rhs, rhs, rhs)),
                    tuple[sx.Result[Any], sx.Result[Any], sx.Result[Any]])
        assert_type(sx.compute((rhs, rhs, rhs, rhs)),
                    tuple[sx.Result[Any], sx.Result[Any], sx.Result[Any], sx.Result[Any]])
        homogeneous = [rhs, rhs]
        assert_type(sx.compute(homogeneous), list[sx.Result[Any]])

        def variable(queries: tuple[sx.Query, ...]) -> tuple[sx.Result[Any], ...]:
            return assert_type(sx.compute(queries), tuple[sx.Result[Any], ...])

        def lookup(queries: Mapping[str, sx.Query]) -> sx.Result[Any]:
            return assert_type(sx.compute(queries)["rhs"], sx.Result[Any])

        assert_type(sx.compute({"rhs": rhs})["rhs"], sx.Result[Any])
        assert_type(sx.compute({0: rhs})[0], sx.Result[Any])

        assert_type(sx.compute({"nested": [(rhs, {"determinant": determinant})]}), Results)

        def nested(tree: Queries) -> Results:
            return assert_type(sx.compute(tree), Results)
        assert_type(sx.plan(rhs)(rhs), sx.Result[Any])
        assert_type(sx.plan(pair)(pair), tuple[sx.Result[Any], sx.Result[Any]])
        assert_type(sx.plan(homogeneous)(homogeneous), list[sx.Result[Any]])
        assert_type(sx.plan({"rhs": rhs})({"rhs": rhs})["rhs"], sx.Result[Any])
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
        "sx.compute([1, 'bad'])",
        "sx.compute('bad')",
        "sx.compute({'nested': [['bad']]})",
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

    operator_shape = Shaped[sx.Operator, "m n"]
    vector_shape = Float[Array, "n"]

    @jaxtyped(typechecker=None)
    def apply_checked(K: operator_shape, x: vector_shape):
        if not isinstance(K, operator_shape):
            raise TypeError("K must be an operator of shape (m, n)")
        if not isinstance(x, vector_shape):
            raise TypeError("x must be a float vector with length equal to K's column count")
        return sx.compute(sx.apply(K, x)).unwrap()

    K = sx.dense(jnp.ones((2, 3)))
    np.testing.assert_array_equal(apply_checked(K, jnp.ones(3)), [3, 3])
    with pytest.raises(TypeError, match="length equal to K's column count"):
        apply_checked(K, jnp.ones(2))


def test_query_containers_accept_mappings_and_preserve_namedtuples():
    from collections import UserDict, namedtuple

    pair = namedtuple("Pair", "product trace")
    a = sx.diag(np.array([2.0, 3.0]))
    queries = UserDict({"both": pair(a @ np.ones(2), sx.trace(a))})
    plan = sx.plan(queries)
    assert plan is sx.plan(dict(queries))
    for results in (sx.compute(queries), plan(queries)):
        assert type(results) is dict
        assert type(results["both"]) is pair
        np.testing.assert_array_equal(results["both"].product.unwrap(), [2, 3])
        assert results["both"].trace.unwrap() == 5
