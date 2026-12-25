"""The public query entry points and an optional shape-checking example."""

import runpy
import shutil
import subprocess
import sys
from pathlib import Path
from textwrap import dedent

import jax.numpy as jnp
import numpy as np
import pytest

import structax as stx


def _assert_same_tree(queries, answers):
    if isinstance(queries, stx.api.Query):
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
        _assert_same_tree(queries, stx.results(queries))
        _assert_same_tree(queries, stx.plan(queries).results(queries))


@pytest.mark.parametrize("tool", ["mypy", "pyright"])
def test_consumer_static_result_types(tmp_path, tool):
    executable = shutil.which(tool)
    if executable is None:
        pytest.skip(f"{tool} is needed for the consumer type check")
    if tool == "mypy":
        checker = [executable, "--python-executable", sys.executable]
    else:
        checker = [executable, "--pythonpath", sys.executable]

    consumer = tmp_path / "consumer.py"
    source = dedent("""\
        from collections.abc import Mapping
        from typing import Any, assert_type

        import jax
        import jax.numpy as jnp
        import structax as stx
        from structax.api import QueryTree, ResultTree
        from structax.rules import Rules, Provider
        from structax.rules.codecs import Codecs
        from structax.kernels.callbacks import (
            ActionCallback, OperatorFactory, TileCallback, TreeCallback,
        )

        assert_type(stx.methods.SLQ(16), stx.methods.SLQ)
        assert_type(stx.methods.Hutchinson(16), stx.methods.Hutchinson)
        assert_type(stx.methods.HutchPP(16), stx.methods.HutchPP)
        assert_type(stx.methods.XTrace(16), stx.methods.XTrace)
        assert_type(stx.methods.XDiag(16), stx.methods.XDiag)
        assert_type(stx.methods.Nystrom(16), stx.methods.Nystrom)
        assert_type(stx.methods.PivotedCholesky(16), stx.methods.PivotedCholesky)
        assert_type(stx.methods.GraphProbing((0,), (0,)), stx.methods.GraphProbing)
        assert_type(stx.api.default_rules, Rules)
        assert stx.api.default_rules.codecs is not None
        assert_type(stx.api.default_rules.codecs, Codecs)
        custom = assert_type(stx.rules.Provider("test.extension", 1), Provider)
        library = assert_type(stx.rules.Rules.compose(stx.api.default_rules, custom), Rules)
        K = stx.diag(jnp.array([2.0, 3.0]))
        b = jnp.ones(2)
        def product(left: stx.Operator, right: stx.Operator, vector: jax.Array) -> stx.api.Query:
            matrix = assert_type(left @ right, stx.Operator)
            return matrix @ vector

        stx.linear(lambda x, scale: scale * x, (2, 2), b.dtype, inputs=(b,))
        action: ActionCallback = lambda x: x
        tile: TileCallback = lambda x, y, scale: scale * x @ y.T
        residual: TreeCallback[Any] = lambda state, target: state - target
        build: OperatorFactory[stx.Operator] = lambda d: stx.diag(d)
        rhs, determinant = stx.solve(K, b), stx.logdet(K)
        answer = stx.results(rhs, rules=library)
        assert_type(answer, stx.Result[Any])
        assert_type(stx.results(rhs, optimize="joint", wrt=(b,)), stx.Result[Any])

        @stx.compute(optimize="joint", argnums=0)
        def scaled(theta: jax.Array, y: jax.Array) -> stx.api.Query:
            return stx.solve(stx.diag(jnp.exp(theta)), y)

        assert_type(scaled.plan(b, b), stx.api.Plan)
        answer.value
        answer.status
        answer.unwrap()

        pair = rhs, determinant
        left, right = stx.results(pair)
        assert_type(left, stx.Result[Any])
        assert_type(right, stx.Result[Any])
        assert_type(stx.results((rhs, rhs, rhs)),
                    tuple[stx.Result[Any], stx.Result[Any], stx.Result[Any]])
        assert_type(stx.results((rhs, rhs, rhs, rhs)),
                    tuple[stx.Result[Any], stx.Result[Any], stx.Result[Any], stx.Result[Any]])
        homogeneous = [rhs, rhs]
        assert_type(stx.results(homogeneous), list[stx.Result[Any]])

        def variable(queries: tuple[stx.api.Query, ...]) -> tuple[stx.Result[Any], ...]:
            return assert_type(stx.results(queries),
                               tuple[stx.Result[Any], ...])

        def lookup(queries: Mapping[str, stx.api.Query]) -> stx.Result[Any]:
            return assert_type(stx.results(queries)["rhs"], stx.Result[Any])

        assert_type(stx.results({"rhs": rhs})["rhs"], stx.Result[Any])
        assert_type(stx.results({0: rhs})[0], stx.Result[Any])

        assert_type(stx.results({"nested": [(rhs, {"determinant": determinant})]}), ResultTree)

        def nested(tree: QueryTree) -> ResultTree:
            return assert_type(stx.results(tree), ResultTree)
        assert_type(stx.plan(rhs).results(rhs), stx.Result[Any])
        assert_type(stx.plan(pair).results(pair),
                    tuple[stx.Result[Any], stx.Result[Any]])
        assert_type(stx.plan(homogeneous).results(homogeneous), list[stx.Result[Any]])
        assert_type(stx.plan({"rhs": rhs}).results({"rhs": rhs})["rhs"],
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
        "stx.rules.Rules.compose(7)",
        'stx.compute(optimize="joint", wrt=(0,))',
        'stx.compute(optimize="joint", argnums=("theta",))',
        'stx.compute(rhs, optimize="joint", argnums=0)',
        'stx.plan(rhs, optimize="auto")',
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
        return stx.compute(stx.apply(K, x), errors="raise")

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
    for results in (stx.results(queries), plan.results(queries)):
        assert type(results) is dict
        assert type(results["both"]) is pair
        np.testing.assert_array_equal(results["both"].product.unwrap(), [2, 3])
        assert results["both"].trace.unwrap() == 5


def test_source_comparison_preserves_new_errors_and_multiplicity():
    root = Path(__file__).resolve().parents[2]
    errors = runpy.run_path(str(root / "scripts/check_typing.py"))["errors"]
    old = dict(file="a.py", line=1, code="assignment", message="expected int", severity="error")
    moved = dict(old, line=42)
    before = errors([old, dict(old, severity="note")])
    assert errors([moved]) == before
    assert errors([old, moved]) - before == before
    for change in (dict(file="b.py"), dict(code="return-value"), dict(message="expected str")):
        after = errors([old | change])
        assert after - before == after
