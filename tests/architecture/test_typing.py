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


def _load_check_typing():
    root = Path(__file__).resolve().parents[2]
    return runpy.run_path(str(root / "scripts/check_typing.py"))


def _write_package(root: Path, files: dict[str, str]) -> Path:
    src = root / "src/structax"
    src.mkdir(parents=True, exist_ok=True)
    for rel, content in files.items():
        path = src / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(dedent(content), encoding="utf-8")
    return root


def test_mypy_json_parsing_and_exit_validation(tmp_path):
    mod = _load_check_typing()
    validate = mod["validate_mypy_run"]
    parse = mod["parse_mypy_output"]
    run_mypy = mod["run_mypy"]

    err_line = (
        '{"file": "src/structax/a.py", "line": 3, "column": 4, '
        '"message": "Incompatible types", "hint": null, "code": "assignment", '
        '"severity": "error"}\n'
    )
    note_line = (
        '{"file": "src/structax/a.py", "line": 3, "column": 4, '
        '"message": "See docs", "hint": null, "code": null, "severity": "note"}\n'
    )

    # Healthy controls: 0-error blank newline, whitespace-only output, notes-only, and valid error.
    for blank in ("", "\n", "   \n\t\n"):
        assert parse(blank) == []
        assert validate(0, blank) == {}
    assert validate(0, note_line + "\n") == {}
    parsed = validate(1, err_line + "\n" + note_line)
    assert parsed == {("src/structax/a.py", "assignment", "Incompatible types"): 1}

    # Failing controls: malformed JSON, non-object JSON, missing fields, invalid types.
    for malformed in (
        "not json\n",
        err_line + "{truncated\n",
        "[]\n",
        "42\n",
        '{"file": "a.py"}\n',
        '{"file": "", "code": "misc", "message": "x", "severity": "error"}\n',
        '{"file": "a.py", "code": 123, "message": "x", "severity": "error"}\n',
        '{"file": "a.py", "code": "misc", "message": "x", "severity": "fatal"}\n',
    ):
        with pytest.raises(ValueError):
            parse(malformed)

    # Failing controls: abnormal checker exit codes and exit/count disagreement.
    with pytest.raises(RuntimeError, match="exit 2"):
        validate(2, "", "internal crash")
    with pytest.raises(RuntimeError, match="exit 2"):
        validate(2, "INTERNAL ERROR: not json\n")
    with pytest.raises(RuntimeError, match="disagrees"):
        validate(0, err_line)
    with pytest.raises(RuntimeError, match="disagrees"):
        validate(1, "\n")
    with pytest.raises(RuntimeError, match="disagrees"):
        validate(1, note_line)

    # End-to-end run_mypy fail-closed behavior with a subprocess returning exit 2 or bad JSON.
    pkg = _write_package(tmp_path / "pkg", {"__init__.py": "x: int = 1\n"})
    with pytest.raises(RuntimeError, match="exit 2"):
        run_mypy(
            pkg,
            tmp_path / "crash.jsonl",
            command=[sys.executable, "-c", "import sys; sys.exit(2)"],
        )
    with pytest.raises(ValueError, match="Malformed mypy JSON"):
        run_mypy(
            pkg,
            tmp_path / "bad.jsonl",
            command=[sys.executable, "-c", "import sys; print('not-json'); sys.exit(1)"],
        )


def test_check_typing_handles_clean_zero_errors_and_untyped_defs(tmp_path):
    if shutil.which("mypy") is None:
        pytest.skip("mypy is needed for check_typing end-to-end checks")
    mod = _load_check_typing()
    main = mod["main"]
    assert "--check-untyped-defs" in mod["MYPY_FLAGS"]

    clean_src = {"__init__.py": "def ok(x: int) -> int:\n    return x + 1\n"}
    untyped_err_src = {
        "__init__.py": """\
            def untyped(x):
                return 1 + "wrong"
        """
    }

    # Healthy control: 0 errors on both base and head (real mypy 2.4.1 blank-newline output).
    base_clean = _write_package(tmp_path / "base_clean", clean_src)
    head_clean = _write_package(tmp_path / "head_clean", clean_src)
    reports = tmp_path / "reports_clean"
    main(["--base", str(base_clean), "--head", str(head_clean), "--reports", str(reports)])
    assert (reports / "before.jsonl").is_file()
    assert (reports / "after.jsonl").is_file()

    # Pre-fix blind spot control: without --check-untyped-defs, mypy ignores the untyped body.
    head_untyped = _write_package(tmp_path / "head_untyped", untyped_err_src)
    without_flag = subprocess.run(
        [sys.executable, "-m", "mypy", "--no-incremental", "--output", "json", "src/structax"],
        cwd=head_untyped,
        capture_output=True,
        text=True,
    )
    assert without_flag.returncode == 0, without_flag.stdout + without_flag.stderr

    # Post-fix failing control: check_typing catches the new error inside the untyped def.
    with pytest.raises(SystemExit, match="New source type errors"):
        main(
            [
                "--base",
                str(base_clean),
                "--head",
                str(head_untyped),
                "--reports",
                str(tmp_path / "reports_untyped"),
            ]
        )

    # Config-isolation failing control: candidate pyproject.toml cannot weaken mypy flags.
    (head_untyped / "pyproject.toml").write_text(
        "[tool.mypy]\nignore_errors = true\ncheck_untyped_defs = false\n",
        encoding="utf-8",
    )
    with pytest.raises(SystemExit, match="New source type errors"):
        main(
            [
                "--base",
                str(base_clean),
                "--head",
                str(head_untyped),
                "--reports",
                str(tmp_path / "reports_config_override"),
            ]
        )

    # Healthy control: pre-existing error in an untyped def cancels out across base and head.
    base_untyped = _write_package(tmp_path / "base_untyped", untyped_err_src)
    head_untyped_shifted = _write_package(
        tmp_path / "head_untyped_shifted",
        {
            "__init__.py": """\
                # Leading comment shifts line numbers.


                def untyped(x):
                    return 1 + "wrong"
            """
        },
    )
    main(
        [
            "--base",
            str(base_untyped),
            "--head",
            str(head_untyped_shifted),
            "--reports",
            str(tmp_path / "reports_cancel"),
        ]
    )


def test_suppression_ratchet_blocks_additions_and_same_count_swaps():
    mod = _load_check_typing()
    extract = mod["file_suppressions"]

    # Healthy controls: strings, docstrings, f-strings, non-Any casts, and local cast helpers.
    clean = dedent('''\
        """Docstring mentioning # type: ignore and # pyright: ignore."""

        from typing import Any, cast

        MSG_1 = "# type: ignore[assignment]"
        MSG_2 = "# pyright: ignore[reportArgumentType]"
        MSG_3 = "# mypy: ignore-errors"


        def helper(x: object, obj: Any) -> int:
            note = f"# type: ignore[{x}]"
            _ = (note, obj.cast(Any, x))
            return cast(int, x)


        def local_shadow(a: object, b: object) -> object:
            def cast(typ: object, val: object) -> object:
                return val

            return cast(Any, b)
    ''')
    assert extract("src/structax/clean.py", clean) == {}

    # Failing controls: every suppression form is detected.
    additions = [
        ("x: int = 'a'  # type: ignore\n", "type:ignore"),
        ("x: int = 'a'  # type: ignore[assignment]\n", "type:ignore[assignment]"),
        ("x: int = 'a'  # pyright: ignore\n", "pyright:ignore"),
        (
            "x: int = 'a'  # pyright: ignore[reportAssignmentType]\n",
            "pyright:ignore[reportAssignmentType]",
        ),
        ("from typing import Any, cast\ndef f(x):\n    return cast(Any, x)\n", "cast(Any)"),
        ("import typing\ndef f(x):\n    return typing.cast(typing.Any, x)\n", "cast(Any)"),
        ("import typing as t\ndef f(x):\n    return t.cast('t.Any', x)\n", "cast(Any)"),
        ("from typing import cast\ndef f(x):\n    return cast('Any', x)\n", "cast(Any)"),
        ("from typing import Any as A, cast as c\ndef f(x):\n    return c(A, x)\n", "cast(Any)"),
        ("from typing import Any, cast\nT = Any\ndef f(x):\n    return cast(T, x)\n", "cast(Any)"),
        ("# mypy: ignore-errors\nx = 1\n", "mypy:ignore_errors"),
        ("# mypy: disable-error-code=assignment\nx = 1\n", "mypy:disable_error_code=assignment"),
        ("# pyright: reportAssignmentType=false\nx = 1\n", "pyright:reportAssignmentType=false"),
    ]
    for snippet, expected_kind in additions:
        found = extract("src/structax/m.py", snippet)
        assert found, f"Failed to detect suppression in: {snippet!r}"
        assert any(kind == expected_kind for (_, _, kind, _) in found), (expected_kind, found)

    # Failing control: widening `# type: ignore[assignment]` to bare or multi-code ignore.
    narrow = extract("src/structax/m.py", "def f():\n    x = 1  # type: ignore[assignment]\n")
    widened_bare = extract("src/structax/m.py", "def f():\n    x = 1  # type: ignore\n")
    widened_extra = extract(
        "src/structax/m.py", "def f():\n    x = 1  # type: ignore[assignment, arg-type]\n"
    )
    assert widened_bare - narrow
    assert widened_extra - narrow

    # Failing control: same-count swap on a different statement in the same function is BLOCKED.
    before_swap = extract(
        "src/structax/m.py",
        dedent("""\
            def f():
                x = foo()  # type: ignore[assignment]
                y = bar()
                return x, y
        """),
    )
    after_swap = extract(
        "src/structax/m.py",
        dedent("""\
            def f():
                x = foo()
                y = bar()  # type: ignore[assignment]
                return x, y
        """),
    )
    assert before_swap.total() == after_swap.total() == 1
    assert after_swap - before_swap

    # Failing control: same-count cross-kind swap (# type: ignore -> cast(Any, ...)) is BLOCKED.
    after_kind_swap = extract(
        "src/structax/m.py",
        dedent("""\
            from typing import Any, cast

            def f():
                x = foo()
                y = cast(Any, bar())
                return x, y
        """),
    )
    assert before_swap.total() == after_kind_swap.total() == 1
    assert after_kind_swap - before_swap

    # Failing control: same-count cross-declaration swap is BLOCKED.
    before_decl = extract(
        "src/structax/m.py",
        dedent("""\
            from typing import Any, cast

            def f(x):
                return cast(Any, x)

            def g(x):
                return x
        """),
    )
    after_decl = extract(
        "src/structax/m.py",
        dedent("""\
            from typing import Any, cast

            def f(x):
                return x

            def g(x):
                return cast(Any, x)
        """),
    )
    assert before_decl.total() == after_decl.total() == 1
    assert after_decl - before_decl

    # Failing control: multiplicity increase in the same declaration is BLOCKED.
    doubled = extract(
        "src/structax/m.py",
        dedent("""\
            from typing import Any, cast

            def f(x):
                if x:
                    return cast(Any, x)
                return cast(Any, x)
        """),
    )
    assert (doubled - before_decl).total() == 1

    # Healthy control: line shifts, comments, code reordering, multiline reformatting,
    # and body edits under a suppressed def header all PASS.
    original = dedent("""\
        from typing import Any, cast

        class Box:
            @dec  # type: ignore[misc]
            def method(self, x):  # type: ignore[override]
                a = foo(x)  # type: ignore[b, a]
                b = bar(x)  # pyright: ignore[reportGeneralTypeIssues]
                return cast(Any, a + b)
    """)
    reformatted = dedent('''\
        """Added module docstring shifts every line."""

        from typing import Any, cast

        # Extra comment and blank lines.


        class Box:
            @dec  # type: ignore[misc]
            def method(
                self,
                x,
            ):  # type: ignore[override]
                # Body edits do not disturb the header suppression.
                a = (
                    foo(x)
                )  # type: ignore[a, b]
                b = bar(
                    x,
                )  # pyright: ignore[reportGeneralTypeIssues]
                extra = 123
                _ = extra
                return cast(
                    Any,
                    a + b,
                )
    ''')
    before_fmt = extract("src/structax/box.py", original)
    after_fmt = extract("src/structax/box.py", reformatted)
    assert before_fmt.total() == 5
    assert after_fmt == before_fmt
    assert not (after_fmt - before_fmt)


def test_check_typing_blocks_new_suppression_silencing_type_error(tmp_path):
    if shutil.which("mypy") is None:
        pytest.skip("mypy is needed for check_typing end-to-end checks")
    mod = _load_check_typing()
    main = mod["main"]

    base = _write_package(
        tmp_path / "base",
        {
            "__init__.py": """\
                def f() -> int:
                    x: int = "preexisting"  # type: ignore[assignment]
                    return x
            """
        },
    )

    # Healthy control: moving and reformatting the existing suppression passes.
    head_shifted = _write_package(
        tmp_path / "head_shifted",
        {
            "__init__.py": """\
                # Added comment and blank lines.


                def f() -> int:
                    x: int = (
                        "preexisting"  # type: ignore[ assignment ]
                    )
                    return x
            """
        },
    )
    main(
        [
            "--base",
            str(base),
            "--head",
            str(head_shifted),
            "--reports",
            str(tmp_path / "reports_shifted"),
        ]
    )

    # Failing control: adding a new `# type: ignore` to silence a new type error is BLOCKED.
    head_added_ignore = _write_package(
        tmp_path / "head_added_ignore",
        {
            "__init__.py": """\
                def f() -> int:
                    x: int = "preexisting"  # type: ignore[assignment]
                    y: int = "new"  # type: ignore[assignment]
                    return x + y
            """
        },
    )
    with pytest.raises(SystemExit, match="New source type suppressions"):
        main(
            [
                "--base",
                str(base),
                "--head",
                str(head_added_ignore),
                "--reports",
                str(tmp_path / "reports_added_ignore"),
            ]
        )

    # Failing control: adding `cast(Any, ...)` to silence a new type error is BLOCKED.
    head_added_cast = _write_package(
        tmp_path / "head_added_cast",
        {
            "__init__.py": """\
                from typing import Any, cast

                def f() -> int:
                    x: int = "preexisting"  # type: ignore[assignment]
                    y: int = cast(Any, "new")
                    return x + y
            """
        },
    )
    with pytest.raises(SystemExit, match="New source type suppressions"):
        main(
            [
                "--base",
                str(base),
                "--head",
                str(head_added_cast),
                "--reports",
                str(tmp_path / "reports_added_cast"),
            ]
        )

    # Failing control: swapping existing suppression for an unrelated one at same count is BLOCKED.
    head_swapped = _write_package(
        tmp_path / "head_swapped",
        {
            "__init__.py": """\
                def f() -> int:
                    x: int = 1
                    y: int = "different"  # type: ignore[assignment]
                    return x + y
            """
        },
    )
    with pytest.raises(SystemExit, match="New source type suppressions"):
        main(
            [
                "--base",
                str(base),
                "--head",
                str(head_swapped),
                "--reports",
                str(tmp_path / "reports_swapped"),
            ]
        )


def test_mypy_error_line_reference_normalization(tmp_path):
    mod = _load_check_typing()
    errors = mod["errors"]

    before = errors(
        [
            dict(
                file="src/structax/a.py",
                line=400,
                code="no-redef",
                message='Name "inter_block" already defined on line 347',
                severity="error",
            )
        ]
    )
    shifted = errors(
        [
            dict(
                file="src/structax/a.py",
                line=410,
                code="no-redef",
                message='Name "inter_block" already defined on line 357',
                severity="error",
            )
        ]
    )
    different = errors(
        [
            dict(
                file="src/structax/a.py",
                line=410,
                code="no-redef",
                message='Name "other_block" already defined on line 357',
                severity="error",
            )
        ]
    )
    assert shifted == before
    assert not (shifted - before)
    assert different - before == different

    # Failing control: quoted Literal["on line N"] types stay distinct from each other.
    lit_1 = errors(
        [
            dict(
                file="src/structax/a.py",
                line=5,
                code="assignment",
                message=(
                    "Incompatible types in assignment "
                    "(expression has type \"Literal['on line 1']\", "
                    "variable has type \"Literal['on line 2']\")"
                ),
                severity="error",
            )
        ]
    )
    lit_2 = errors(
        [
            dict(
                file="src/structax/a.py",
                line=5,
                code="assignment",
                message=(
                    "Incompatible types in assignment "
                    "(expression has type \"Literal['on line 1']\", "
                    "variable has type \"Literal['on line 3']\")"
                ),
                severity="error",
            )
        ]
    )
    assert lit_2 != lit_1
    assert lit_2 - lit_1 == lit_2

    if shutil.which("mypy") is None:
        return
    base = _write_package(
        tmp_path / "base_redef",
        {
            "__init__.py": """\
                def f(x):
                    def inter_block():
                        return 1

                    def inter_block():
                        return 2

                    return inter_block()
            """
        },
    )
    head = _write_package(
        tmp_path / "head_redef",
        {
            "__init__.py": """\
                # Inserted lines shift the original definition line number.



                def f(x):
                    def inter_block():
                        return 1

                    def inter_block():
                        return 2

                    return inter_block()
            """
        },
    )
    mod["main"](
        [
            "--base",
            str(base),
            "--head",
            str(head),
            "--reports",
            str(tmp_path / "reports_redef"),
        ]
    )


def test_suppression_ratchet_blocks_mypy_pragmas_module_ignore_and_no_type_check():
    mod = _load_check_typing()
    extract = mod["file_suppressions"]

    # Failing controls: weakening `# mypy:` pragmas (including boolean negation forms).
    for pragma, expected_kind in (
        ("# mypy: no-check-untyped-defs\nx = 1\n", "mypy:check_untyped_defs=false"),
        ("# mypy: no-strict-optional\nx = 1\n", "mypy:strict_optional=false"),
        ("# mypy: check-untyped-defs=off\nx = 1\n", "mypy:check_untyped_defs=false"),
        ("# mypy: check-untyped-defs=no\nx = 1\n", "mypy:check_untyped_defs=false"),
        ("# mypy: strict=false\nx = 1\n", "mypy:strict=false"),
    ):
        found = extract("src/structax/m.py", pragma)
        assert found, f"Missed pragma: {pragma!r}"
        assert any(kind == expected_kind for (_, _, kind, _) in found), (expected_kind, found)

    # Failing control: reversing last-wins `# mypy:` pragma order flips effective state.
    strengthened_last = extract(
        "src/structax/m.py",
        "# mypy: no-check-untyped-defs\n# mypy: check-untyped-defs\nx = 1\n",
    )
    weakened_last = extract(
        "src/structax/m.py",
        "# mypy: check-untyped-defs\n# mypy: no-check-untyped-defs\nx = 1\n",
    )
    assert strengthened_last == {}
    assert weakened_last - strengthened_last

    # Failing/healthy controls: per-code disable-error-code widens (BLOCK) and narrows (PASS).
    narrow_pragma = extract(
        "src/structax/m.py",
        '# mypy: disable-error-code="assignment"\nx = 1\n',
    )
    widened_pragma = extract(
        "src/structax/m.py",
        '# mypy: disable-error-code="assignment, operator"\nx = 1\n',
    )
    reenabled_pragma = extract(
        "src/structax/m.py",
        '# mypy: disable-error-code="assignment, operator"\n'
        "# mypy: enable-error-code=operator\nx = 1\n",
    )
    assert narrow_pragma.total() == 1
    assert widened_pragma.total() == 2
    assert widened_pragma - narrow_pragma
    assert not (narrow_pragma - widened_pragma)
    assert reenabled_pragma == narrow_pragma

    # Healthy controls: strengthening `# mypy:` options pass; inline `strict` is flagged.
    assert extract("src/structax/m.py", "# mypy: warn-return-any\nx: int = 1\n") == {}
    assert extract("src/structax/m.py", "# mypy: disallow-untyped-calls\nx: int = 1\n") == {}
    assert extract("src/structax/m.py", "# mypy: enable-error-code=truthy-bool\nx: int = 1\n") == {}
    assert extract("src/structax/m.py", "# mypy: strict\nx: int = 1\n")

    # Failing control: moving `# type: ignore` from after code to top-of-file module ignore.
    after_stmt = extract("src/structax/m.py", "x = 1\n# type: ignore\n")
    before_stmt = extract("src/structax/m.py", "# type: ignore\nx = 1\n")
    assert after_stmt.total() == before_stmt.total() == 1
    assert before_stmt - after_stmt
    assert any(site == "<module-ignore>" for (_, _, _, site) in before_stmt)
    assert any(site == "<standalone>" for (_, _, _, site) in after_stmt)

    # Healthy control: shifting a top-of-file ignore among leading comments passes.
    before_stmt_shifted = extract(
        "src/structax/m.py",
        "# header comment\n\n# type: ignore\n\nx = 1\n",
    )
    assert before_stmt_shifted == before_stmt

    # Failing controls: `@no_type_check` / `@typing.no_type_check` decorators.
    ntc_fn = extract(
        "src/structax/m.py",
        dedent("""\
            from typing import no_type_check

            @no_type_check
            def f(x: int) -> int:
                return "bad"
        """),
    )
    ntc_cls = extract(
        "src/structax/m.py",
        dedent("""\
            import typing

            @typing.no_type_check
            class C:
                x: int = "bad"
        """),
    )
    assert any(kind == "no_type_check" for (_, _, kind, _) in ntc_fn)
    assert any(kind == "no_type_check" for (_, _, kind, _) in ntc_cls)

    # Failing control: moving `@no_type_check` to a different function at same count is BLOCKED.
    ntc_moved = extract(
        "src/structax/m.py",
        dedent("""\
            from typing import no_type_check

            @no_type_check
            def g(x: int) -> int:
                return "bad"
        """),
    )
    assert ntc_moved - ntc_fn

    # Healthy control: editing the body under an existing `@no_type_check` header passes.
    ntc_body_edit = extract(
        "src/structax/m.py",
        dedent("""\
            from typing import no_type_check

            @no_type_check
            def f(x: int) -> int:
                y = x + 1
                return y
        """),
    )
    assert ntc_body_edit == ntc_fn


def test_suppression_ratchet_ruff_single_line_parity_and_cast_scope():
    mod = _load_check_typing()
    extract = mod["file_suppressions"]

    # Healthy control: Ruff expanding a one-line `def` or `if` suite preserves the key.
    one_line_def = extract(
        "src/structax/m.py",
        'def f() -> int: return "x"  # type: ignore[return-value]\n',
    )
    multi_line_def = extract(
        "src/structax/m.py",
        'def f() -> int:\n    return "x"  # type: ignore[return-value]\n',
    )
    assert one_line_def == multi_line_def
    assert not (multi_line_def - one_line_def)

    one_line_if = extract(
        "src/structax/m.py",
        dedent("""\
            def f(c: bool) -> int:
                if c: return "x"  # type: ignore[return-value]
                return 0
        """),
    )
    multi_line_if = extract(
        "src/structax/m.py",
        dedent("""\
            def f(c: bool) -> int:
                if c:
                    return "x"  # type: ignore[return-value]
                return 0
        """),
    )
    assert one_line_if == multi_line_if
    assert not (multi_line_if - one_line_if)

    # Failing control: replacing `a: int = cast(Any, x)` with `b: str = cast(Any, x)` is BLOCKED.
    cast_a = extract(
        "src/structax/m.py",
        dedent("""\
            from typing import Any, cast

            def f(x: object):
                a: int = cast(Any, x)
                return a
        """),
    )
    cast_b = extract(
        "src/structax/m.py",
        dedent("""\
            from typing import Any, cast

            def f(x: object):
                b: str = cast(Any, x)
                return b
        """),
    )
    assert cast_a.total() == cast_b.total() == 1
    assert cast_b - cast_a

    # Healthy control: multiline reformatting of the same `cast(Any, x)` statement passes.
    cast_a_multiline = extract(
        "src/structax/m.py",
        dedent("""\
            from typing import Any, cast

            def f(x: object):
                a: int = cast(
                    Any,
                    x,
                )
                return a
        """),
    )
    assert cast_a_multiline == cast_a

    # Failing controls: class-body attributes/methods do NOT shadow module `cast` inside methods.
    class_attr_shadow = extract(
        "src/structax/m.py",
        dedent("""\
            from typing import Any, cast

            class C:
                cast = 1

                def f(self, x: str) -> int:
                    return cast(Any, x)
        """),
    )
    class_method_shadow = extract(
        "src/structax/m.py",
        dedent("""\
            from typing import Any, cast

            class C:
                def cast(self, x: str) -> int:
                    return cast(Any, x)
        """),
    )
    assert class_attr_shadow == {
        ("src/structax/m.py", "C.f", "cast(Any)", "return cast(Any, x)"): 1
    }
    assert class_method_shadow == {
        ("src/structax/m.py", "C.cast", "cast(Any)", "return cast(Any, x)"): 1
    }

    # Failing controls: class-body comprehensions and lambdas also skip class namespaces.
    class_comp_shadow = extract(
        "src/structax/m.py",
        dedent("""\
            from typing import Any, cast

            class C:
                cast = 1
                result = [cast(Any, x) for x in ("bad",)]
        """),
    )
    assert class_comp_shadow == {
        ("src/structax/m.py", "C", "cast(Any)", "result = [cast(Any, x) for x in ('bad',)]"): 1
    }
    class_lambda_shadow = extract(
        "src/structax/m.py",
        dedent("""\
            from typing import Any, cast

            class C:
                cast = 1
                fn = lambda x: cast(Any, x)
        """),
    )
    assert class_lambda_shadow == {
        ("src/structax/m.py", "C", "cast(Any)", "fn = lambda x: cast(Any, x)"): 1
    }

    # Healthy control: comprehension target binding `cast` does shadow outer `typing.cast`.
    comp_target_shadow = extract(
        "src/structax/m.py",
        dedent("""\
            from typing import Any, cast

            def f(funcs):
                return [cast(Any, 1) for cast in funcs]
        """),
    )
    assert comp_target_shadow == {}

    # Failing controls: `if TYPE_CHECKING:` / `try-except` imports survive `else:` shims.
    type_checking_ntc = extract(
        "src/structax/m.py",
        dedent("""\
            from typing import TYPE_CHECKING

            if TYPE_CHECKING:
                from typing import no_type_check
            else:
                def no_type_check(f):
                    return f

            @no_type_check
            def f(x: int) -> int:
                return "bad"
        """),
    )
    assert type_checking_ntc == {
        ("src/structax/m.py", "f", "no_type_check", "def f(x: int) -> int:"): 1
    }

    try_except_cast = extract(
        "src/structax/m.py",
        dedent("""\
            try:
                from typing_extensions import Any, cast
            except ImportError:
                def cast(typ, val):
                    return val
                Any = object

            def f(x):
                return cast(Any, x)
        """),
    )
    assert try_except_cast == {("src/structax/m.py", "f", "cast(Any)", "return cast(Any, x)"): 1}


def test_r3_mypy_column0_error_code_precedence_and_direct_args(tmp_path):
    mod = _load_check_typing()
    extract = mod["file_suppressions"]

    # Failing controls: trailing or indented `# mypy:` comments cannot cancel column-0 pragmas.
    trailing_check = extract(
        "src/structax/m.py",
        "# mypy: no-check-untyped-defs\nx = 1  # mypy: check-untyped-defs\n",
    )
    assert trailing_check == {
        ("src/structax/m.py", "<module>", "mypy:check_untyped_defs=false", "<mypy-pragma>"): 1
    }

    trailing_ignore = extract(
        "src/structax/m.py",
        "# mypy: ignore-errors\nx = 1  # mypy: ignore-errors=false\n",
    )
    assert trailing_ignore == {
        ("src/structax/m.py", "<module>", "mypy:ignore_errors", "<mypy-pragma>"): 1
    }

    trailing_enable = extract(
        "src/structax/m.py",
        "# mypy: disable-error-code=assignment\nx = 1  # mypy: enable-error-code=assignment\n",
    )
    assert trailing_enable == {
        (
            "src/structax/m.py",
            "<module>",
            "mypy:disable_error_code=assignment",
            "<mypy-pragma>",
        ): 1
    }

    indented_cancel = extract(
        "src/structax/m.py",
        "# mypy: no-check-untyped-defs\ndef f():\n    # mypy: check-untyped-defs\n    return 1\n",
    )
    assert indented_cancel == {
        ("src/structax/m.py", "<module>", "mypy:check_untyped_defs=false", "<mypy-pragma>"): 1
    }

    # Healthy control: non-column-0 trailing `# mypy:` comment is inert in mypy.
    assert extract("src/structax/m.py", "x = 1  # mypy: ignore-errors\n") == {}

    # Failing control: explicit `enable-error-code` overrides `disable-error-code` in any order.
    enabled_over_disabled = extract(
        "src/structax/m.py",
        "# mypy: enable-error-code=assignment\n# mypy: disable-error-code=assignment\nx: int = 1\n",
    )
    disabled_only = extract(
        "src/structax/m.py",
        '# mypy: disable-error-code=assignment\nx: int = "bad"\n',
    )
    assert enabled_over_disabled == {}
    assert disabled_only - enabled_over_disabled == {
        (
            "src/structax/m.py",
            "<module>",
            "mypy:disable_error_code=assignment",
            "<mypy-pragma>",
        ): 1
    }

    if shutil.which("mypy") is not None:
        base_ec = _write_package(
            tmp_path / "base_ec",
            {
                "__init__.py": """\
                    # mypy: enable-error-code=assignment
                    # mypy: disable-error-code=assignment
                    x: int = 1
                """
            },
        )
        head_ec = _write_package(
            tmp_path / "head_ec",
            {
                "__init__.py": """\
                    # mypy: disable-error-code=assignment
                    x: int = "bad"
                """
            },
        )
        with pytest.raises(SystemExit, match="New source type suppressions"):
            mod["main"](
                [
                    "--base",
                    str(base_ec),
                    "--head",
                    str(head_ec),
                    "--reports",
                    str(tmp_path / "reports_ec"),
                ]
            )

    # Failing controls: nested default lambda parameter `cast` does NOT shadow outer `typing.cast`.
    nested_lambda_default = extract(
        "src/structax/m.py",
        dedent("""\
            from typing import Any, cast

            class C:
                cast = 1
                a: int = (lambda transform=lambda cast: cast: cast(Any, "bad"))()
        """),
    )
    assert nested_lambda_default == {
        (
            "src/structax/m.py",
            "C",
            "cast(Any)",
            "a: int = (lambda transform=lambda cast: cast: cast(Any, 'bad'))()",
        ): 1
    }

    nested_def_default = extract(
        "src/structax/m.py",
        dedent("""\
            from typing import Any, cast

            def f(transform=lambda cast: cast):
                return cast(Any, "bad")
        """),
    )
    assert nested_def_default == {
        ("src/structax/m.py", "f", "cast(Any)", "return cast(Any, 'bad')"): 1
    }

    # Healthy controls: direct `cast` parameter on a lambda or function still shadows `typing.cast`.
    direct_param_shadow = extract(
        "src/structax/m.py",
        dedent("""\
            from typing import Any, cast

            f = lambda cast: cast(Any, "ok")

            def g(cast):
                return cast(Any, "ok")
        """),
    )
    assert direct_param_shadow == {}


def test_r4_mypy_no_space_after_colon_and_single_line_key_collapse(tmp_path):
    mod = _load_check_typing()
    extract = mod["file_suppressions"]

    # Failing controls: column-0 `# mypy:` with or without space after `:` is honored by mypy 2.4.1.
    no_space_after_colon = extract(
        "src/structax/m.py",
        '# mypy:disable-error-code=assignment\nx: int = "bad"\n',
    )
    space_after_colon = extract(
        "src/structax/m.py",
        '# mypy: disable-error-code=assignment\nx: int = "bad"\n',
    )
    expected_assignment = {
        (
            "src/structax/m.py",
            "<module>",
            "mypy:disable_error_code=assignment",
            "<mypy-pragma>",
        ): 1
    }
    assert no_space_after_colon == expected_assignment
    assert space_after_colon == expected_assignment

    # Healthy control: `#mypy:` (no space after `#`) is ignored by mypy 2.4.1.
    assert extract("src/structax/m.py", "#mypy: disable-error-code=assignment\nx: int = 1\n") == {}

    # Failing control: repeating `enable-error-code` on one line keeps only the last value,
    # so `assignment` remains disabled (matching mypy 2.4.1 CLI).
    repeated_enable = extract(
        "src/structax/m.py",
        "# mypy: disable-error-code=assignment\n"
        "# mypy: enable-error-code=assignment, enable-error-code=operator\n"
        'x: int = "bad"\n',
    )
    assert repeated_enable == expected_assignment

    # Healthy/failing controls: raw-key dict order on one line matches mypy 2.4.1
    # (first insertion order, last value per raw key).
    repeated_bool_strict = extract(
        "src/structax/m.py",
        "# mypy: no-check-untyped-defs, check-untyped-defs, no-check-untyped-defs\nx = 1\n",
    )
    repeated_bool_weak = extract(
        "src/structax/m.py",
        "# mypy: check-untyped-defs, no-check-untyped-defs, check-untyped-defs\nx = 1\n",
    )
    assert repeated_bool_strict == {}
    assert repeated_bool_weak == {
        ("src/structax/m.py", "<module>", "mypy:check_untyped_defs=false", "<mypy-pragma>"): 1
    }

    if shutil.which("mypy") is not None:
        base_clean = _write_package(tmp_path / "base_r4", {"__init__.py": "x: int = 1\n"})
        head_no_space = _write_package(
            tmp_path / "head_r4_nospace",
            {"__init__.py": '# mypy:disable-error-code=assignment\nx: int = "bad"\n'},
        )
        with pytest.raises(SystemExit, match="New source type suppressions"):
            mod["main"](
                [
                    "--base",
                    str(base_clean),
                    "--head",
                    str(head_no_space),
                    "--reports",
                    str(tmp_path / "reports_r4_nospace"),
                ]
            )

        head_repeat = _write_package(
            tmp_path / "head_r4_repeat",
            {
                "__init__.py": """\
                    # mypy: disable-error-code=assignment
                    # mypy: enable-error-code=assignment, enable-error-code=operator
                    x: int = "bad"
                """
            },
        )
        with pytest.raises(SystemExit, match="New source type suppressions"):
            mod["main"](
                [
                    "--base",
                    str(base_clean),
                    "--head",
                    str(head_repeat),
                    "--reports",
                    str(tmp_path / "reports_r4_repeat"),
                ]
            )

        head_repeat_bool = _write_package(
            tmp_path / "head_r5_repeat_bool",
            {
                "__init__.py": """\
                    # mypy: check-untyped-defs, no-check-untyped-defs, check-untyped-defs
                    def u(x):
                        return 1 + "w"
                """
            },
        )
        with pytest.raises(SystemExit, match="New source type suppressions"):
            mod["main"](
                [
                    "--base",
                    str(base_clean),
                    "--head",
                    str(head_repeat_bool),
                    "--reports",
                    str(tmp_path / "reports_r5_repeat_bool"),
                ]
            )
