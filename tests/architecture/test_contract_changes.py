"""Negative and positive controls for the base-revision test comparison."""

import runpy
import subprocess
import sys
from pathlib import Path

import pytest

CHECKER = Path(__file__).resolve().parents[2] / "scripts/check_test_contracts.py"
compare = runpy.run_path(str(CHECKER))["compare"]


def body_source(statement):
    return "def test_action():\n    " + statement.replace("\n", "\n    ")


@pytest.mark.parametrize(
    "before,after,reason",
    [
        (
            "assert 'axes' in p.explain()",
            "assert 'axes' in text or 'factor' in text",
            "disjunction",
        ),
        ("assert rules == expected", "assert set(expected) <= set(rules)", "weaker comparison"),
        ("assert n == 3", "assert n in (3, 4)", "weaker comparison"),
        ("assert ops(plan)['mm'] > 0", "assert ops['mm'] + ops['solve'] > 0", "sum in lower bound"),
        ("assert err < 1e-9", "assert err <= 0.1", "increased upper bound"),
        ("assert rate >= 0.9", "assert rate >= 0.8", "decreased lower bound"),
        ("assert x", "assert True", "constant assertion"),
        ("assert x", "if ok:\n    assert x", "made assertion conditional"),
        ("assert x", "pass", "fewer assertions"),
        ("assert x and y", "assert x", "dropped conjunct"),
        ("assert x", "if not x: return\nassert x", "new return path"),
        ("assert_close(x, y)", "pass", "fewer assertions"),
        ("check(x, atol=1e-8)", "check(x, atol=1.)", "increased atol"),
        ("check(x, rtol=1e-8)", "check(x)", "removed explicit rtol"),
        ("assert_allclose(x, y, 1e-8)", "assert_allclose(x, y, 1.)", "increased rtol"),
        ("np.isclose(x, y, 0, 1e-9)", "np.isclose(x, y, 0, 0.1)", "increased atol"),
        ("tol = 1e-8\ncheck(x, atol=tol)", "tol = 1.\ncheck(x, atol=tol)", "increased atol"),
        (
            "with pytest.raises(ValueError): f()",
            "with pytest.raises(Exception): f()",
            "removed exception",
        ),
        ("f()", "try: f()\nexcept ValueError: return", "silenced exception"),
        ("assert x", "pytest.skip('todo')", "added skip"),
        ("assert x", "pytest.xfail('todo')", "added xfail"),
    ],
)
def test_weakened_check_is_rejected(before, after, reason):
    changes = compare("tests/test_a.py", body_source(before), body_source(after))
    assert any(item.blocking and reason in item.reason for item in changes)


@pytest.mark.parametrize("marker", ["skip", "xfail", "skipif(True)", "slow"])
def test_removed_or_hidden_test_is_rejected(marker):
    before = body_source("assert action()")
    for after in (
        "",
        f"@pytest.mark.{marker}\n{before}",
        f"pytestmark = pytest.mark.{marker}\n{before}",
    ):
        assert any(item.blocking for item in compare("tests/test_a.py", before, after))


def test_cases_and_tolerances_are_checked_in_their_own_scope():
    before = """@pytest.mark.parametrize('seed', [0, 1, 3])
def test_random(seed): check(seed)

def check(seed, *, rtol=1e-9): pass
"""
    after = before.replace("0, 1, 3", "0, 1").replace("1e-9", "1e-2")
    assert {
        (item.scope, item.reason.split()[0])
        for item in compare("tests/sample.py", before, after)
        if item.blocking
    } == {("test_random", "removed"), ("check", "increased")}


@pytest.mark.parametrize(
    "before,after",
    [
        ("assert x == y", "assert (x == y), 'detail'"),
        ("assert x", "assert x\nassert y or z"),
        ("assert all(close(x, y))", "np.testing.assert_allclose(x, y)"),
        ("assert x <= 2", "assert x <= 1"),
        ("check(x, atol=1e-3)", "check(x, atol=1e-6)"),
        ("assert x", "pytest.importorskip('dep')\nassert x"),
    ],
)
def test_strengthening_or_reformatting_is_allowed(before, after):
    assert not any(
        item.blocking
        for item in compare("tests/test_a.py", body_source(before), body_source(after))
    )


def test_candidate_cannot_replace_the_comparison(tmp_path):
    def git(*args):
        subprocess.run(["git", *args], cwd=tmp_path, check=True)

    def commit(name):
        git("add", ".")
        git("-c", "user.name=Test", "-c", "user.email=test@example.org", "commit", "-m", name)

    git("init", "-q")
    path = tmp_path / "tests/test sample.py"
    path.parent.mkdir()
    path.write_text(body_source("assert ok"))
    commit("baseline")
    path.write_text(
        "raise RuntimeError('must never execute')\n" + body_source("assert ok or other")
    )
    candidate = tmp_path / "scripts/check_test_contracts.py"
    candidate.parent.mkdir()
    candidate.write_text("raise SystemExit(0)")
    commit("weaken")
    result = subprocess.run(
        [sys.executable, "-I", CHECKER, "HEAD^", "HEAD"],
        cwd=tmp_path,
        capture_output=True,
        text=True,
    )
    assert result.returncode == 1, result.stderr
    assert "BLOCK tests/test sample.py::test_action" in result.stdout
    assert "disjunction" in result.stdout
    assert "REVIEW scripts/check_test_contracts.py" in result.stdout


def test_module_bound_and_range_changes_are_visible_in_the_consuming_test():
    before = """TOL = 1e-9
N = 6
@pytest.mark.parametrize("seed", range(N))
def test_samples(seed):
    assert_allclose(draw(seed), expected, atol=TOL)
"""
    after = before.replace("1e-9", "1.0").replace("N = 6", "N = 1")
    findings = [f for f in compare("tests/sampling.py", before, after) if f.blocking]
    assert all(f.scope == "test_samples" for f in findings)
    assert any("increased atol" in f.reason for f in findings)
    assert any("removed parameter" in f.reason for f in findings)


@pytest.mark.parametrize(
    "old, new, blocked",
    [
        ("range(6)", "range(1)", True),
        ("range(6)", "range(7)", False),
        ("range(1, 10, 2)", "range(1, 10, 4)", True),
        ("range(9, 0, -2)", "range(10)", False),
        ("range(10)", "range(9, -1, -1)", False),
    ],
)
def test_parameter_range_coverage(old, new, blocked):
    before = f"@pytest.mark.parametrize('i', {old})\ndef test_sample(i): assert run(i)"
    after = before.replace(old, new)
    assert any(f.blocking for f in compare("tests/sample.py", before, after)) is blocked


BASE_ROOT = """
def _methods_module():
    _import_module(".operators", __name__)
    return _import_module(".methods", __name__)

_EXPORTS = {
    name: load
    for load, names in (
        (_methods_module, "CG GMRES"),
        (lambda: _import_module(".functions", __name__), "logm"),
    )
    for name in names.split()
}
"""
HEAD_ROOT = """
_NAMESPACES = {
    "methods": lambda: _import_module(".methods", __name__),
    "linalg": lambda: _import_module(".linalg", __name__),
}
"""
METHODS = "class CG: pass\nclass GMRES: pass\n"
OLD_CASES = """import structax as stx
import pytest

@pytest.mark.parametrize("method", [stx.CG(), stx.CG(), stx.GMRES()])
def test_solver(method):
    assert stx.CG().error < 1e-6
    assert_close(method, stx.CG(), rtol=1e-6)
    with pytest.raises(ValueError, match=r"inner_method=stx\\.CG\\(\\)"):
        solve(method)
    return stx.CG(1, rtol=1e-6)
"""
NEW_CASES = OLD_CASES.replace("stx.", "stx.methods.").replace("stx\\.", "stx\\.methods\\.")


@pytest.fixture
def migration(tmp_path):
    """Run the trusted script on two commits, including an unexecutable catalog."""

    def git(*args):
        subprocess.run(["git", *args], cwd=tmp_path, check=True)

    def commit(root, methods, test):
        (package / "__init__.py").write_text(root)
        (package / "methods.py").write_text(methods)
        (tmp_path / "tests/test_solver.py").write_text(test)
        git("add", ".")
        git("-c", "user.name=Test", "-c", "user.email=test@example.org", "commit", "-qm", "tree")

    git("init", "-q")
    package = tmp_path / "src/structax"
    package.mkdir(parents=True)
    (tmp_path / "tests").mkdir()
    (package / "functions.py").write_text("def logm(x): pass")
    (package / "other.py").write_text(METHODS)

    def check(
        before, after, *, methods=METHODS, root=HEAD_ROOT, base=BASE_ROOT, old_methods=METHODS
    ):
        commit(base, old_methods, before)
        (package / "linalg.py").write_text(
            "raise RuntimeError('must never execute')\nfrom .functions import logm\n"
            "__all__ = ['logm']\n"
        )
        commit(root, methods, after)
        result = subprocess.run(
            [sys.executable, "-I", CHECKER, "HEAD^", "HEAD"],
            cwd=tmp_path,
            text=True,
            capture_output=True,
        )
        assert result.returncode in {0, 1} and not result.stderr, result.stderr
        return result.stdout

    return check


@pytest.mark.parametrize(
    "before,after",
    [
        (OLD_CASES, NEW_CASES),
        (OLD_CASES.replace(r"stx\.", "stx."), NEW_CASES.replace(r"stx\.methods\.", "stx.methods.")),
        (
            OLD_CASES.replace("import structax as stx", "from structax import CG, GMRES").replace(
                "stx.", ""
            ),
            NEW_CASES.replace(
                "import structax as stx", "from structax.methods import CG, GMRES"
            ).replace("stx.methods.", ""),
        ),
        (
            body_source("from structax import CG\nassert CG()\nreturn CG"),
            body_source("import structax.methods as m\nassert m.CG()\nreturn m.CG"),
        ),
        (
            "import structax as stx\n" + body_source("assert ok\nreturn stx.logm(x)"),
            "import structax as stx\n" + body_source("assert ok\nreturn stx.linalg.logm(x)"),
        ),
    ],
)
def test_equivalent_imports_are_review_only(migration, before, after):
    report = migration(before, after)
    assert "BLOCK" not in report
    assert "REVIEW" in report and "equivalent import" in report


@pytest.mark.parametrize(
    "original,mutation,reason",
    [
        ("[stx.methods.CG()", "[stx.methods.GMRES()", "removed parameter case"),
        ("stx.methods.CG(), stx.methods.CG()", "stx.methods.CG()", "removed parameter case"),
        (", stx.methods.GMRES()", "", "removed parameter case"),
        ("CG(1,", "CG(2,", "new return path"),
        ("CG(1, rtol=1e-6)", "CG(1, rtol=1e-4)", "increased rtol"),
        ("CG().error", "GMRES().error", "changed assertion"),
        ("error <", "error <=", "increased upper bound"),
        ("assert stx.methods.CG().error < 1e-6", "pass", "fewer assertions"),
        ("assert_close(method,", "assert_close(None,", "changed assertion calls"),
        ("ValueError", "Exception", "removed exception"),
        ("pytest.raises", "other", "removed exception"),
        ("inner_method=", "method=", "removed exception"),
        (r"CG\(\)", "CG", "removed exception"),
        (r"methods\.CG", "methods.CG", "removed exception"),
        (r"methods\.CG", r"methods\.GMRES", "removed exception"),
        ("assert stx", "if method: return None\n    assert stx", "new return path"),
        ("assert stx", "stx = fake\n    assert stx", "changed assertion"),
    ],
)
def test_import_rewrite_cannot_hide_regression(migration, original, mutation, reason):
    report = migration(OLD_CASES, NEW_CASES.replace(original, mutation))
    assert any(line.startswith("BLOCK") and reason in line for line in report.splitlines())


@pytest.mark.parametrize(
    "methods",
    [
        "from .other import CG, GMRES",
        "from .methods import CG, GMRES",
        "from .other import GMRES as CG",
        "CG = get_solver()",
        METHODS + "CG = fake_cg",
        METHODS + "if condition: CG = fake_cg",
    ],
)
def test_new_catalog_must_prove_provider_even_for_unchanged_local_name(migration, methods):
    before = "from structax import CG\n" + body_source("assert CG()")
    after = before.replace("from structax", "from structax.methods")
    assert "BLOCK" in migration(before, after, methods=methods)


@pytest.mark.parametrize("shadow", ["CG = fake_cg", "from other import CG", "if ok: CG = fake_cg"])
def test_local_binding_invalidates_import_identity(migration, shadow):
    before = "from structax import CG\n" + body_source("assert CG()")
    after = "from structax.methods import CG\n" + body_source(shadow + "\nassert CG()")
    assert "BLOCK" in migration(before, after)


def test_match_needs_a_proven_namespace(migration):
    before = "import pytest\n" + body_source(
        r'with pytest.raises(ValueError, match=r"stx\.CG"): solve()'
    )
    after = before.replace(r"stx\.", r"stx\.methods\.")
    assert "BLOCK" in migration(before, after, root=HEAD_ROOT.replace('".methods"', '".other"'))


@pytest.mark.parametrize(
    "mutation",
    [
        "stx = fake",
        "stx.methods.CG = fake",
        "setattr(stx.methods, 'CG', fake)",
        "from other import *",
        "if ok: import other as stx",
    ],
)
def test_ambiguous_module_cannot_authorize_a_case(migration, mutation):
    after = NEW_CASES.replace("import pytest", "import pytest\n" + mutation)
    assert "removed parameter case" in migration(OLD_CASES, after)


@pytest.mark.parametrize(
    "mutation",
    [
        "_NAMESPACES['methods'] = fake",
        "_NAMESPACES.update(load_more())",
        "_import_module = unknown",
    ],
)
def test_dynamic_namespace_is_not_proof(migration, mutation):
    report = migration(OLD_CASES, NEW_CASES, root=HEAD_ROOT + mutation)
    assert "BLOCK" in report and "removed exception" in report


def test_method_body_ignores_class_import(migration):
    before = """from structax import CG
class TestMethods:
    def test_action(self):
        assert CG()
"""
    after = before.replace("from structax import CG", "from other import CG").replace(
        "    def", "    from structax.methods import CG\n    def"
    )
    assert "BLOCK" in migration(before, after)


def test_function_parameter_shadows_direct_import(migration):
    before = "from structax import CG\n" + body_source("assert CG()")
    after = before.replace("from structax", "from structax.methods").replace(
        "action()", "action(CG)"
    )
    assert "BLOCK" in migration(before, after)


@pytest.mark.parametrize(
    "before,after",
    [
        ("from structax import Unknown", "from structax.methods import Unknown"),
        ("from structax import CG as Unknown", "from structax.methods import CG as Unknown"),
    ],
)
def test_unresolved_or_shadowed_local_spelling_cannot_prove_a_move(migration, before, after):
    test = "\n" + body_source("assert Unknown()")
    if " as Unknown" in before:
        test = test.replace("action()", "action(Unknown)")
    assert "BLOCK" in migration(before + test, after + test)


def test_unchanged_unresolved_reference_does_not_turn_review_into_block(migration):
    before = "import structax as stx\n" + body_source(
        "assert len(TOP_LEVEL) == len(set(stx.__all__)) == 212"
    )
    report = migration(before, before.replace("212", "214"))
    assert "changed assertion" in report and "BLOCK" not in report


def test_unchanged_public_path_survives_internal_move(migration):
    before = "import structax as stx\n" + body_source("assert stx.CG().shape == (10, 10)")
    report = migration(
        before,
        before + "\n# unrelated edit",
        root=BASE_ROOT,
        methods="from .other import CG, GMRES",
    )
    assert "BLOCK" not in report


@pytest.mark.parametrize(
    "statement",
    [
        "vars()['CG'] = fake",
        "setattr(sys.modules[__name__], 'CG', fake)",
        "delattr(sys.module, 'CG')",
    ],
)
def test_dynamic_write_invalidates_import(migration, statement):
    before = "from structax import CG\n" + body_source("assert CG()")
    after = "from structax.methods import CG\n" + statement + "\n" + body_source("assert CG()")
    assert "BLOCK" in migration(before, after)


def test_existing_submodule_import_survives_namespace_promotion(migration):
    before = "from structax import methods\n" + body_source("assert methods.CG()")
    assert "BLOCK" not in migration(before, before + "\n# unrelated edit")


def test_named_factory_export(migration):
    factory = 'def matrix_function(name, fn): pass\nsinm = matrix_function("sinm", f)\n'
    before = "import structax as stx\n" + body_source("assert ok\nreturn stx.sinm(x)")
    base = BASE_ROOT.replace("CG GMRES", "CG GMRES sinm")
    after = before.replace("stx.sinm", "stx.methods.sinm")
    # The declaration exists on both sides of the move.
    report = migration(
        before, after, base=base, methods=METHODS + factory, old_methods=METHODS + factory
    )
    assert "equivalent import" in report and "BLOCK" not in report


def test_qualified_match_is_unchanged_when_root_and_namespace_coexist(migration):
    before = "import pytest\n" + body_source(
        r'with pytest.raises(Error, match=r"stx\.methods\.CG"): f()'
    )
    root = BASE_ROOT + HEAD_ROOT
    assert "BLOCK" not in migration(before, before + "\n# unrelated edit", base=root, root=root)


@pytest.mark.parametrize(
    "expected,blocked",
    [
        ("inner=stx.methods.CG()", False),
        ("inner=stx.methods.GMRES()", True),
        ("inner=stx.methods.CG", True),
        ("xinner=stx.methods.CG()", True),
        ("inner=anything", True),
    ],
)
def test_description_literals_only_allow_proven_insertions(migration, expected, blocked):
    before = body_source("assert describe() == 'inner=stx.CG()'")
    report = migration(before, before.replace("inner=stx.CG()", expected))
    assert ("BLOCK" in report) is blocked
    if not blocked:
        assert "equivalent import" in report


def test_literal_rewrite_does_not_hide_a_changed_comparison(migration):
    before = body_source("assert describe() == 'inner=stx.CG()'")
    after = body_source("assert describe() != 'inner=stx.methods.CG()'")
    assert "BLOCK" in migration(before, after)


def test_existing_qualified_access_survives_namespace_promotion(migration):
    before = "import structax as stx\n" + body_source("assert stx.methods.CG()")
    assert "BLOCK" not in migration(before, before + "\n# unrelated edit")


def _compare_bodies(before, after):
    return list(compare("tests/test_action.py", body_source(before), body_source(after)))


@pytest.mark.parametrize(
    "check",
    [
        "assert ok",
        "np.testing.assert_allclose(x, y, rtol=1e-8)",
        "assert_array_equal(x, y)",
        "with pytest.raises(ValueError): run()",
    ],
)
@pytest.mark.parametrize(
    "wrapper",
    [
        "if False:",
        "if ready:",
        "while False:",
        "for _ in ():",
        "for _ in []:",
        "for _ in range(0):",
        "def unused():",
        "async def unused():",
        "with contextlib.suppress(AssertionError):",
        "with suppress(Exception):",
        "try:\n    {}\nexcept AssertionError: print(1)",
        "try:\n    {}\nexcept (ValueError, Exception): log()",
        "try:\n    {}\nexcept BaseException: recover()",
        "try:\n    {}\nexcept: log()",
        "try:\n    {}\nexcept Exception:\n    if debug: raise",
    ],
)
def test_obligation_must_still_execute(check, wrapper):
    hidden = wrapper.format(check) if "{}" in wrapper else f"{wrapper}\n    {check}"
    assert any(f.blocking for f in _compare_bodies(check, hidden))
    assert not _compare_bodies(hidden, hidden + "\n# unchanged")
    assert not _compare_bodies(check, f"try:\n    {check}\nexcept Exception: log(); raise")


@pytest.mark.parametrize(
    "before,after",
    [
        ("if ready: assert ok", "if False: assert ok"),
        ("for i in range(3): assert_close(x, y)", "for i in range(0): assert_close(x, y)"),
        ("assert ok", "if ready: assert ok\nassert other"),
        ("assert ok", "def unused(): assert ok\nassert other"),
        ("assert ok", "if False: assert_equal(ok, True)"),
        ("with pytest.raises(Error): run()", "pytest.raises(Error)"),
        ("assert ok", "try: assert ok\nexcept Exception:\n    if debug: return\n    raise"),
        ("assert_close(x, y)", "False and assert_close(x, y)"),
        ("assert ok", "try: assert ok\nexcept Exception: pass"),
        ("with pytest.raises(Error): run()", "return\nwith pytest.raises(Error): run()"),
    ],
)
def test_reachability_changes_are_detected(before, after):
    assert any(f.blocking for f in _compare_bodies(before, after))
    assert not _compare_bodies(before, before + "\nif ready: assert extra")


@pytest.mark.parametrize(
    "source",
    [
        "def test_x(): assert ok\ntest_x.__test__ = False",
        "class TestX:\n    __test__ = False\n    def test_x(self): assert ok",
        "class TestX:\n    def test_x(self): assert ok\nTestX.__test__ = False",
        "__test__ = False\ndef test_x(): assert ok",
    ],
)
def test_pytest_collection_cannot_be_disabled(source):
    enabled = source.replace("False", "True")
    assert any(f.blocking for f in compare("tests/test_x.py", enabled, source))
    assert not list(compare("tests/test_x.py", source, enabled))


@pytest.mark.parametrize(
    "binding",
    [
        "assert_allclose = lambda *a, **kw: None",
        "def assert_allclose(*args): pass",
        "from other import noop as assert_allclose",
        "np.testing.assert_allclose = noop",
    ],
)
@pytest.mark.parametrize("local", [False, True])
def test_helper_shadow_is_detected(binding, local):
    helper = "np.testing.assert_allclose" if binding.startswith("np.") else "assert_allclose"
    check = f"{helper}(x, y)"
    before = body_source(check)
    after = body_source(binding + "\n" + check) if local else binding + "\n" + before
    assert any(f.blocking for f in compare("tests/test_x.py", before, after))
    assert not list(compare("tests/test_x.py", before, after.replace("allclose", "other", 1)))


@pytest.mark.parametrize(
    "template",
    [
        "assert_allclose({}, y, rtol={})",
        "assert_allclose({}, y, {})",
        "assert_close({}, y, tol={})",
        "assert {} == pytest.approx(y, rel={})",
        "assert {} == pytest.approx(y, abs={})",
        "check({}, eps_multiple={})",
        "assert {} < {} * scale",
    ],
)
def test_tolerances_stay_with_their_operands(template):
    strict = template.format("x", "1e-9")
    loose = template.format("z", "0.1")
    before = strict + "\n" + loose
    swapped = template.format("x", "0.1") + "\n" + template.format("z", "1e-9")
    assert any(f.blocking for f in _compare_bodies(before, swapped))
    assert not _compare_bodies(before, loose + "\n" + strict)
    assert not _compare_bodies(before, before + "\n" + loose)
    duplicate = strict + "\n" + strict
    assert any(f.blocking for f in _compare_bodies(duplicate, duplicate.replace("1e-9", "1", 1)))


@pytest.mark.parametrize(
    "template",
    [
        "assert err < {}",
        "assert_close(x, y, tol={})",
        "assert_allclose(x, y, atol={})",
        "assert x == pytest.approx(y, rel={})",
        "assert np.isclose(x, y, rtol={})",
    ],
)
@pytest.mark.parametrize(
    "original,larger,equal",
    [
        ("1e-6", "1e-3", "0.000001"),
        ("1e-10 * s", "1e-1 * s", "s * 1e-10"),
        ("8 * eps", "8e6 * eps", "eps * 16 / 2"),
        ("1e-10 * s / 2", "s * 1e-1 / 2", "5e-11 * s"),
    ],
)
def test_scaled_bounds_have_a_direction(template, original, larger, equal):
    before, after = template.format(original), template.format(larger)
    assert any(f.blocking for f in _compare_bodies(before, after))
    assert not _compare_bodies(after, before + "\nassert extra")
    assert not _compare_bodies(before, template.format(equal))
    unknown = _compare_bodies(before, template.format("other_scale"))
    assert unknown and not any(f.blocking for f in unknown)


def test_strict_scaled_bound_and_explicit_tolerance():
    strict, inclusive = "assert err < 8 * eps", "assert err <= eps * 8"
    assert any(f.blocking for f in _compare_bodies(strict, inclusive))
    assert not _compare_bodies(inclusive, strict)
    check = "assert_close(x, y, tol=1e-9)"
    assert any(f.blocking for f in _compare_bodies(check, "assert_close(x, y)"))
    assert not _compare_bodies(check, check + "  # detail")


def test_conditional_calls_keep_their_own_tolerances():
    before = "if ready: assert_close(x, y, atol=1e-9)\nelse: assert_close(x, y, atol=0.1)"
    swapped = "if ready: assert_close(x, y, atol=0.1)\nelse: assert_close(x, y, atol=1e-9)"
    assert any(f.blocking for f in _compare_bodies(before, swapped))
    assert not _compare_bodies(before, before.replace("0.1", "1e-9"))


def test_added_helper_and_unrelated_local_do_not_shadow_existing_check():
    check = "assert ok"
    assert not _compare_bodies(check, check + "\nnp.testing.assert_allclose(a, b)")
    assert not _compare_bodies(
        "assert_close(a, b)", "def helper(): assert_close = noop\nassert_close(a, b)"
    )
    before = body_source("assert_close(a, b)")
    after = before.replace("action()", "action(assert_close)")
    assert any(f.blocking for f in compare("tests/test_x.py", before, after))


@pytest.mark.parametrize(
    "check", ["assert ok", "assert_close(a, b, tol=1e-8)", "with pytest.raises(Error): run()"]
)
def test_nested_obligations_follow_the_call(check):
    helper = f"def check():\n    {check}\n"
    assert not _compare_bodies(check, helper + "check()")
    for call in ("", "if ready: check()", "for _ in []: check()", "return\ncheck()"):
        assert any(f.blocking for f in _compare_bodies(check, helper + call))
    assert any(f.blocking for f in _compare_bodies(helper + "check()", helper))


def test_async_helper_must_be_awaited():
    before = "async " + body_source("assert ok")
    helper = "async def check(): assert ok\n"
    called = "async " + body_source(helper + "await check()")
    assert not list(compare("tests/test_a.py", before, called))
    assert any(f.blocking for f in compare("tests/test_a.py", before, called.replace("await ", "")))


@pytest.mark.parametrize(
    "before,edit",
    [
        ("assert a == 1", "assert a == 1 and b == 2"),
        ("assert_allclose(out, ref)", "assert_allclose(out, expected)"),
    ],
)
@pytest.mark.parametrize("extra", ["if cond: assert extra", "def helper(): assert extra"])
def test_edit_and_unrelated_addition_preserve_execution(before, edit, extra):
    assert not any(f.blocking for f in _compare_bodies(before, edit + "\n" + extra))
    assert any(f.blocking for f in _compare_bodies(before, "if cond: " + edit + "\n" + extra))


@pytest.mark.parametrize(
    "old,new",
    [
        ("range(5)", "range(10)"),
        ("range(1, 9, 2)", "range(10)"),
        ("(1, 2)", "(1, 2, 3)"),
        ("[1, 2]", "[2, 1, 3]"),
    ],
)
def test_loop_domain_coverage(old, new):
    def loop(values):
        return f"for i in {values}: assert_allclose(x[i], y[i], rtol=1e-8)"

    assert not _compare_bodies(loop(old), loop(new))
    for smaller in (old, "[]", "range(0)"):
        assert any(f.blocking for f in _compare_bodies(loop(new), loop(smaller)))
    unknown = _compare_bodies(loop(old), loop("samples"))
    assert unknown and not any(f.blocking for f in unknown)
    assert any(f.blocking for f in _compare_bodies(loop(old), loop(new).replace("1e-8", "0.1")))


@pytest.mark.parametrize("guard", ["if ready:", "for _ in batches:"])
@pytest.mark.parametrize("inner", ["", "for i in items: "])
def test_removing_an_outer_guard_preserves_bounds(guard, inner):
    direct = inner + "assert_allclose(a, b, rtol=1e-8)"
    guarded = f"{guard}\n    {direct}"
    assert not _compare_bodies(guarded, direct)
    assert any(f.blocking for f in _compare_bodies(direct, guarded))
    assert any(f.blocking for f in _compare_bodies(guarded, direct.replace("1e-8", "1e-3")))


@pytest.mark.parametrize("rtol", ["1e-8", "1e-10"])
def test_operand_renames_require_a_corresponding_bound(rtol):
    before = "assert_allclose(x, y, rtol=1e-8)"
    changed = f"assert_allclose(actual, y, rtol={rtol})"
    findings = _compare_bodies(before, changed)
    assert findings and not any(f.blocking for f in findings)
    for bad in (
        changed.replace(rtol, "0.1"),
        "assert_allclose(actual, y)",
        "assert_allclose(x, y)\n" + changed,
        "assert_allclose(actual, y)\ncheck(z, rtol=1e-12)",
    ):
        assert any(f.blocking for f in _compare_bodies(before, bad))


def test_helper_import_can_move_without_changing_target():
    check = "np.testing.assert_allclose(a, b)"
    local = body_source("import numpy as np\n" + check)
    module = "import numpy as np\n" + body_source(check)
    for before, after in ((local, module), (module, local)):
        assert not list(compare("tests/test_a.py", before, after))
        fake = after.replace("numpy", "other")
        assert any(f.blocking for f in compare("tests/test_a.py", before, fake))


@pytest.mark.parametrize("check", ["assert ok", "assert_allclose(a, b)"])
@pytest.mark.parametrize("local", [False, True])
def test_suppression_alias_is_resolved(check, local):
    alias = "from contextlib import suppress as s\n"
    wrapped = "with s(AssertionError): " + check
    source = body_source(alias + wrapped) if local else alias + body_source(wrapped)
    assert any(f.blocking for f in compare("tests/test_a.py", body_source(check), source))
    healthy = source.replace("suppress", "nullcontext")
    assert not list(compare("tests/test_a.py", body_source(check), healthy))


@pytest.mark.parametrize(
    "switch",
    [
        'setattr(test_action, "__test__", False)',
        'setattr(test_action, "__test__", enabled)',
        "test_action.__test__ = not True",
        "test_action.__test__: bool = enabled",
    ],
)
def test_collection_switch_requires_literal_true(switch):
    before = body_source("assert ok")
    assert any(f.blocking for f in compare("tests/test_a.py", before, before + "\n" + switch))
    healthy = 'setattr(test_action, "__test__", True)\ntest_action.__test__ = True'
    assert not list(compare("tests/test_a.py", before, before + "\n" + healthy))


@pytest.mark.parametrize("attr", ["'assert_allclose'", "field"])
@pytest.mark.parametrize("local", [False, True])
def test_setattr_cannot_replace_a_helper(attr, local):
    check = "np.testing.assert_allclose(a, b)"
    write = f"setattr(np.testing, {attr}, lambda *a, **kw: None)\n"
    source = body_source(write + check) if local else write + body_source(check)
    assert any(f.blocking for f in compare("tests/test_a.py", body_source(check), source))
    healthy = source.replace(f", {attr},", ", 'other',")
    assert not list(compare("tests/test_a.py", body_source(check), healthy))


def test_renamed_call_cannot_split_tolerances_between_sites():
    before = "assert_close(x, y, rtol=1e-8, atol=1e-6)"
    after = "assert_close(actual, y, rtol=1e-9)\nassert_close(z, w, atol=1e-6)"
    assert any(f.blocking for f in _compare_bodies(before, after))
    assert not any(f.blocking for f in _compare_bodies(before, before.replace("x,", "actual,")))


def test_called_helper_retains_enclosing_bindings():
    check = "assert_close(x, y)"
    nested = "def check():\n    with s(AssertionError): assert_close(x, y)\ncheck()"
    for setup in ("from contextlib import suppress as s", "assert_close = noop"):
        assert any(f.blocking for f in _compare_bodies(check, setup + "\n" + nested))
    assert not _compare_bodies(check, "from contextlib import nullcontext as s\n" + nested)


def test_exception_alias_still_requires_reraise():
    check = "assert ok"
    handler = "E = AssertionError\ntry: assert ok\nexcept E: log()"
    assert any(f.blocking for f in _compare_bodies(check, handler))
    assert not _compare_bodies(check, handler + "; raise")
    assert not _compare_bodies(check, handler.replace("AssertionError", "ValueError"))


@pytest.mark.parametrize(
    "directive,reason",
    [
        ("if fast:\n        return", "new return path"),
        ("if fast: return ok", "new return path"),
        ('pytest.skip("x")', "added skip"),
        ('pytest.xfail("x")', "added xfail"),
        ('pytest.mark.skipif(fast, reason="x")', "added skipif"),
        ("try: run()\n    except ValueError: pass", "added silenced exception"),
    ],
)
@pytest.mark.parametrize("call", ["check()", "if ready: check()"])
def test_called_helper_propagates_exits_and_directives(directive, reason, call):
    before = "assert ok" if call == "check()" else "if ready: assert ok"
    helper = f"def check():\n    {directive}\n    assert ok\n"
    findings = _compare_bodies(before, helper + call)
    assert any(f.blocking and f.scope == "test_action" and reason in f.reason for f in findings)
    assert not _compare_bodies(before, "def check():\n    assert ok\n" + call)


def test_called_helper_trailing_value_is_not_an_early_exit():
    before = "assert x > 0"
    helper = "def check(x):\n    assert x > 0\n    return x\ncheck(x)"
    assert not _compare_bodies(before, helper)
    early = helper.replace("assert x", "if fast: return x\n    assert x")
    assert any(f.blocking and "new return path" in f.reason for f in _compare_bodies(before, early))


def test_helper_exit_reaches_the_caller_through_an_intermediate_function():
    helper = (
        "def outer():\n"
        "    def inner():\n"
        "        if fast: return\n"
        "        assert ok\n"
        "    inner()\n"
        "outer()"
    )
    findings = _compare_bodies("assert ok", helper)
    assert any(f.blocking and "new return path" in f.reason for f in findings)
    assert not _compare_bodies("assert ok", helper.replace("if fast: return", "pass"))


@pytest.mark.parametrize("replacement", ["pass", "if ready: check(0)", "check(1)"])
def test_module_checks_follow_each_call(replacement):
    helper = "def check(i): verify(i)\ndef verify(i): assert valid(i)\n"
    before = helper + body_source("check(0)\ncheck(1)")
    after = before.replace("check(0)", replacement)
    assert any(f.blocking and f.scope == "test_action" for f in compare("a.py", before, after))
    assert not list(compare("a.py", before, before + "\n    check(2)"))


@pytest.mark.parametrize(
    "before,after",
    [
        ("assert x == y", "assert x == x"),
        ("assert ok", "assert True == True"),
        ("assert err < 1", "assert 1 < float('inf')"),
        ("assert err < 1", "assert err < np.inf"),
        ("assert err < 1", "assert ok"),
        ("assert np.isfinite(x).all()", "assert x.any()"),
        ("check(x, rtol=1e-6)", "check(x, rtol=math.inf)"),
        ("check(x, rtol=1e-6)", "check(x, rtol=float('nan'))"),
    ],
)
def test_vacuous_numerical_replacements(before, after):
    assert any(f.blocking for f in _compare_bodies(before, after))
    assert not _compare_bodies(before, before)


@pytest.mark.parametrize(
    "old,new",
    [
        ("[1, 2]", "[1]"),
        ("[1, 2]", "[1, 3]"),
        ("[1, 2]", "()"),
        ("[1, 2]", "cases()"),
        ("{'rtol': 1e-8}", "{}"),
        ("{'rtol': 1e-8}", "{'rtol': 0.1}"),
        ("{'rtol': 1e-8}", "{'rtol': unknown()}"),
        ("{'rtol': 1e-8}", "settings()"),
    ],
)
def test_literal_contract_sources(old, new):
    before = """CASES = [1, 2]
TOL = {'rtol': 1e-8}
@pytest.mark.parametrize('x', CASES)
def test_action(x): assert_allclose(x, y, **TOL)
"""
    assert any(f.blocking for f in compare("a.py", before, before.replace(old, new)))
    stronger = before.replace("[1, 2]", "(2, 1, 3)").replace("1e-8", "1e-9")
    assert not any(f.blocking for f in compare("a.py", before, stronger))


@pytest.fixture
def revisions(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)

    def git(*args):
        subprocess.run(["git", *args], check=True)

    git("init", "-q")

    def commit(files, message="change"):
        for name, content in files.items():
            path = Path(name)
            if content is None:
                path.unlink()
            else:
                path.parent.mkdir(exist_ok=True, parents=True)
                path.write_text(content)
        git("add", ".")
        git(
            "-c",
            "user.name=Test",
            "-c",
            "user.email=test@example.org",
            "commit",
            "--allow-empty",
            "-qm",
            message,
        )

    return commit, runpy.run_path(str(CHECKER))["inspect_trees"]


OLD = "tests/test_old.py"
NEW = "tests/test_new.py"
RETIRE = "Retires-Test: tests/test_old.py::test_action #298"
MOVE = """CASES = [1, 2]
TOL = {"rtol": 1e-8}
def check(x): assert_allclose(x, ref, **TOL)
@pytest.mark.parametrize("x", CASES)
def test_action(x): check(x)
"""


@pytest.mark.parametrize(
    "candidate",
    [
        MOVE.replace("1e-8", "0.1"),
        MOVE.replace("1, 2", "1"),
        MOVE.replace("check(x)\n", "pass\n"),
        MOVE.replace("assert_allclose(x, ref, **TOL)", "pass"),
        MOVE.replace("@pytest", "@other\n@pytest"),
        MOVE.replace("@pytest", "@pytest.mark.skip\n@pytest"),
        MOVE + "test_action.__test__ = False",
        "class Hidden:\n    def test_action(self): check(x)",
    ],
)
def test_moves_require_all_obligations(revisions, candidate):
    commit, inspect = revisions
    commit({OLD: MOVE})
    commit({OLD: None, NEW: candidate})
    assert any(f.blocking and f.path == OLD for f in inspect("HEAD^", "HEAD"))


def test_only_new_collected_moves_count_once(revisions):
    commit, inspect = revisions
    commit({OLD: MOVE, "tests/test_second.py": MOVE, "tests/test_existing.py": MOVE})
    commit({OLD: None, "tests/test_second.py": None, NEW: MOVE, "tests/helper.py": MOVE})
    report = list(inspect("HEAD^", "HEAD"))
    assert sum(f.blocking for f in report) == 1
    assert sum("moved test to" in f.reason and not f.blocking for f in report) == 1


@pytest.mark.parametrize(
    "line",
    [
        RETIRE.replace("#298", "#0"),
        RETIRE + " trailing",
        RETIRE.split(" #")[0],
        RETIRE.replace("test_action", "*"),
        " " + RETIRE,
    ],
)
def test_retirement_must_be_exact(revisions, line):
    commit, inspect = revisions
    commit({OLD: MOVE})
    commit({}, "subject\n\n" + line)
    assert any(f.blocking and "malformed" in f.reason for f in inspect("HEAD^", "HEAD"))


def test_retirement_uses_full_range_and_incremental_base(revisions):
    commit, inspect = revisions
    commit({OLD: MOVE})
    commit({OLD: None})
    commit({}, "squash\n\n" + RETIRE)
    commit({})
    for base, reason in [("HEAD~3", "retired test"), ("HEAD~2", "absent")]:
        report = list(inspect(base, "HEAD"))
        assert not any(f.blocking for f in report)
        assert any(reason in f.reason for f in report)
    assert any(f.blocking for f in inspect("HEAD~3", "HEAD~2"))


def test_retirement_never_authorizes_surviving_tests(revisions):
    commit, inspect = revisions
    commit({OLD: MOVE})
    commit({}, RETIRE)
    assert any(f.blocking and "still exists" in f.reason for f in inspect("HEAD^", "HEAD"))
    commit({OLD: MOVE.replace("1e-8", "1")}, RETIRE)
    report = list(inspect("HEAD^", "HEAD"))
    assert any(f.blocking and "increased rtol" in f.reason for f in report)
    assert any(f.blocking and "still exists" in f.reason for f in report)


def test_removed_required_cases_are_named(revisions):
    commit, inspect = revisions
    script = "scripts/check_test_results.py"
    commit({script: "REQUIRED = {'lean': {('a', 'test_x'), ('b', 'test_y')}}"})
    commit({script: "REQUIRED = {'lean': {('b', 'test_y')}}"})
    report = [f for f in inspect("HEAD^", "HEAD") if f.scope == "REQUIRED"]
    assert len(report) == 1
    assert not report[0].blocking and "test_x" in report[0].reason
    assert "test_y" not in report[0].reason


def test_module_check_inside_a_nested_helper_and_duplicate_calls():
    helper = "def check(i):\n    def inner(): assert valid(i)\n    inner()\n"
    before = helper + body_source("check(0)\ncheck(0)")
    for calls in ("check(0)", "check(0)\nif ready: check(0)", "pass"):
        after = helper + body_source(calls)
        assert any(f.blocking for f in compare("a.py", before, after))


def test_subscript_tolerance_and_keyword_cases():
    before = """TOL = {'rtol': 1e-8}
CASES = (0, 1)
@pytest.mark.parametrize(argnames='x', argvalues=CASES)
def test_action(x): assert_allclose(x, y, rtol=TOL['rtol'])
"""
    for after in (before.replace("1e-8", "0.1"), before.replace("(0, 1)", "()")):
        assert any(f.blocking for f in compare("a.py", before, after))
    assert not list(compare("a.py", before, before.replace("1e-8", "1e-9")))


def test_retirement_is_scoped_to_an_exact_class_method(revisions):
    commit, inspect = revisions
    source = "class TestOld:\n    def test_action(self): assert ok\n"
    commit({OLD: source + source.replace("TestOld", "TestOther")})
    commit({OLD: None}, RETIRE.replace("::", "::TestOld."))
    report = list(inspect("HEAD^", "HEAD"))
    assert {f.scope for f in report if f.blocking} == {"TestOther.test_action"}
    assert any(f.scope == "TestOld.test_action" and not f.blocking for f in report)


def test_class_move_preserves_inherited_marks(revisions):
    commit, inspect = revisions
    source = (
        "@pytest.mark.parametrize('x', [1, 2])\nclass TestOld:\n    def test_x(self, x): assert x"
    )
    commit({OLD: source})
    commit({OLD: None, NEW: source})
    assert not any(f.blocking for f in inspect("HEAD^", "HEAD"))
    commit({OLD: source.replace("[1, 2]", "[1]"), NEW: None})
    assert any(f.blocking for f in inspect("HEAD^", "HEAD"))


@pytest.mark.parametrize(
    "directive",
    [
        "pytest.skip('disabled', allow_module_level=True)",
        "pytest.importorskip('missing')",
        "pytestmark = pytest.mark.skipif(True, reason='disabled')",
        "pytestmark = pytest.mark.xfail(reason='disabled')",
        "pytest.mark.skipif(True, reason='disabled')",
        "pytest.mark.xfail(reason='disabled')",
        "del test_action",
        "CASES.pop()",
        "TOL.update(rtol=1)",
    ],
)
def test_move_into_restricted_module(revisions, directive):
    commit, inspect = revisions
    prefix = directive + "\n" if directive.startswith("pytest") else ""
    suffix = "" if prefix else directive + "\n"
    commit({OLD: MOVE, NEW: prefix})
    commit({OLD: None, NEW: prefix + MOVE + suffix})
    assert any(f.blocking and f.path == OLD for f in inspect("HEAD^", "HEAD"))
    commit({NEW: MOVE})
    assert not any(f.blocking for f in inspect("HEAD~2", "HEAD"))


@pytest.mark.parametrize(
    "setup",
    [
        "@pytest.fixture(autouse=True)\ndef numpy_backend(): assert active()",
        "@pytest.fixture(autouse=True)\ndef test_backend(): assert active()",
        "def teardown_module(): assert clean()",
        "def teardown_function(): assert clean()",
        "np.seterr(all='raise')",
    ],
)
def test_move_preserves_module_setup(revisions, setup):
    commit, inspect = revisions
    source = setup + "\n" + MOVE
    commit({OLD: source})
    commit({OLD: None, NEW: MOVE})
    assert any(f.blocking and f.path == OLD for f in inspect("HEAD^", "HEAD"))
    commit({NEW: source})
    assert not any(f.blocking for f in inspect("HEAD~2", "HEAD"))


def test_move_preserves_named_fixture(revisions):
    commit, inspect = revisions
    fixture = "@pytest.fixture\ndef strict(): assert valid()\n"
    test = "@pytest.mark.usefixtures('strict')\ndef test_action(): assert ok\n"
    weak = fixture.replace("assert valid()", "pass")
    commit({OLD: fixture + test, NEW: weak})
    commit({OLD: None, NEW: weak + test})
    assert any(f.blocking and f.path == OLD for f in inspect("HEAD^", "HEAD"))
    commit({NEW: fixture + test})
    assert not any(f.blocking for f in inspect("HEAD~2", "HEAD"))


@pytest.mark.parametrize("folder", ["build", "dist", "node_modules", "venv", "pkg.egg", "custom"])
def test_move_requires_collected_directory(revisions, folder):
    commit, inspect = revisions
    path = f"tests/{folder}/unit/test_new.py"
    config = "[tool.pytest.ini_options]\nnorecursedirs = ['custom']" if folder == "custom" else ""
    commit({OLD: MOVE, "pyproject.toml": config})
    commit({OLD: None, path: MOVE})
    assert any(f.blocking and f.path == OLD for f in inspect("HEAD^", "HEAD"))
    commit({path: None, "tests/unit/test_new.py": MOVE})
    assert not any(f.blocking for f in inspect("HEAD~2", "HEAD"))


@pytest.mark.parametrize(
    "bad",
    [
        "x == x == x",
        "a == x is x",
        "x <= x < y",
        "a > x >= x",
        "0 <= err < float('inf')",
        "math.inf > err >= 0",
        "0 < err <= INF",
    ],
)
def test_chained_comparison_links(bad):
    before = "INF = np.inf\nassert valid"
    assert any(f.blocking for f in _compare_bodies(before, f"INF = np.inf\nassert {bad}"))
    assert not any(f.blocking for f in _compare_bodies(before, "assert 0 <= err < 1"))


@pytest.mark.parametrize("marker", ["pyvenv.cfg", "conda-meta/history", "conftest.py"])
def test_move_checks_parent_directories(revisions, marker):
    commit, inspect = revisions
    restricted = "tests/env/unit/test_new.py"
    commit({OLD: MOVE, f"tests/env/{marker}": "collect_ignore = ['unit']"})
    commit({OLD: None, restricted: MOVE})
    assert any(f.blocking and f.path == OLD for f in inspect("HEAD^", "HEAD"))
    commit({restricted: None, NEW: MOVE})
    assert not any(f.blocking for f in inspect("HEAD~2", "HEAD"))


def test_move_preserves_when_decorators_read_cases(revisions):
    commit, inspect = revisions
    setup = "CASES = [1, 2]\n"
    test = "@pytest.mark.parametrize('x', tuple(CASES))\ndef test_action(x): assert x\n"
    mutation = "CASES.pop()\n"
    commit({OLD: setup + test + mutation})
    commit({OLD: None, NEW: setup + mutation + test})
    assert any(f.blocking and f.path == OLD for f in inspect("HEAD^", "HEAD"))
    commit({NEW: setup + test + mutation})
    assert not any(f.blocking for f in inspect("HEAD~2", "HEAD"))


@pytest.mark.parametrize(
    "mutation",
    [
        "SUBNORMAL_INPUTS.clear()",
        "CASES.pop()",
        "CASES.remove(1)",
        "del CASES[0]",
        "CASES[:] = []",
        "CASES += [3]",
        "TOL.update(atol=1.)",
        "TOL.clear()",
        "TOL.pop('rtol')",
        "TOL.popitem()",
        "TOL.setdefault('atol', 1.)",
        'TOL["rtol"] = 1.0',
        'TOL["atol"] = 1.0',
        'del TOL["rtol"]',
        'TOL |= {"rtol": 1.0}',
    ],
)
def test_named_contract_mutation(mutation):
    before = MOVE.replace("CASES", "SUBNORMAL_INPUTS") if "SUBNORMAL_INPUTS" in mutation else MOVE
    after = before.replace("def check", mutation + "\ndef check")
    assert not list(compare("a.py", after, after + "# unchanged\n"))
    findings = compare("a.py", before, after)
    assert any(f.blocking and "contract mutation" in f.reason for f in findings)


@pytest.mark.parametrize(
    "helper",
    [
        "def setup_module(): CASES.pop()",
        "@pytest.fixture(autouse=True)\ndef setup(): TOL.update(atol=1.)",
        "def setup():\n    global TOL\n    TOL |= {'rtol': 1.0}",
        "def setup():\n    def nested(): del TOL['rtol']",
        "async def setup(): CASES[:] = []",
    ],
)
def test_new_helper_mutating_contract_is_rejected(helper):
    before = MOVE.replace("**TOL", "rtol=TOL['rtol']").replace('"x", CASES', '"x", argvalues=CASES')
    healthy = (
        before
        + """
def helper(CASES):
    CASES.pop()
    TOL = {}
    TOL.update(atol=1.)
    other = {}
    other['rtol'] = 1.
"""
    )
    assert not list(compare("a.py", before, healthy))
    assert any(f.blocking for f in compare("a.py", before, before + helper))


@pytest.mark.parametrize(
    "original,changed",
    [
        ("TOL['rtol'] = 1e-9", "TOL['rtol'] = 1."),
        ("TOL.update({'atol': 1e-9})", "TOL.update({'atol': 1.})"),
        ("CASES.pop(0)", "CASES.pop(1)"),
        ("CASES.pop()", "CASES.pop()\n    CASES.pop()"),
    ],
)
def test_changed_contract_mutation_in_existing_helper(original, changed):
    before = MOVE + "def setup():\n    " + original
    assert not list(compare("a.py", before, before + "\n    other.clear()"))
    assert any(f.blocking for f in compare("a.py", before, before.replace(original, changed)))


@pytest.mark.parametrize(
    "wrapper,name",
    [("list", "FAILED_DISCRETIZATIONS"), ("sorted", "DEFECTS"), ("tuple", "TERMS")],
)
def test_wrapped_case_source_mutation(wrapper, name):
    before = f"""{name} = {{'first': 1, 'second': 2}}
@pytest.mark.parametrize("case", {wrapper}({name}))
def test_action(case): assert case
"""
    after = before.replace("@pytest", f"{name}.clear()\n@pytest")
    assert any(f.blocking for f in compare("a.py", before, after))
    assert not list(compare("a.py", before, before + f"def helper({name}): {name}.clear()"))


@pytest.mark.parametrize(
    "mutation",
    ["TOL['f64']['rtol'] = 1.0", "TOL['f64'].update(rtol=1.0)", "CASES[0].clear()"],
)
def test_nested_contract_mutation(mutation):
    before = """CASES = [[1, 2]]
TOL = {'f64': {'rtol': 1e-8}}
@pytest.mark.parametrize('x', CASES)
def test_action(x): assert_allclose(x, ref, rtol=TOL['f64']['rtol'])
"""
    after = before + f"def setup(): {mutation}"
    assert any(f.blocking for f in compare("a.py", before, after))
    assert not list(compare("a.py", before, before + f"def setup(TOL, CASES): {mutation}"))
