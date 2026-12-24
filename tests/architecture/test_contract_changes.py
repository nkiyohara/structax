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
    ranged = subprocess.run(
        [sys.executable, "-I", CHECKER, "HEAD^..HEAD"],
        cwd=tmp_path,
        capture_output=True,
        text=True,
    )
    assert ranged.returncode == 1 and ranged.stdout == result.stdout
    for invalid in (["HEAD^...HEAD"], ["HEAD^..HEAD", "HEAD"], ["..HEAD"], ["HEAD.."]):
        rejected = subprocess.run(
            [sys.executable, "-I", CHECKER, *invalid], cwd=tmp_path, capture_output=True
        )
        assert rejected.returncode == 2 and b"expected BASE..HEAD" in rejected.stderr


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


@pytest.mark.parametrize("factory", ["Library.compose", "Rules.compose", "unknown.compose"])
def test_default_provider_factory_binding(factory):
    catalog = runpy.run_path(str(CHECKER))["Catalog"]

    def source(ref, path):
        if path == "src/structax/api/defaults.py":
            return f"default_rules = {factory}(provider)"
        return ""

    from unittest.mock import patch

    with patch.dict(catalog.exports.__wrapped__.__globals__, source=source):
        exports = catalog("head").exports("structax.api.defaults")
    assert ("default_rules" in exports) == (factory != "unknown.compose")
