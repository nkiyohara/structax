"""G0 execution semantics and frozen Comparator dependencies."""

import ast
import os
import re
import shutil
import subprocess
from collections import defaultdict
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
LEAN = ROOT / "lean"
INVENTORY = Path(__file__).with_name("lean_inventory.lean")
PIN = os.environ.get("COMPARATOR") or next(
    line.split()[1]
    for line in (ROOT / ".github/workflows/ci.yml").read_text().splitlines()
    if line.strip().startswith("COMPARATOR:")
)


def frozen_diff(root, pin, modules):
    assert modules
    files = ["lean/" + m.replace(".", "/") + ".lean" for m in sorted(modules)]
    subprocess.run(["git", "diff", "--exit-code", pin, "HEAD", "--", *files], cwd=root, check=True)


def in_core(module):
    return module == "Structax.IR" or module.startswith("Structax.IR.")


def independent(inventory, frozen):
    """A core extension must participate in a theorem about the shared execution."""
    syntax = {}
    evaluators = defaultdict(set)
    dependencies = defaultdict(set)
    statements = set()
    for kind, module, *fields in inventory:
        if kind == "syntax":
            syntax[fields[0]] = module
        elif kind in {"def", "theorem"}:
            name, ref, in_type = fields
            dependencies[name].add(ref)
            if kind == "theorem" and in_core(module):
                statements.add(name)
            if (
                kind == "def"
                and in_type == "true"
                and name.split(".")[-1].lower()
                in {
                    "eval",
                    "evaluate",
                    "semantics",
                    "denote",
                    "interpret",
                    "run",
                    "exact",
                    "read",
                    "execute",
                    "denotation",
                    "meaning",
                    "sem",
                    "interp",
                }
            ):
                evaluators[module, name].add(ref)

    connected = set()
    for theorem in statements:
        seen = set()
        todo = [theorem]
        while todo:
            name = todo.pop()
            if name not in seen:
                seen.add(name)
                todo.extend(dependencies[name] - seen)
        if "Structax.IR.Program.run" in seen:
            connected.update(seen)

    problems = set()
    for (module, name), refs in evaluators.items():
        for term in refs & syntax.keys():
            owners = {syntax[term], module}
            if all(map(in_core, owners)) and name in connected:
                continue
            if owners <= frozen and not any(map(in_core, owners)):
                continue
            problems.add((syntax[term], term, module, name))
    return problems


@pytest.mark.slow
def test_execution_semantics(lean_library, tmp_path):
    # Real compiled controls, including an unrelated inductive and a disconnected
    # evaluator inside IR. Importing the shared library alone cannot pass.
    modules = {
        ".".join(p.relative_to(LEAN).with_suffix("").parts)
        for p in (LEAN / "Structax").rglob("*.lean")
    }
    # Compile standalone modules too. A harmless new inductive need not be
    # re-exported just to participate in this inventory.
    build = LEAN / ".lake/build/lib/lean"
    missing = [
        m for m in modules if not build.joinpath(*m.split(".")).with_suffix(".olean").exists()
    ]
    if missing:
        subprocess.run(["lake", "build", *("+" + m for m in missing)], cwd=LEAN, check=True)

    # Lean resolves the whole Structax package under one search root.
    shutil.copytree(build / "Structax", tmp_path / "Structax", copy_function=os.symlink)
    for file in build.glob("Structax.*"):
        (tmp_path / file.name).symlink_to(file)
    controls = {"Structax.Outside": "Term", "Structax.IR.Detached": "Tree"}
    for module, term in controls.items():
        path = tmp_path.joinpath(*module.split(".")).with_suffix(".lean")
        assert module not in modules
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(f"""import Structax.IR
namespace {term}Test
inductive Tag where | ok
inductive {term} where | lit (n : Nat)
def eval : {term} → Nat
  | .lit x => x
end {term}Test
""")
        subprocess.run(
            ["lake", "env", "lean", "-R", tmp_path, "-o", path.with_suffix(".olean"), path],
            cwd=LEAN,
            check=True,
        )

    imports = "".join(f"import {m}\n" for m in sorted(modules | controls.keys()))
    audit = tmp_path / "Inventory.lean"
    audit.write_text(imports + INVENTORY.read_text())
    search = subprocess.check_output(["lake", "env", "printenv", "LEAN_PATH"], cwd=LEAN, text=True)
    result = subprocess.run(
        ["lean", audit],
        cwd=LEAN,
        text=True,
        capture_output=True,
        env={
            **os.environ,
            "COMPARATOR": PIN,
            "LEAN_PATH": os.pathsep.join((str(tmp_path), search.strip())),
        },
    )
    assert result.returncode == 0, result.stdout + result.stderr
    records = [line.split("\t") for line in result.stdout.splitlines()]
    assert modules <= {r[1] for r in records if r[0] == "module"}
    frozen = {r[1] for r in records if r[0] == "frozen"}
    frozen_diff(ROOT, PIN, frozen)
    assert independent(records, frozen) == {
        (mod, f"{term}Test.{term}", mod, f"{term}Test.eval") for mod, term in controls.items()
    }
    assert any("CheckedSolve" in name for _, _, _, name in independent(records, set()))


def test_frozen_diff_rejects_one_line(tmp_path):
    def git(*args):
        return subprocess.check_output(["git", *args], cwd=tmp_path, text=True).strip()

    git("init", "-q")
    path = tmp_path / "lean/Structax/Reference.lean"
    path.parent.mkdir(parents=True)
    path.write_text("def value := 1\n")
    git("add", "lean")
    commit = ["-c", "user.name=Test", "-c", "user.email=test@example.org", "commit", "-qam"]
    git(*commit, "reference")
    pin = git("rev-parse", "HEAD")
    frozen_diff(tmp_path, pin, {"Structax.Reference"})
    path.write_text(path.read_text() + "-- changed\n")
    git(*commit, "mutation")
    with pytest.raises(subprocess.CalledProcessError) as failure:
        frozen_diff(tmp_path, pin, {"Structax.Reference"})
    assert failure.value.returncode == 1


PACKAGE = ROOT / "src/structax/interop/lean"


def spelling(node):
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        return node.attr
    return ""


def lowering(module, source):
    tree = ast.parse(source)
    for node in ast.walk(tree):
        if isinstance(node, (ast.Constant, ast.JoinedStr)):
            literal = (
                "".join(str(v.value) if isinstance(v, ast.Constant) else "x" for v in node.values)
                if isinstance(node, ast.JoinedStr)
                else str(node.value)
            )
            if module != "_templates" and re.search(
                r"(?m)^\s*import\s+(Structax|Lean)\b|run_cmd\s+IO.println.*ready with Lean"
                r"|\blet\s+(?:\w+\s*:\s*|:\s*)(?:ℕ|Nat|Status)\b|\blet\s+(?:s\d*|status)\s*:=",
                literal,
            ):
                yield node.lineno, "inline preamble or status"
            if module != "_registers" and re.search(r"\.bind\s+\(\.|:\s*Program\s", literal):
                yield node.lineno, "inline register"
        if not isinstance(node, ast.FunctionDef):
            continue
        names = {spelling(n) for n in ast.walk(node)}
        if node.name in {
            "_query",
            "_system",
            "checked_targets",
            "solve_slots",
            "product_slots",
            "query",
            "_query_entries",
        }:
            if names & {"Program", "Instruction", "_program", "program", "body", "results", "defs"}:
                yield node.lineno, "query reads SSA"
        if node.name == "_term_reader" and not {"interpret", "_ssa_reader"} <= names:
            yield node.lineno, "bypassed decoder"
        receivers = {
            n.attr
            for n in ast.walk(node)
            if isinstance(n, ast.Attribute) and spelling(n.value) == "terms"
        }
        if (
            module != "_operations"
            and "op" in names
            and receivers & {"binary", "unary", "permute", "reshape", "reduce", "diagonal", "cast"}
        ):
            yield node.lineno, "duplicate decoder"


def test_shared_lowering():
    assert not [
        (p, error) for p in PACKAGE.rglob("*.py") for error in lowering(p.stem, p.read_text())
    ]
    for source in (
        'text = "import Structax.IR"',
        'text = f"  let {name} : ℕ := {term}"',
        'text = "let status := .zero"',
        'text = f"let x := p.bind (.add {a} {b})"',
        "def _query(layout): return layout._program.results",
        "def _term_reader(terms): return custom(terms)",
        "def lower(ins): return terms.binary(ins.op)",
    ):
        assert list(lowering("_new", source)), source


def emission_paths(sources):
    for path, source in sources.items():
        for node in ast.walk(ast.parse(source)):
            if isinstance(node, ast.ClassDef) and "_CheckedExecution" in map(spelling, node.bases):
                yield path, node.name
            if isinstance(node, ast.Assign):
                for part in ast.walk(node.value):
                    if isinstance(part, ast.Constant) and "theorem checked" in str(part.value):
                        yield path, spelling(node.targets[0]), "checked"
            if isinstance(node, ast.FunctionDef):
                for part in ast.walk(node):
                    if isinstance(part, ast.Call) and spelling(part.func) in {
                        "_certify",
                        "_check",
                        "_ir_contract",
                        "_ssa_reader",
                        "_term_reader",
                        "status_reader",
                        "arithmetic",
                    }:
                        yield path, node.name, spelling(part.func)
                    if isinstance(part, ast.Constant) and isinstance(part.value, str):
                        if "theorem checked" in part.value:
                            yield path, node.name, "checked"


def test_reviewed_emission_paths():
    expected = {
        ("_actions", "CheckedActions"),
        ("_woodbury", "CheckedWoodburySolve"),
        ("_woodbury", "CheckedWoodburyPair"),
        ("_checked", "_CheckedProgram"),
        ("_checked", "_certify", "_check"),
        ("_checked", "__init__", "_certify"),
        ("_ssa", "_term_reader", "_ssa_reader"),
        ("_ssa", "_program_terms", "_term_reader"),
        ("_symbolic", "program", "_term_reader"),
        ("_diagonal", "_status", "status_reader"),
        ("_solve_gates", "_signals", "status_reader"),
        ("_diagonal", "_SOURCE", "checked"),
        ("_product", "_SOURCE", "checked"),
        ("_diagonal", "_entry", "_ssa_reader"),
        ("_product", "product_source", "_ssa_reader"),
        ("_actions", "__init__", "arithmetic"),
        ("_woodbury", "read", "arithmetic"),
        *(
            (m, "__init__", call)
            for m in ("_actions", "_woodbury")
            for call in ("_certify", "_ir_contract")
        ),
        *((m, "_source", "checked") for m in ("_actions", "_woodbury")),
    }
    sources = {
        str(p.relative_to(PACKAGE).with_suffix("")): p.read_text() for p in PACKAGE.rglob("*.py")
    }
    assert set(emission_paths(sources)) == expected
    sources["_extra"] = "def issue(): return engine._certify(source)"
    assert set(emission_paths(sources)) - expected == {("_extra", "issue", "_certify")}


def certificate_violations(source):
    """Follow local aliases into deterministic records, including quoted annotations."""
    tree = ast.parse(source)
    probabilistic = {"ProbabilisticCertificate"}
    thresholds = {"solve_tolerance", "eps", "epsilon", "ε"}
    deterministic = {"SolveCertificate", "VerifiedRun", "ColumnBounds", "ProductBound"}
    claims = {"certified_bound", "error_bound", "certified_error", "guaranteed_error"}
    for node in ast.walk(tree):
        if isinstance(node, ast.alias) and node.asname:
            for group in (probabilistic, thresholds, deterministic):
                if node.name in group:
                    group.add(node.asname)
    for node in ast.walk(tree):
        if isinstance(node, (ast.Assign, ast.AnnAssign)) and node.value is not None:
            targets = node.targets if isinstance(node, ast.Assign) else [node.target]
            assigned = {spelling(t) for t in targets} - {""}
            for group in (probabilistic, thresholds):
                if any(spelling(n) in group for n in ast.walk(node.value)):
                    group.update(assigned)
                    if group is thresholds and assigned & claims:
                        yield node.lineno, "heuristic bound"
        if isinstance(node, ast.keyword) and node.arg in claims:
            if any(spelling(n) in thresholds for n in ast.walk(node.value)):
                yield node.lineno, "heuristic bound"
        if isinstance(node, (ast.ClassDef, ast.Call)):
            name = node.name if isinstance(node, ast.ClassDef) else spelling(node.func)
            if name in deterministic:
                names = {spelling(n) for n in ast.walk(node)}
                for part in ast.walk(node):
                    if isinstance(part, ast.Constant) and isinstance(part.value, str):
                        names.update(re.findall(r"\w+", part.value))
                if probabilistic & names:
                    yield node.lineno, "probabilistic evidence"
                if thresholds & names:
                    yield node.lineno, "heuristic bound"


def test_certificate_separation():
    assert not [
        (p, error)
        for p in (ROOT / "src/structax").rglob("*.py")
        for error in certificate_violations(p.read_text())
    ]
    assert not list(
        certificate_violations("""
tol = solve_tolerance(n, dtype)
ok = residual < tol
proof = SolveCertificate(bound=verified_residual)
sample = ProbabilisticCertificate(probability=0.9)
""")
    )
    for expr in ("solve_tolerance(n, dtype)", "c * n * np.finfo(dtype).eps"):
        assert list(certificate_violations(f"x = {expr}\nSolveCertificate(bound=x)"))
        assert list(certificate_violations(f"certified_bound = {expr}"))
    for source in (
        'class VerifiedRun:\n    bounds: tuple["ProbabilisticCertificate", ...]',
        "class SolveCertificate(ProbabilisticCertificate): pass",
        "from mod import ProbabilisticCertificate as P\nx = P()\nVerifiedRun(bounds=x)",
    ):
        assert list(certificate_violations(source))
