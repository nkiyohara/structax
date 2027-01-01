"""G0 execution semantics and frozen Comparator dependencies."""

import ast
import os
import re
import shutil
import subprocess
from collections import Counter, defaultdict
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


def closure(edges, roots):
    seen = set()
    pending = list(roots)
    while pending:
        ref = pending.pop()
        if ref not in seen:
            seen.add(ref)
            pending.extend(edges[ref] - seen)
    return seen


def independent(inventory, frozen):
    """Require a definitional or equational path to shared execution."""
    syntax = {}
    consumers = []
    contract_deps = defaultdict(set)
    heads = defaultdict(set)
    contracts = defaultdict(set)
    equations = []
    for kind, *fields in inventory:
        if kind == "syntax":
            module, name = fields
            syntax[name] = module
        elif kind == "consumes":
            consumers.append(fields)
        elif kind == "contract_dep":
            contract_deps[fields[0]].add(fields[1])
        elif kind == "head":
            heads[fields[0]].add(fields[1])
        elif kind == "contract":
            contracts[fields[0]].add(fields[1])
        elif kind == "equation":
            equations.append(fields)

    # The pinned checker and its specification both belong to the contract.
    # Candidate proofs cannot add dependencies to these immutable roots.
    run = "Structax.IR.Program.run"
    connected = {run}
    for refs in contracts.values():
        seen = closure(contract_deps, refs)
        if run in seen:
            connected.update(seen)

    # A replay must return shared execution on every branch. Directed edges
    # `equation\t<certified>\t<backing>` flow from backing to certified only.
    bridges = defaultdict(set)
    for left, right in equations:
        bridges[right].add(left)
    replay = closure(bridges, [run])
    while new := {name for name, results in heads.items() if results <= replay} - replay:
        replay.update(closure(bridges, new))
    connected.update(replay)

    problems = set()
    for module, name, term in consumers:
        if term not in syntax:
            continue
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
        shared = (
            """
noncomputable def replay (p : Program Γ Δ) (ρ : Env (Val K) Γ) {s : Shape} (r : Ref Δ s) :=
  p.run ρ r
theorem replay_eq (p : Program Γ Δ) (ρ : Env (Val K) Γ) {s : Shape} (r : Ref Δ s) :
    replay p ρ r = p.run ρ r := rfl

abbrev Code := Tree
def evalAlias : Code → Nat
  | .lit x => x

noncomputable def evalFake (t : Tree) (p : Program Γ Δ) (ρ : Env (Val K) Γ)
    {s : Shape} (r : Ref Δ s) : Val K s := 0
theorem evalFake_eq (t : Tree) (p : Program Γ Δ) (ρ : Env (Val K) Γ)
    {s : Shape} (r : Ref Δ s) (h : evalFake t p ρ r = p.run ρ r) :
    evalFake t p ρ r = p.run ρ r := h

noncomputable def evalDead (t : Tree) (p : Program Γ Δ) (ρ : Env (Val K) Γ)
    {s : Shape} (r : Ref Δ s) : Nat :=
  match t with | .lit x => (fun _ => x) (p.run ρ r)
noncomputable def evalUnused (t : Tree) (p : Program Γ Δ) (ρ : Env (Val K) Γ)
    {s : Shape} (r : Ref Δ s) : Nat :=
  let _unused := p.run ρ r
  eval t

noncomputable def evalVac (t : Tree) (p : Program Γ Δ) (ρ : Env (Val K) Γ)
    {s : Shape} (r : Ref Δ s) : Val K s := 0
theorem evalVac_eq (t : Tree) (p : Program Γ Δ) (ρ : Env (Val K) Γ)
    {s : Shape} (r : Ref Δ s) (h : False) : evalVac t p ρ r = p.run ρ r := h.elim

noncomputable def evalHidden (t : Tree) (p : Program Γ Δ) (ρ : Env (Val K) Γ)
    {s : Shape} (r : Ref Δ s) : Val K s := 0
abbrev Agrees (t : Tree) (p : Program Γ Δ) (ρ : Env (Val K) Γ)
    {s : Shape} (r : Ref Δ s) := evalHidden t p ρ r = p.run ρ r
theorem evalHidden_eq (t : Tree) (p : Program Γ Δ) (ρ : Env (Val K) Γ)
    {s : Shape} (r : Ref Δ s) (h : Agrees t p ρ r) : evalHidden t p ρ r = p.run ρ r := h

def keepFirst {α β : Type} (a : α) (_ : β) := a
noncomputable def evalKeep (t : Tree) (p : Program Γ Δ) (ρ : Env (Val K) Γ)
    {s : Shape} (r : Ref Δ s) : Nat := keepFirst (eval t) (p.run ρ r)
noncomputable def evalConst (t : Tree) (p : Program Γ Δ) (ρ : Env (Val K) Γ)
    {s : Shape} (r : Ref Δ s) : Nat := Function.const _ (eval t) (p.run ρ r)
noncomputable def evalMixed (t : Tree) (p : Program Γ Δ) (ρ : Env (Val K) Γ)
    {s : Shape} (r : Ref Δ s) : Val K s := if eval t = 0 then p.run ρ r else 0

noncomputable def evalPartial (t : Tree) (p : Program Γ Δ) (ρ : Env (Val K) Γ)
    {s : Shape} (r : Ref Δ s) (fallback : Val K s) : Val K s :=
  match t with
  | .lit 0 => p.run ρ r
  | .lit (_+1) => fallback

noncomputable def forward (p : Program Γ Δ) (ρ : Env (Val K) Γ)
    {s : Shape} (r : Ref Δ s) : Val K s :=
  let result := p.run ρ r
  result
noncomputable def replayAll (t : Tree) (p : Program Γ Δ) (ρ : Env (Val K) Γ)
    {s : Shape} (r : Ref Δ s) : Val K s :=
  match t with
  | .lit 0 => forward p ρ r
  | .lit (n+1) => if n = 0 then p.run ρ r else replay p ρ r

-- Positive relational control: Prop-valued definition tied unconditionally via Iff.
def propGood (p : Program Γ Δ) (ρ : Env (Val K) Γ) (env : Env (Val K) Δ) : Prop :=
  @Eq (Env (Val K) Δ) env (p.run ρ)
theorem propGood_iff (p : Program Γ Δ) (ρ : Env (Val K) Γ) (env : Env (Val K) Δ) :
    propGood p ρ env ↔ @Eq (Env (Val K) Δ) env (p.run ρ) := Iff.rfl

-- Negative Prop-valued and non-sound cone controls: every one must be flagged.
def propDetached (t : Tree) : Prop := eval t = 0
abbrev HiddenProp := Prop
def propAliasReturn (t : Tree) : HiddenProp := eval t = 0
def propCodeAlias (c : Code) : Prop := evalAlias c = 0
def propFake (_t : Tree) (_p : Program Γ Δ) (_ρ : Env (Val K) Γ)
    (_env : Env (Val K) Δ) : Prop := True
theorem propFake_iff (t : Tree) (p : Program Γ Δ) (ρ : Env (Val K) Γ)
    (env : Env (Val K) Δ) (h : propFake t p ρ env ↔ @Eq (Env (Val K) Δ) env (p.run ρ)) :
    propFake t p ρ env ↔ @Eq (Env (Val K) Δ) env (p.run ρ) := h
def propVac (_t : Tree) (_p : Program Γ Δ) (_ρ : Env (Val K) Γ)
    (_env : Env (Val K) Δ) : Prop := False
theorem propVac_iff (t : Tree) (p : Program Γ Δ) (ρ : Env (Val K) Γ)
    (env : Env (Val K) Δ) (h : False) :
    propVac t p ρ env ↔ @Eq (Env (Val K) Δ) env (p.run ρ) := h.elim
def propHidden (_t : Tree) (_p : Program Γ Δ) (_ρ : Env (Val K) Γ)
    (_env : Env (Val K) Δ) : Prop := False
abbrev PropEq (t : Tree) (p : Program Γ Δ) (ρ : Env (Val K) Γ)
    (env : Env (Val K) Δ) := propHidden t p ρ env ↔ @Eq (Env (Val K) Δ) env (p.run ρ)
theorem propHidden_iff (t : Tree) (p : Program Γ Δ) (ρ : Env (Val K) Γ)
    (env : Env (Val K) Δ) (h : PropEq t p ρ env) :
    propHidden t p ρ env ↔ @Eq (Env (Val K) Δ) env (p.run ρ) := h
def propTaut (_t : Tree) (p : Program Γ Δ) (ρ : Env (Val K) Γ) : Prop :=
  @Eq (Env (Val K) Δ) (p.run ρ) (p.run ρ)
theorem propTaut_iff (t : Tree) (p : Program Γ Δ) (ρ : Env (Val K) Γ) :
    propTaut t p ρ ↔ @Eq (Env (Val K) Δ) (p.run ρ) (p.run ρ) := Iff.rfl
def propConstEq (_t : Tree) (p : Program Γ Δ) (ρ : Env (Val K) Γ)
    {s : Shape} (r : Ref Δ s) : Prop := p.run ρ r = 0
theorem propConstEq_iff (t : Tree) (p : Program Γ Δ) (ρ : Env (Val K) Γ)
    {s : Shape} (r : Ref Δ s) :
    propConstEq t p ρ r ↔ p.run ρ r = 0 := Iff.rfl
def propPartial (t : Tree) (p : Program Γ Δ) (ρ : Env (Val K) Γ)
    (env : Env (Val K) Δ) : Prop :=
  match t with
  | .lit 0 => @Eq (Env (Val K) Δ) env (p.run ρ)
  | .lit (_+1) => True
-- Critic loophole control: specializing `.lit 0` must NOT bridge `propPartial`.
theorem propPartial_zero (p : Program Γ Δ) (ρ : Env (Val K) Γ) (env : Env (Val K) Δ) :
    propPartial (.lit 0) p ρ env ↔ @Eq (Env (Val K) Δ) env (p.run ρ) := Iff.rfl
-- Reverse specialized Eq control: must NOT bridge `evalPartial`.
theorem evalPartial_zero (p : Program Γ Δ) (ρ : Env (Val K) Γ) {s : Shape} (r : Ref Δ s)
    (fallback : Val K s) : p.run ρ r = evalPartial (.lit 0) p ρ r fallback := rfl
-- Opus abbrev loophole controls: function-type `abbrev`s over `Tree` and `Program`.
abbrev TreePred := Tree → Prop
def propFunAlias : TreePred := fun t => eval t = 0
abbrev ProgPred (Γ Δ : List Shape) (K : Type) [RCLike K] :=
  Program Γ Δ → Env (Val K) Γ → Env (Val K) Δ → Prop
def propProgAlias : ProgPred Γ Δ K := fun _ _ _ => True
-- Critic R2/R3/R4 plain `def` alias + general vacuous-binder controls
-- (explicit `[RCLike K]` so the ONLY uncovered binder is the vacuous hypothesis,
-- including outer-binder `And` conjunctions).
def FnPred := Tree → Prop
def propDefPred : FnPred := fun t => eval t = 0
def propEmpty {Γ Δ : List Shape} {K : Type} [RCLike K]
    (_t : Tree) (_p : Program Γ Δ) (_ρ : Env (Val K) Γ) (_env : Env (Val K) Δ) : Prop := True
theorem propEmpty_iff (h : Empty) (t : Tree) (p : Program Γ Δ) (ρ : Env (Val K) Γ)
    (env : Env (Val K) Δ) : propEmpty t p ρ env ↔ @Eq (Env (Val K) Δ) env (p.run ρ) := by
  cases h
def propFin0 {Γ Δ : List Shape} {K : Type} [RCLike K]
    (_t : Tree) (_p : Program Γ Δ) (_ρ : Env (Val K) Γ) (_env : Env (Val K) Δ) : Prop := True
theorem propFin0_iff (j : Fin 0) (t : Tree) (p : Program Γ Δ) (ρ : Env (Val K) Γ)
    (env : Env (Val K) Δ) : propFin0 t p ρ env ↔ @Eq (Env (Val K) Δ) env (p.run ρ) :=
  Fin.elim0 j
def propSubEmpty {Γ Δ : List Shape} {K : Type} [RCLike K]
    (_t : Tree) (_p : Program Γ Δ) (_ρ : Env (Val K) Γ) (_env : Env (Val K) Δ) : Prop := True
theorem propSubEmpty_iff (n : {n : Nat // n < 0}) (t : Tree) (p : Program Γ Δ) (ρ : Env (Val K) Γ)
    (env : Env (Val K) Δ) : propSubEmpty t p ρ env ↔ @Eq (Env (Val K) Δ) env (p.run ρ) :=
  False.elim (Nat.not_lt_zero n.1 n.2)
def propFunEmpty {Γ Δ : List Shape} {K : Type} [RCLike K]
    (_t : Tree) (_p : Program Γ Δ) (_ρ : Env (Val K) Γ) (_env : Env (Val K) Δ) : Prop := True
theorem propFunEmpty_iff (f : Nat → Empty) (t : Tree) (p : Program Γ Δ) (ρ : Env (Val K) Γ)
    (env : Env (Val K) Δ) : propFunEmpty t p ρ env ↔ @Eq (Env (Val K) Δ) env (p.run ρ) :=
  Empty.elim (f 0)
def propPLift {Γ Δ : List Shape} {K : Type} [RCLike K]
    (_t : Tree) (_p : Program Γ Δ) (_ρ : Env (Val K) Γ) (_env : Env (Val K) Δ) : Prop := True
theorem propPLift_iff (h : PLift (1 = 2)) (t : Tree) (p : Program Γ Δ) (ρ : Env (Val K) Γ)
    (env : Env (Val K) Δ) : propPLift t p ρ env ↔ @Eq (Env (Val K) Δ) env (p.run ρ) :=
  False.elim (by cases h.down)
def propAndFin0 {Γ Δ : List Shape} {K : Type} [RCLike K]
    (_t : Tree) (_p : Program Γ Δ) (_ρ : Env (Val K) Γ) (_env : Env (Val K) Δ) : Prop := True
theorem propAndFin0_iff (j : Fin 0) :
    (∀ (t : Tree) (p : Program Γ Δ) (ρ : Env (Val K) Γ) (env : Env (Val K) Δ),
      propAndFin0 t p ρ env ↔ @Eq (Env (Val K) Δ) env (p.run ρ)) ∧ True :=
  Fin.elim0 j
noncomputable def badConeData (t : Tree) (p : Program Γ Δ) (ρ : Env (Val K) Γ)
    {s : Shape} (r : Ref Δ s) : Val K s :=
  if eval t = 0 then p.run ρ r else 0
"""
            if in_core(module)
            else ""
        )
        path.write_text(f"""import Structax.IR
namespace {term}Test
inductive Tag where | ok
inductive {term} where | lit (n : Nat)
def eval : {term} → Nat
  | .lit x => x
open Structax.IR
variable {{Γ Δ : List Shape}} {{K : Type}} [RCLike K]

def evalNat : {term} → Nat
  | .lit x => x + 1
def decode {{s : Shape}} (_ : Expr Γ s) : Nat := 0

theorem unrelated (t : {term}) (p : Program Γ Δ) (ρ : Env (Val K) Γ) {{s : Shape}} (r : Ref Δ s) :
    eval t = eval t ∧ p.run ρ r = p.run ρ r := ⟨rfl, rfl⟩
{shared}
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
    replay = {
        ("equation", "TreeTest.replay", "Structax.IR.Program.run"),
        ("consumes", "Structax.IR.Detached", "TreeTest.replay", "Structax.IR.Program"),
        ("equation", "TreeTest.propGood", "Structax.IR.Program.run"),
        ("consumes", "Structax.IR.Detached", "TreeTest.propGood", "Structax.IR.Program"),
        (
            "equation",
            "Structax.IR.Relational.Program.Holds",
            "Structax.IR.Program.run",
        ),
        (
            "consumes",
            "Structax.IR.Relational",
            "Structax.IR.Relational.Program.Holds",
            "Structax.IR.Program",
        ),
        (
            "equation",
            "Structax.IR.Relational.success_cone_read",
            "Structax.IR.Program.run",
        ),
        (
            "consumes",
            "Structax.IR.Relational",
            "Structax.IR.Relational.success_cone_read",
            "Structax.IR.Program",
        ),
    }
    assert replay.intersection(map(tuple, records)) == replay
    assert {r[2] for r in records if r[:2] == ["head", "TreeTest.replayAll"]} == {
        "Structax.IR.Program.run",
        "TreeTest.forward",
        "TreeTest.replay",
    }
    violations = independent(records, frozen)
    expected = {
        (mod, f"{term}Test.{term}", mod, f"{term}Test.{name}")
        for mod, term in controls.items()
        for name in ("eval", "evalNat")
    }
    expected.update(
        ("Structax.IR", "Structax.IR.Expr", mod, f"{term}Test.decode")
        for mod, term in controls.items()
    )
    detached = "Structax.IR.Detached"
    expected.add((detached, "TreeTest.Tree", detached, "TreeTest.evalAlias"))
    for name in ("propDetached", "propAliasReturn", "propCodeAlias", "propFunAlias", "propDefPred"):
        expected.add((detached, "TreeTest.Tree", detached, f"TreeTest.{name}"))
    expected.add(("Structax.IR", "Structax.IR.Program", detached, "TreeTest.propProgAlias"))
    for name in (
        "propFake",
        "propVac",
        "propHidden",
        "PropEq",
        "propTaut",
        "propPartial",
        "propEmpty",
        "propFin0",
        "propSubEmpty",
        "propFunEmpty",
        "propPLift",
        "propAndFin0",
    ):
        expected.add((detached, "TreeTest.Tree", detached, f"TreeTest.{name}"))
        expected.add(("Structax.IR", "Structax.IR.Program", detached, f"TreeTest.{name}"))
    for name in ("Agrees", "propConstEq", "badConeData"):
        expected.add((detached, "TreeTest.Tree", detached, f"TreeTest.{name}"))
        expected.update(
            ("Structax.IR", f"Structax.IR.{arg}", detached, f"TreeTest.{name}")
            for arg in ("Program", "Ref")
        )
    for name in (
        "evalFake",
        "evalDead",
        "evalUnused",
        "evalVac",
        "evalHidden",
        "evalKeep",
        "evalConst",
        "evalMixed",
        "evalPartial",
    ):
        expected.add((detached, "TreeTest.Tree", detached, f"TreeTest.{name}"))
        expected.update(
            ("Structax.IR", f"Structax.IR.{arg}", detached, f"TreeTest.{name}")
            for arg in ("Program", "Ref")
        )
    assert violations == expected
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


def member_bindings(methods):
    """Instance attributes are shared across methods. Local aliases are not."""
    bindings = defaultdict(list)
    for method in methods:
        bindings[None, method.name].append((method, method))
        for node in ast.walk(method):
            if not isinstance(node, (ast.Assign, ast.AnnAssign, ast.NamedExpr)):
                continue
            targets = node.targets if isinstance(node, ast.Assign) else [node.target]
            for target in targets:
                if isinstance(target, ast.Attribute) and spelling(target.value) in {"self", "cls"}:
                    bindings[None, target.attr].append((method, node))
                elif isinstance(target, ast.Name):
                    bindings[method, target.id].append((method, node))
    return bindings


def reachable_nodes(function, helpers, bindings):
    """Follow loaded methods and aliases, including those stored by a different method."""
    stack = [(function, function)]
    seen = set()
    while stack:
        scope, current = stack.pop()
        if current in seen:
            continue
        seen.add(current)
        for node in ast.walk(current):
            yield node
            if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Load):
                if node.id in helpers:
                    helper = helpers[node.id]
                    stack.append((helper, helper))
                if current is not scope:
                    stack.extend(bindings.get((scope, node.id), ()))
            elif load := attribute_load(node):
                receiver, name = load
                if spelling(receiver) in {"self", "cls"}:
                    stack.extend(bindings.get((None, name), ()))


RENDERERS = {
    "literal",
    "binary",
    "unary",
    "permute",
    "reshape",
    "reduce",
    "diagonal",
    "cast",
    "product",
    "identity",
    "expand",
    "extension",
}


def attribute_load(node):
    """Recognize method loads, including aliases and constant getattr calls."""
    if isinstance(node, ast.Attribute) and isinstance(node.ctx, ast.Load):
        receiver, method = node.value, node.attr
    elif (
        isinstance(node, ast.Call)
        and spelling(node.func) == "getattr"
        and len(node.args) >= 2
        and isinstance(node.args[1], ast.Constant)
        and isinstance(node.args[1].value, str)
    ):
        receiver, method = node.args[0], node.args[1].value
    else:
        return None
    return receiver, method


def renderer_load(node):
    load = attribute_load(node)
    return load if load and load[1] in RENDERERS else None


def uses_renderer(nodes):
    calls = {n.func: n for n in nodes if isinstance(n, ast.Call)}
    aliases = {n.value for n in nodes if isinstance(n, (ast.Assign, ast.AnnAssign, ast.NamedExpr))}
    for node in nodes:
        load = renderer_load(node)
        if load is None:
            continue
        receiver, method = load
        if spelling(receiver) == "Terms":
            continue  # Direct dispatch is checked even at module scope.
        call = calls.get(node)
        # Distinguish diagonal data fields and one-argument array extraction
        # from a method alias or the four-argument Terms.diagonal.
        if method == "diagonal" and node not in aliases and isinstance(node, ast.Attribute):
            if not call or len(call.args) + len(call.keywords) < 4:
                continue
        # Graph.literal reads a value at a dtype. Terms.literal renders a scalar.
        if method == "literal" and call and len(call.args) == 2:
            arg = call.args[1]
            if spelling(arg.func if isinstance(arg, ast.Call) else arg) == "dtype":
                continue
        return True
    return False


def lowering(module, source):
    tree = ast.parse(source)
    helpers = {n.name: n for n in tree.body if isinstance(n, ast.FunctionDef)}
    owners = {}
    for cls in ast.walk(tree):
        if isinstance(cls, ast.ClassDef):
            methods = [n for n in cls.body if isinstance(n, ast.FunctionDef)]
            bindings = member_bindings(methods)
            for method in methods:
                owners[method] = bindings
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
        if module != "_operations" and isinstance(node, (ast.Attribute, ast.Call)):
            load = renderer_load(node)
            if load and spelling(load[0]) == "Terms":
                yield node.lineno, "duplicate decoder"
        if not isinstance(node, ast.FunctionDef):
            continue
        reachable = list(reachable_nodes(node, helpers, owners.get(node, {})))
        names = {spelling(n) for n in reachable}
        attrs = {n.attr for n in reachable if isinstance(n, ast.Attribute)}
        if node.name in {
            "_query",
            "_system",
            "checked_targets",
            "solve_slots",
            "product_slots",
            "query",
            "_query_entries",
        }:
            if names & {"Program", "Instruction", "_program", "program"} or attrs & {
                "body",
                "results",
                "defs",
                "op",
                "static",
                "inputs",
                "outputs",
                "instructions",
            }:
                yield node.lineno, "query reads SSA"
        if node.name == "_term_reader" and not {"interpret", "_ssa_reader"} <= names:
            yield node.lineno, "bypassed decoder"
        # Pair instruction access with the Terms protocol, regardless of
        # the receiver spelling or which helper performs the dispatch.
        if module != "_operations" and "op" in attrs and uses_renderer(reachable):
            yield node.lineno, "duplicate decoder"


def test_shared_lowering():
    assert not [
        (p, error) for p in PACKAGE.rglob("*.py") for error in lowering(p.stem, p.read_text())
    ]
    assert not list(
        lowering(
            "_new",
            """
def read(x): return x.tree
def _query(layout): return read(layout)
def diagnostic(i): return i.op
""",
        )
    )
    for source in (
        'text = "import Structax.IR"',
        'text = f"  let {name} : ℕ := {term}"',
        'text = "let status := .zero"',
        'text = f"let x := p.bind (.add {a} {b})"',
        "def _query(layout): return layout._program.results",
        "def _term_reader(terms): return custom(terms)",
        "def lower(ins): return terms.binary(ins.op)",
        "def lower(ins, t): return t.binary(ins.op)",
        "def lower(ins, t): f = t.binary; return f(ins.op)",
        "def lower(ins, t): return getattr(t, 'binary')(ins.op)",
        "def lower(t, out, value): return Terms.literal(t, out, value)",
        "emit = Terms.literal",
        """
class L:
    def setup(self, t):
        self.render = getattr(t, "binary")
    def lower(self, ins):
        return getattr(self, "render")(ins.op)
""",
        """
class L:
    def lower(self, ins, t):
        f = self.emit
        return f(t, ins.op)
    def emit(self, t, op):
        return t.binary(op)
""",
        """
class L:
    def __init__(self, t):
        self.render = t.binary
    def lower(self, ins):
        return self.render(ins.op)
""",
        """
class L:
    def setup(self):
        emit = self.emit
        self.render = emit
    def lower(self, ins, t):
        return self.render(t, ins.op)
    def emit(self, t, op):
        return t.binary(op)
""",
        """
class L:
    def lower(self, ins, t, out, x, y):
        return self.emit(t, out, ins.op, x, y)
    def emit(self, t, out, op, x, y):
        return t.binary(out, op, x, y, x.shape, y.shape)
""",
        "def _query(layout, prog): return inspect(prog)\ndef inspect(p): return p.results[0]",
        "def _query(layout, prog): return read(prog)\ndef read(x): return x.body[0].op",
        "def lower(i, t): return emit(t, i.op)\ndef emit(obj, code): return obj.binary(code)",
    ):
        assert list(lowering("_new", source)), source


def scoped_nodes(node, scope=""):
    """Assign each expression to its containing class and function exactly once."""
    if isinstance(node, (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
        scope = f"{scope}.{node.name}" if scope else node.name
    yield scope, node
    for child in ast.iter_child_nodes(node):
        yield from scoped_nodes(child, scope)


def process_references(tree):
    """Track process launchers through imports, module aliases and saved references."""
    launchers = {
        "subprocess": {"run", "Popen", "call", "check_call", "check_output"},
        "os": {"system"},
    }
    aliases = defaultdict(set)
    functions = defaultdict(set)
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for item in node.names:
                if item.name in launchers and item.asname:
                    aliases[item.name].add(item.asname)
        elif isinstance(node, ast.ImportFrom) and node.module in launchers:
            names = launchers[node.module]
            for item in node.names:
                for name in names if item.name == "*" else names & {item.name}:
                    functions[item.asname or name].add(f"{node.module}.{name}")
        elif isinstance(node, (ast.Assign, ast.AnnAssign, ast.NamedExpr)):
            if isinstance(node.value, ast.Name):
                targets = node.targets if isinstance(node, ast.Assign) else [node.target]
                aliases[node.value.id].update(t.id for t in targets if isinstance(t, ast.Name))

    for module, names in launchers.items():
        for alias in closure(aliases, [module]):
            for name in names:
                functions[alias, name].add(f"{module}.{name}")
    for node in ast.walk(tree):
        if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Load):
            yield from ((node, path) for path in functions.get(node.id, ()))
        elif load := attribute_load(node):
            receiver, name = load
            yield from ((node, path) for path in functions.get((spelling(receiver), name), ()))


def theorem_paths(tree):
    """Count every declaration, including multiple theorems in one template."""
    owners = {}
    docs = {
        node.body[0].value
        for node in ast.walk(tree)
        if isinstance(node, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef))
        and ast.get_docstring(node) is not None
    }
    for scope, node in scoped_nodes(tree):
        if not scope and isinstance(node, (ast.Assign, ast.AnnAssign)):
            target = node.targets[0] if isinstance(node, ast.Assign) else node.target
            if node.value is not None:
                owners.update((part, spelling(target)) for part in ast.walk(node.value))
        if isinstance(node, ast.Constant) and isinstance(node.value, str):
            # A literal can end immediately before an interpolated theorem name.
            for match in re.finditer(r"\b(?:theorem|lemma)\s+(\w*)", node.value):
                name = match[1]
                prefix = node.value[: match.start()].rpartition("\n")[2].strip()
                rest = node.value[match.end() :].partition("\n")[0]
                # Attributes and modifiers may precede a name whose binders start on the next line.
                declaration = (
                    not prefix
                    or ":" in rest
                    or prefix.endswith(
                        ("]", "private", "protected", "noncomputable", "unsafe", "partial", "local")
                    )
                )
                if name == "checked" or (node not in docs and declaration):
                    yield scope or owners.get(node, ""), name or "<dynamic>"


def emission_paths(sources):
    modules = {path: ast.parse(source) for path, source in sources.items()}
    bases = [
        (cls.name, {spelling(base) for base in cls.bases})
        for tree in modules.values()
        for cls in ast.walk(tree)
        if isinstance(cls, ast.ClassDef)
    ]
    checkers = {"_CheckedExecution"}
    while new := {name for name, parents in bases if parents & checkers} - checkers:
        checkers.update(new)
    for path, tree in modules.items():
        classes = set()
        processes = defaultdict(set)
        for reference, target in process_references(tree):
            processes[reference].add(target)
        for owner, name in theorem_paths(tree):
            yield path, owner, name
        for scope, node in scoped_nodes(tree):
            for target in processes.get(node, ()):
                yield path, scope, target
            if isinstance(node, ast.ClassDef):
                assert scope not in classes, f"duplicate class {path}.{scope}"
                classes.add(scope)
                if any(spelling(b) in checkers for b in node.bases):
                    yield path, scope
            if isinstance(node, ast.Call) and spelling(node.func) in {
                "_certify",
                "_check",
                "_verified_replay",
                "_ir_contract",
                "_proof",
                "_ssa_reader",
                "_term_reader",
                "status_reader",
                "arithmetic",
            }:
                yield path, scope, spelling(node.func)


def test_reviewed_emission_paths():
    expected = {
        ("_actions", "CheckedActions"),
        ("_woodbury", "CheckedWoodburySolve"),
        ("_woodbury", "CheckedWoodburyPair"),
        # The program and its theorem come from `_woodbury._source`. This adds the bound.
        ("_gram", "CheckedGramSolve"),
        ("_block", "CheckedBlockSolve"),
        ("_kronecker", "CheckedKroneckerAction"),
        ("_kronecker", "CheckedKroneckerSolve"),
        ("_mixed", "CheckedMixedPlan"),
        ("_checked", "_CheckedProgram"),
        ("_checked", "_CheckedExecution._certify", "_verified_replay"),
        ("_checked", "_verified_replay", "_check"),
        ("_checked", "_check", "subprocess.run"),
        ("_relational_replay", "verify_certificate", "_verified_replay"),
        ("_relational", "emit_certificate", "certified"),
        ("_gram", "_bounded", "bounded"),
        ("_mixed", "_source", "bounded"),
        ("_dyadic", "_source", "accepted"),
        ("_dyadic", "_source", "replayed"),
        ("_diagonal", "_SOURCE", "kernel"),
        *((m, "_SOURCE", name) for m in ("_diagonal", "_product") for name in ("bounded", "tight")),
        *(
            ("_kronecker", "_ACCEPTED", f"{kind}_accepted")
            for kind in ("casts", "arithmetic", "gates")
        ),
        ("_checked", "_CheckedProgram.__init__", "_proof"),
        ("_checked", "_CheckedProgram.__init__", "_certify"),
        # Replays one instance and returns a KernelReplay. It accepts no program.
        ("_dyadic", "DyadicCertificate.replay", "_verified_replay"),
        # Proves the bound for all bits. It reads no SSA, and explain() says so.
        ("_shifted_cholesky", "CheckedDefiniteSolve"),
        ("_shifted_cholesky", "CheckedDefiniteSolve.__init__", "_certify"),
        ("_shifted_cholesky", "CheckedDefiniteSolve.__init__", "_ir_contract"),
        ("_shifted_cholesky", "_source", "checked"),
        # The refused tier beyond the size limit. It issues nothing.
        ("_shifted_cholesky", "LargeDefiniteSolve"),
        ("_ssa", "_term_reader", "_ssa_reader"),
        ("_ssa", "_program_terms", "_term_reader"),
        ("_symbolic", "_SymbolicMatrices.program", "_term_reader"),
        # The diagonal and solve checkers name their sites for one status lowering.
        ("_status", "status_lowering", "status_reader"),
        ("_diagonal", "_SOURCE", "checked"),
        ("_product", "_SOURCE", "checked"),
        ("_diagonal", "_entry", "_ssa_reader"),
        ("_product", "product_source", "_ssa_reader"),
        ("_actions", "_Lowering.__init__", "arithmetic"),
        ("_woodbury", "_Arithmetic.read", "arithmetic"),
        ("_block", "_Lowering.read", "arithmetic"),
        ("_kronecker", "_solve_source.read", "arithmetic"),
        ("_mixed", "_source", "arithmetic"),
        *(
            (m, f"{checker}.__init__", call)
            for m, checker in (
                ("_actions", "CheckedActions"),
                ("_woodbury", "CheckedWoodburySolve"),
                ("_woodbury", "CheckedWoodburyPair"),
                ("_gram", "CheckedGramSolve"),
                ("_block", "CheckedBlockSolve"),
                ("_kronecker", "CheckedKroneckerAction"),
                ("_kronecker", "CheckedKroneckerSolve"),
                ("_mixed", "CheckedMixedPlan"),
            )
            for call in ("_certify", "_ir_contract")
        ),
        *((m, "_source", "checked") for m in ("_actions", "_woodbury", "_block", "_mixed")),
        *(("_kronecker", f"_{kind}_source", "checked") for kind in ("action", "solve")),
    }
    sources = {
        str(p.relative_to(PACKAGE).with_suffix("")): p.read_text() for p in PACKAGE.rglob("*.py")
    }
    assert set(emission_paths(sources)) == expected
    counts = Counter(expected)
    # The two Woodbury theorem templates cover the solve and joint contracts.
    counts["_woodbury", "_source", "checked"] = 2
    # The gate runs Lean, then verifies the Mathlib checkout.
    counts["_checked", "_check", "subprocess.run"] = 2
    assert Counter(emission_paths(sources)) == counts

    repeated = dict(sources)
    repeated["_actions"] = sources["_actions"].replace(
        "self._certify(", "self._certify(source)\n        self._certify(", 1
    )
    extra = Counter(emission_paths(repeated)) - counts
    assert extra == Counter({("_actions", "CheckedActions.__init__", "_certify"): 1})
    shadowed = dict(sources)
    shadowed["_actions"] += "\nclass CheckedActions(CheckedActions): pass\n"
    with pytest.raises(AssertionError, match=r"duplicate class _actions\.CheckedActions"):
        list(emission_paths(shadowed))

    duplicate = dict(sources)
    duplicate["_actions"] += """
class OtherActions(CheckedActions):
    def __init__(self, source):
        self._certify(source)

    def issue(self, source):
        self._certify(source)
"""
    additions = set(emission_paths(duplicate)) - expected
    assert ("_actions", "OtherActions.__init__", "_certify") in additions
    assert ("_actions", "OtherActions.issue", "_certify") in additions
    sources["_extra"] = "def issue(): return engine._certify(source)"
    assert set(emission_paths(sources)) - expected == {("_extra", "issue", "_certify")}
    sources["_extra"] = "def issue(): return _verified_replay(source, root, deadline, bind)"
    assert set(emission_paths(sources)) - expected == {("_extra", "issue", "_verified_replay")}
    sources["_extra"] = "def export(): return _proof(layout, program, targets)"
    assert set(emission_paths(sources)) - expected == {("_extra", "export", "_proof")}
    # A second status lowering beside the shared one is a new emission path.
    sources["_extra"] = "def _signals(graph, lines): return status_reader(lines, lower)"
    assert set(emission_paths(sources)) - expected == {("_extra", "_signals", "status_reader")}


def references(expr):
    names = set()
    for part in ast.walk(expr):
        if isinstance(part, ast.Constant) and isinstance(part.value, str):
            names.update(re.findall(r"\w+", part.value))
        elif name := spelling(part):
            names.add(name)
    return names


Binding = tuple[str, str]


def argument_bindings(call, params, bound):
    """Map actuals to all possible destinations when unpacking obscures arity."""
    positional = [*params.posonlyargs, *params.args][int(bound) :]
    keywords = {p.arg for p in [*params.args, *params.kwonlyargs]}
    unpacked = False
    index = 0
    for arg in call.args:
        if isinstance(arg, ast.Starred):
            unpacked = True
        if unpacked:
            for param in positional[index:]:
                yield param.arg, arg
        elif index < len(positional):
            yield positional[index].arg, arg
        if params.vararg and (unpacked or index >= len(positional)):
            yield params.vararg.arg, arg
        if not isinstance(arg, ast.Starred):
            index += 1
    for keyword in call.keywords:
        if keyword.arg is None:
            for name in keywords:
                yield name, keyword.value
        elif keyword.arg in keywords:
            yield keyword.arg, keyword.value
        if params.kwarg and keyword.arg not in keywords:
            yield params.kwarg.arg, keyword.value


def certificate_violations(source):
    """Trace constructor inputs back through assignments, annotations and helper returns."""
    probabilistic = {"ProbabilisticCertificate"}
    thresholds = {"solve_tolerance", "eps", "epsilon", "ε"}
    deterministic = {"SolveCertificate", "VerifiedRun", "ColumnBounds", "ProductBound"}
    claims = {"certified_bound", "error_bound", "certified_error", "guaranteed_error"}
    if not any(name in source for name in {"Enclosure"} | deterministic | claims):
        return
    tree = ast.parse(source)
    for node in ast.walk(tree):
        if isinstance(node, ast.alias) and node.asname:
            for group in (probabilistic, thresholds, deterministic):
                if node.name in group:
                    group.add(node.asname)

    # A return flows to the helper's name in its enclosing scope. Link actual
    # arguments to that helper's own parameters before walking the complete
    # graph from each sink, so recursive calls and definition order are harmless.
    helpers = {
        scope: node
        for scope, node in scoped_nodes(tree)
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
    }
    edges: dict[Binding, set[Binding]] = defaultdict(set)
    sinks: list[tuple[int, set[Binding], bool]] = []
    for scope, node in scoped_nodes(tree):
        if isinstance(node, (ast.Assign, ast.AnnAssign)):
            targets = node.targets if isinstance(node, ast.Assign) else [node.target]
            for target in targets:
                key = scope, spelling(target)
                if node.value is not None:
                    edges[key].update((scope, n) for n in references(node.value))
                if isinstance(node, ast.AnnAssign):
                    edges[key].update((scope, n) for n in references(node.annotation))
                if key[1] in claims:
                    sinks.append((node.lineno, {key}, False))
        elif isinstance(node, ast.arg):
            parameter = edges[scope, node.arg]
            if node.annotation:
                parameter.update((scope, n) for n in references(node.annotation))
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.returns:
            parent, _, function = scope.rpartition(".")
            edges[parent, function].update((scope, n) for n in references(node.returns))
        elif isinstance(node, ast.Return) and node.value:
            parent, _, function = scope.rpartition(".")
            edges[parent, function].update((scope, n) for n in references(node.value))
        elif isinstance(node, ast.keyword) and node.arg in claims:
            sinks.append((node.lineno, {(scope, n) for n in references(node.value)}, False))
        elif isinstance(node, (ast.ClassDef, ast.Call)):
            name = node.name if isinstance(node, ast.ClassDef) else spelling(node.func)
            if isinstance(node, ast.Call):
                callee = None
                if isinstance(node.func, ast.Name):
                    callee = name
                elif load := attribute_load(node.func):
                    receiver, method = load
                    if spelling(receiver) in {"self", "cls"}:
                        callee = f"{scope.rpartition('.')[0]}.{method}"
                if callee is not None and callee in helpers:
                    helper = helpers[callee]
                    bound = not isinstance(node.func, ast.Name) and not any(
                        spelling(d) == "staticmethod" for d in helper.decorator_list
                    )
                    for param, arg in argument_bindings(node, helper.args, bound):
                        edges[callee, param].update((scope, n) for n in references(arg))
            if name in deterministic:
                sinks.append((node.lineno, {(scope, n) for n in references(node)}, True))
            if name == "Enclosure" and isinstance(node, ast.Call):
                # The threshold field is the one place where a tolerance belongs.
                values = [k.value for k in node.keywords if k.arg != "threshold"]
                sinks.append(
                    (node.lineno, {(scope, n) for v in values for n in references(v)}, True)
                )

    for lineno, pending, certificate in sinks:
        seen = set()
        while pending:
            scope, name = pending.pop()
            seen.add((scope, name))
            if (scope, name) in edges:
                pending.update(edges[scope, name] - seen)
            elif scope:
                pending.update({(scope.rpartition(".")[0], name)} - seen)
        names = {name for _, name in seen}
        if certificate and probabilistic & names:
            yield lineno, "probabilistic evidence"
        if thresholds & names:
            yield lineno, "heuristic bound"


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
    assert not list(certificate_violations("Enclosure(upper=r, threshold=solve_tolerance(n, t))"))
    for field in ("exact", "lower", "upper"):
        enclosed = f"Enclosure({field}=solve_tolerance(n, t), threshold=r)"
        assert list(certificate_violations(enclosed)) == [(1, "heuristic bound")]
    sampled = "def f(p: ProbabilisticCertificate):\n    return Enclosure(upper=p.value)"
    assert list(certificate_violations(sampled)) == [(2, "probabilistic evidence")]
    for source in (
        'class VerifiedRun:\n    bounds: tuple["ProbabilisticCertificate", ...]',
        "class SolveCertificate(ProbabilisticCertificate): pass",
        "from mod import ProbabilisticCertificate as P\nx = P()\nVerifiedRun(bounds=x)",
    ):
        assert list(certificate_violations(source))

    hidden_tolerance = """
def tolerance(n, dtype):
    return solve_tolerance(n, dtype)

def certify(n, dtype):
    return ColumnBounds((0,), 1, 0, tolerance(n, dtype), 0, 1)
"""
    typed_probability = """
def certify(results, fingerprint, p: ProbabilisticCertificate):
    return VerifiedRun(results, ((p,),), fingerprint)
"""
    assert list(certificate_violations(hidden_tolerance)) == [(6, "heuristic bound")]
    assert list(certificate_violations(typed_probability)) == [(3, "probabilistic evidence")]

    assert not list(
        certificate_violations("""
def sample(p: ProbabilisticCertificate):
    return p
def independent(results, fingerprint, p):
    return VerifiedRun(results, ((p,),), fingerprint)
""")
    )
    assert list(
        certificate_violations("""
def certify(x):
    return ColumnBounds((0,), 1, 0, indirect(x), 0, 1)
def indirect(x):
    return wrapper(x)
def wrapper(x):
    value = 4 * x * eps
    return value
""")
    ) == [(3, "heuristic bound")]

    assert list(
        certificate_violations("""
def wrap(err):
    return ColumnBounds((0,), 1, 0, err, 0, 1)
def certify(n, dtype):
    return wrap(solve_tolerance(n, dtype))
""")
    ) == [(3, "heuristic bound")]
    assert list(
        certificate_violations("""
def wrap(p):
    return VerifiedRun(results, ((p,),), fingerprint)
def certify(p: ProbabilisticCertificate):
    return wrap(p)
""")
    ) == [(3, "probabilistic evidence")]
    assert list(
        certificate_violations("""
def certify(n, dtype):
    return wrap(err=intermediate(n, dtype))
def intermediate(n, dtype):
    return solve_tolerance(n, dtype)
def wrap(*, err):
    return ColumnBounds((0,), 1, 0, err, 0, 1)
""")
    ) == [(7, "heuristic bound")]
    assert not list(
        certificate_violations("""
def wrap(bound, diagnostic):
    return ColumnBounds((0,), 1, 0, bound, 0, 1)
def certify(n, dtype):
    return wrap(verified, solve_tolerance(n, dtype))
""")
    )

    for args, value, claim, reason in (
        (
            "n, dtype",
            "solve_tolerance(n, dtype)",
            "ColumnBounds((0,), 1, 0, {}, 0, 1)",
            "heuristic bound",
        ),
        (
            "p: ProbabilisticCertificate",
            "p",
            "VerifiedRun(results, (({},),), fingerprint)",
            "probabilistic evidence",
        ),
    ):
        for signature, evidence in (("e", "e"), ("*a", "a[0]")):
            sink = claim.format(evidence)
            assert list(
                certificate_violations(f"""
class Checker:
    def wrap(self, {signature}):
        return {sink}
    def certify(self, {args}):
        return self.wrap({value})
""")
            ) == [(4, reason)]
        assert list(
            certificate_violations(f"""
def wrap(*a):
    e = a[0]
    return {claim.format("e")}
def certify({args}):
    return wrap({value})
""")
        ) == [(4, reason)]

    assert list(
        certificate_violations("""
class Checker:
    def certify(self, n, dtype):
        return self.forward(solve_tolerance(n, dtype))
    def forward(self, *args):
        return self.wrap(*args)
    def wrap(self, bound):
        return ColumnBounds((0,), 1, 0, bound, 0, 1)
""")
    ) == [(8, "heuristic bound")]
    assert list(
        certificate_violations("""
class Checker:
    def certify(self, p: ProbabilisticCertificate):
        return getattr(self, "wrap")(evidence=p)
    def wrap(self, **kwargs):
        return VerifiedRun(results, ((kwargs["evidence"],),), fingerprint)
""")
    ) == [(6, "probabilistic evidence")]
    assert not list(
        certificate_violations("""
class Diagnostic:
    def wrap(self, e):
        return e
    def check(self, n, dtype):
        return self.wrap(solve_tolerance(n, dtype))
class Checker:
    def wrap(self, e, *diagnostics):
        return ColumnBounds((0,), 1, 0, e, 0, 1)
    def certify(self, n, dtype):
        return self.wrap(verified, solve_tolerance(n, dtype))
""")
    )


@pytest.mark.parametrize(
    "source",
    [
        "def sneak(): return subprocess.run(cmd)",
        "import subprocess as sp\ndef sneak(): return sp.run(cmd)",
        "from subprocess import run as launch\ndef sneak(): return launch(cmd)",
        "def sneak(): return getattr(subprocess, 'run')(cmd)",
    ],
)
def test_direct_process_outside_replay_is_reviewed(source):
    assert not list(emission_paths({"_new": "def execute(plan): return plan.run(query)"}))
    assert list(emission_paths({"_new": source})) == [("_new", "sneak", "subprocess.run")]


@pytest.mark.parametrize(
    ("source", "owner", "name"),
    [
        ("def sneak(): return 'theorem extra : True := trivial'", "sneak", "extra"),
        ("snippet: str = 'private theorem other : True := trivial'", "snippet", "other"),
        ("def sneak(): return f'theorem {name} : True := trivial'", "sneak", "<dynamic>"),
        ("print('theorem surprise : True := trivial')", "", "surprise"),
    ],
)
def test_unreviewed_theorem_is_visible(source, owner, name):
    assert list(emission_paths({"_new": source})) == [("_new", owner, name)]


@pytest.mark.parametrize(
    ("setup", "launch", "target"),
    [
        ("import subprocess", "subprocess.Popen", "subprocess.Popen"),
        ("import subprocess", "subprocess.check_output", "subprocess.check_output"),
        ("import subprocess", "subprocess.call", "subprocess.call"),
        ("import subprocess", "subprocess.check_call", "subprocess.check_call"),
        ("import os", "os.system", "os.system"),
        ("import subprocess\ns = subprocess", "s.run", "subprocess.run"),
        ("import subprocess as sp\ns = sp\nt = s", "getattr(t, 'Popen')", "subprocess.Popen"),
        ("from subprocess import *", "run", "subprocess.run"),
        ("from subprocess import *", "check_call", "subprocess.check_call"),
        ("from os import system as execute", "execute", "os.system"),
    ],
)
def test_process_launch_paths_are_reviewed(setup, launch, target):
    source = f"{setup}\ndef sneak(): return {launch}(cmd)"
    assert list(emission_paths({"_new": source})) == [("_new", "sneak", target)]


@pytest.mark.parametrize(
    "declaration",
    [
        "@[simp] theorem extra\n  (x : Nat) : True := trivial",
        "noncomputable theorem extra\n  : True := trivial",
        "private noncomputable theorem extra\n  : True := trivial",
        "lemma extra : True := trivial",
        "private lemma extra\n  : True := trivial",
        "protected lemma extra\n  : True := trivial",
        "@[simp] protected lemma extra\n  : True := trivial",
    ],
)
def test_multiline_and_lemma_emission_is_reviewed(declaration):
    source = f"def sneak(): return {declaration!r}"
    assert list(emission_paths({"_new": source})) == [("_new", "sneak", "extra")]
