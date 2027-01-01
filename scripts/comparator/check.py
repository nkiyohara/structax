"""Compare real generated obligations to independently built, pinned Lean statements."""

import argparse
import json
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

HERE = Path(__file__).resolve().parent
LEAN = Path("lean").resolve()
REFERENCE = "d950540d936e6d75562e6c4b472128d0f9bde01a"
IR_REFERENCE = "47b119127d66cd9d8339af4f50421c5e3c2737a1"
UPDATE_REFERENCE = "43b30cd2ce09e4bac5f7d467af2f16907b9d6409"
MODULE = "StructaxContracts"
CONFIG = HERE / "comparator.json"
# Lake.Check.primitiveTargets and builtinTargets for the pinned toolchain.
# Lean refuses an incomplete challenge export, even for unrelated primitives.
PRIMITIVES = """
Quot Quot.mk Quot.lift Quot.ind Nat.add Nat.sub Nat.mul Nat.pow Nat.gcd Nat.div Nat.mod
Nat.beq Nat.ble Nat.land Nat.lor Nat.xor Nat.shiftLeft Nat.shiftRight String.ofList
Char.ofNat List eagerReduce Nat String String.mk Char optParam autoParam semiOutParam outParam
""".split()


def reference(project: Path) -> Path:
    """Export the trusted project before judging the candidate in Lake's sandbox."""
    config = json.loads(CONFIG.read_text())
    for name in (
        "lean-toolchain",
        "lake-manifest.json",
        "lakefile.toml",
        "Structax/CheckedProduct.lean",
        "Structax/CheckedSolve.lean",
        "Structax/ErrorBounds/Diagonal.lean",
        "Structax/ErrorBounds/Product.lean",
        "Structax/ErrorBounds/Solve.lean",
    ):
        data = subprocess.check_output(["git", "show", f"{REFERENCE}:lean/{name}"])
        if name in ("lean-toolchain", "lake-manifest.json") and data != (LEAN / name).read_bytes():
            raise ValueError(f"Review the comparison baseline before changing {name}")
        path = project / name
        path.parent.mkdir(exist_ok=True, parents=True)
        path.write_bytes(data)
    # Keep the pre-existing numerical contracts at their original revision.
    (project / "Structax/IR.lean").write_bytes(
        subprocess.check_output(["git", "show", f"{IR_REFERENCE}:lean/Structax/IR.lean"])
    )
    (project / "Structax/IR").mkdir()
    for module in ("Kernel", "Woodbury", "LogDet", "Joint"):
        name = f"Structax/IR/{module}.lean"
        (project / name).write_bytes(
            subprocess.check_output(["git", "show", f"{UPDATE_REFERENCE}:lean/{name}"])
        )
    with (project / "lakefile.toml").open("a") as file:
        file.write(f'\n[[lean_lib]]\nname = "{MODULE}"\n')
    (project / f"{MODULE}.lean").write_bytes((HERE / "Challenge.lean").read_bytes())
    (project / ".lake").mkdir()
    (project / ".lake/packages").symlink_to((LEAN / ".lake/packages").resolve(strict=True))
    subprocess.run(["lake", "--wfail", "build", MODULE], cwd=project, check=True, timeout=900)
    export = project / "reference.ndjson"
    with export.open("wb") as output:
        subprocess.run(
            [
                "lake",
                "env",
                "leanexport",
                MODULE,
                "--",
                *PRIMITIVES,
                *config["theorem_names"],
                *config["permitted_axioms"],
            ],
            cwd=project,
            check=True,
            stdout=output,
            timeout=300,
        )
    return export


def compare(export: Path, source: str, rejection: str | None = None) -> None:
    case = "real plans" if rejection is None else f"negative control ({rejection})"
    print(f"Running Lean Comparator for {case}", flush=True)
    path = LEAN / ".lake/comparator" / f"{MODULE}.lean"
    path.parent.mkdir(exist_ok=True)
    with path.open("x") as file:
        file.write(source)
    try:
        result = subprocess.run(
            ["lake", "comparator", f"--config={CONFIG}", f"--challenge-from-export={export}"],
            cwd=LEAN,
            text=True,
            capture_output=True,
            timeout=900,
        )
    finally:
        path.unlink()
    log = result.stdout + result.stderr
    if rejection is None:
        if (
            result.returncode == 0
            and "Lean default kernel accepts the solution" in log
            and "Your solution is okay!" in log
        ):
            print("Kernel replay accepted all targets.", flush=True)
            return
    elif result.returncode == 1 and f"error: {rejection}" in result.stderr.splitlines():
        print(f"Confirmed rejection: {rejection}", flush=True)
        return
    raise RuntimeError(f"Unexpected Comparator result for {case} (exit {result.returncode})\n{log}")


def reverse_factors(source: str) -> str:
    """Reverse the query and both SSA applications, swapping inputs in the consumer."""
    for original, reversed_order in (
        (
            "(.mul (.input (reg inputs 0)) (.input (reg inputs 1)))",
            "(.mul (.input (reg inputs 1)) (.input (reg inputs 0)))",
        ),
        ("0) 0) x) B) A", "0) 0) x) A) B"),
        ("p0.bind (.mul (reg _ 1) (reg _ 2))", "p0.bind (.mul (reg _ 0) (reg _ 2))"),
        ("p1.bind (.mul (reg _ 1) (reg _ 0))", "p1.bind (.mul (reg _ 2) (reg _ 0))"),
    ):
        if source.count(original) != 1:
            raise ValueError(f"Expected exactly one occurrence of {original}")
        source = source.replace(original, reversed_order)
    return source


def assume_failed_column(source: str) -> str:
    """A proof that needs exact kernel equations even on failure is strictly weaker."""
    premise = "(h : t.code = 0 → Premises query program ρ w j)"
    proof = "Woodbury.sound query program (by decide +kernel) ρ w t j h"
    # Both the generated theorem and the independent consumer require this type.
    if source.count(premise) != 2 or source.count(proof) != 1:
        raise ValueError("Expected the conditional Woodbury kernel premises")
    return source.replace(premise, "(h : Premises query program ρ w j)").replace(
        proof, "Woodbury.sound query program (by decide +kernel) ρ w t j (fun _ => h)"
    )


def assume_failed_logdet(source: str) -> str:
    """Require a valid factorization even when the determinant was rejected."""
    before, marker, body = source.partition("namespace GramPair")
    premise = "(hd : code (.finiteLog :: method.logSites) t.scalar = 0 → FactorSpec"
    proof = "Joint.sound method query program (by decide +kernel) ρ w t hs hd"
    if body.count(premise) != 2 or body.count(proof) != 1:
        raise ValueError("Expected the conditional logdet premises")
    return (
        before
        + marker
        + body.replace(premise, "(hd : FactorSpec").replace(
            proof, "Joint.sound method query program (by decide +kernel) ρ w t hs (fun _ => hd)"
        )
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--candidate", type=Path, help="Lean source from the separate producer job")
    args = parser.parse_args()
    if args.candidate is None:
        source = subprocess.check_output(
            [sys.executable, "-I", HERE / "emit.py"], text=True, timeout=300
        )
    else:
        source = args.candidate.read_text()
    with TemporaryDirectory() as directory:
        export = reference(Path(directory))
        compare(export, source)
        compare(
            export,
            source.replace("theorem symbolic_action ", "theorem symbolic_action (_extra : True) "),
            "Challenge and solution theorem statement do not match: 'Typed.symbolic_action'",
        )
        # Code 1 and code 2 both fail the success equivalence. The definition
        # itself must remain fixed, even though the same Lean proof still works.
        compare(
            export,
            source.replace("then 0 else 2", "then 0 else 1", 1),
            "Const does not match between challenge and target 'Output0.status'",
        )
        compare(
            export,
            source.replace(
                "theorem symbolic_action ",
                "axiom illicit : ∀ p : Prop, p\ntheorem symbolic_action ",
            ).replace(
                "(checked ρ (fun _ _ => true)).2.2.1",
                "illicit _",
            ),
            "Illegal axiom detected: 'Typed.illicit'",
        )
        # Reversing the two distinct factors in *both* languages still gives a
        # valid proof of a different query. The independent reference catches it.
        compare(
            export,
            reverse_factors(source),
            "Const does not match between challenge and target 'Typed.query'",
        )
        compare(
            export,
            assume_failed_column(source),
            "Challenge and solution theorem statement do not match: 'Update.checked'",
        )
        compare(
            export,
            assume_failed_logdet(source),
            "Challenge and solution theorem statement do not match: 'GramPair.checked'",
        )


if __name__ == "__main__":
    main()
