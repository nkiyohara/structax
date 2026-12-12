"""Generate or verify the theorem inventory of the pinned Lean build."""

import argparse
import json
import subprocess
from hashlib import sha256
from pathlib import Path

from structax.interop.lean._index import _declared

ROOT = Path(__file__).resolve().parents[1]
LEAN = ROOT / "lean"
INDEX = ROOT / "src/structax/interop/lean/theorem_index.json"


def public_declarations(root):
    contracts = {}
    for source in (root / "Structax.lean", *sorted((root / "Structax").rglob("*.lean"))):
        module = ".".join(source.relative_to(root).with_suffix("").parts)
        for name in _declared(source.read_text(encoding="utf8")):
            if name in contracts:
                raise ValueError(f"Duplicate public theorem {name}")
            contracts[name] = module
    return contracts


def provenance(root):
    manifest = json.loads((root / "lake-manifest.json").read_bytes())
    (mathlib,) = [p for p in manifest["packages"] if p["name"] == "mathlib"]
    sources = [root / n for n in ("lean-toolchain", "lakefile.toml", "lake-manifest.json")]
    sources += [root / "Structax.lean", *sorted((root / "Structax").rglob("*.lean"))]
    digest = sha256()
    for path in sources:
        digest.update(path.relative_to(root).as_posix().encode() + b"\0")
        digest.update(sha256(path.read_bytes()).digest())
    return {
        "toolchain": (root / "lean-toolchain").read_text().strip(),
        "mathlib_revision": mathlib["rev"],
        "source_sha256": digest.hexdigest(),
    }


def inventory(root, declarations):
    contracts = public_declarations(root)
    unresolved = {name for name, owner in contracts.items() if declarations.get(name) != owner}
    if not contracts or unresolved:
        raise ValueError(f"Missing or misplaced public theorems {sorted(unresolved)}")
    return {
        "schema": "structax.lean.theorems",
        "version": 1,
        **provenance(root),
        "theorems": sorted(contracts),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    subprocess.run(["lake", "--wfail", "build"], cwd=LEAN, check=True)
    output = subprocess.check_output(
        ["lake", "env", "lean", str(Path(__file__).resolve().with_suffix(".lean"))],
        cwd=LEAN,
        text=True,
    )
    declarations = dict(line.split("\t") for line in output.splitlines())
    index = inventory(LEAN, declarations)
    data = (json.dumps(index, indent=2, sort_keys=True) + "\n").encode()
    if args.check:
        if INDEX.read_bytes() != data:
            raise SystemExit("Stale theorem index. Run uv run python scripts/theorem_index.py")
    else:
        INDEX.write_bytes(data)
    print(f"{len(index['theorems'])} public theorems checked against Lean")


if __name__ == "__main__":
    main()
