"""Compare the architecture ledger against the base commit of a pull request."""

import subprocess
import sys
import tomllib
from pathlib import Path

LEDGER = "tests/architecture/legacy_ledger.toml"


def additions(base, current):
    return sorted(
        (section, key)
        for section, entries in current.items()
        for key, count in entries.items()
        if not isinstance(count, int) or count <= 0 or count > base.get(section, {}).get(key, 0)
    )


def main(base):
    root = Path(__file__).resolve().parents[1]
    # The initial harness has no parent ledger. Only that introduction is exempt.
    existing = subprocess.check_output(["git", "ls-tree", base, "--", LEDGER], cwd=root)
    if not existing:
        return
    previous = subprocess.check_output(["git", "show", f"{base}:{LEDGER}"], cwd=root, text=True)
    for change in additions(tomllib.loads(previous), tomllib.loads((root / LEDGER).read_text())):
        raise SystemExit(f"New or reassigned architecture exception: {change}")


if __name__ == "__main__":
    main(sys.argv[1])
