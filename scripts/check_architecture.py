"""Run the architecture gate or check a proposed edit against review ownership."""

import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def protected(path):
    """The local review list follows the repository's literal CODEOWNERS paths."""
    target = Path(path)
    if not target.is_absolute():
        target = ROOT / target
    target = target.resolve()
    for line in (ROOT / ".github/CODEOWNERS").read_text().splitlines():
        if line.startswith("/"):
            pattern = line.split()[0]
            owner = ROOT / pattern.lstrip("/")
            if target == owner or (pattern.endswith("/") and owner in target.parents):
                return True
    return False


def check_edit(event):
    path = event.get("tool_input", {}).get("file_path")
    if path and protected(path):
        print(f"{path} is listed in CODEOWNERS. Request maintainer review.", file=sys.stderr)
        return 2
    return 0


def check():
    subprocess.run(["uv", "run", "--inexact", "lint-imports"], cwd=ROOT, check=True)
    modules = [
        "layers",
        "no_staging_left",
        "detectors_fire",
        "cold_imports",
        "kernel_tables",
        "library",
        "family_libraries",
        "out_of_tree_extensions",
    ]
    return subprocess.call(
        [
            "uv",
            "run",
            "--inexact",
            "pytest",
            "-q",
            "-n",
            "auto",
            "--maxprocesses=4",
            "--dist=worksteal",
            *(f"tests/architecture/test_{name}.py" for name in modules),
        ],
        cwd=ROOT,
    )


if __name__ == "__main__":
    sys.exit(check_edit(json.load(sys.stdin)) if "--edit" in sys.argv else check())
