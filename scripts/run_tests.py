"""Run a short development check or one disjoint part of the Python CI suite."""

import argparse
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

# Keep related tests on the same runner so they can share JAX executables.
# The complement job covers every remaining domain, including newly added ones.
GROUPS = {
    "rules": ("rules",),
    "operators": ("algebra", "core", "egraph"),
    "structures": ("structures",),
    "functions": ("functions",),
}
SMOKE = (
    "tests/architecture/test_no_staging_left.py",
    "tests/architecture/test_operator_laws.py",
    "tests/core/test_factor.py",
    "tests/core/test_compute_decorator.py::test_cache_under_jit_and_grad",
    "tests/core/test_selection_operator.py::test_selection_reference_preserves_coordinate_identity_and_interval",
    "tests/core/test_serialization.py::test_unsafe_or_unknown_checkpoints_are_refused",
    "tests/planner/test_extension_contracts.py",
    "tests/rules/test_extract.py::test_cost_matches_exhaustive_policies_on_gram_chains_and_ordinary_workloads",
)


def targets(suite):
    if suite == "smoke":
        return SMOKE
    if suite == "remaining":
        # The docs job executes all documentation tests, including slow examples.
        return (
            "--ignore=tests/architecture/test_docs.py",
            *(f"--ignore=tests/{name}" for group in GROUPS.values() for name in group),
        )
    return tuple(f"tests/{name}" for name in GROUPS[suite])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("suite", choices=("smoke", *GROUPS, "remaining"))
    parser.add_argument("pytest_args", nargs=argparse.REMAINDER, help="additional pytest options")
    args = parser.parse_args()
    return subprocess.call(
        [sys.executable, "-m", "pytest", "-q", *targets(args.suite), *args.pytest_args],
        cwd=ROOT,
    )


if __name__ == "__main__":
    sys.exit(main())
