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


def parse_suite(suite: str) -> tuple[str, int, int]:
    """Parse a suite, a CI item shard, or a named group's file shard."""
    if ":" not in suite:
        if suite not in ("smoke", *GROUPS, "remaining"):
            raise ValueError(f"unknown suite {suite!r}")
        return suite, 1, 1
    name, shard = suite.split(":", 1)
    if name not in (*GROUPS, "ci") or "/" not in shard:
        raise ValueError(f"invalid shard specification {suite!r}")
    part_text, total_text = shard.split("/", 1)
    part, total = int(part_text), int(total_text)
    if total < 2 or not (1 <= part <= total):
        raise ValueError(f"invalid shard range in {suite!r}")
    return name, part, total


def targets(suite: str) -> tuple[str, ...]:
    name, part, total = parse_suite(suite)
    if name == "smoke":
        return SMOKE
    if name == "ci":
        return ("tests/", "--ignore=tests/architecture/test_docs.py", "--shard", f"{part}/{total}")
    if name == "remaining":
        # The docs job executes all documentation tests, including slow examples.
        return (
            "--ignore=tests/architecture/test_docs.py",
            *(f"--ignore=tests/{folder}" for group in GROUPS.values() for folder in group),
        )
    if total == 1:
        return tuple(f"tests/{folder}" for folder in GROUPS[name])
    files = sorted(
        (path for folder in GROUPS[name] for path in (ROOT / "tests" / folder).rglob("test_*.py")),
        key=lambda path: (-path.stat().st_size, path.relative_to(ROOT).as_posix()),
    )
    selected = tuple(
        str(path.relative_to(ROOT)) for idx, path in enumerate(files) if idx % total == part - 1
    )
    if not selected:
        raise ValueError(f"empty shard {suite!r} (only {len(files)} test files)")
    return selected


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "suite",
        help="smoke, ci:k/n (items), remaining, a group name, or group:k/n (files)",
    )
    parser.add_argument("pytest_args", nargs=argparse.REMAINDER, help="additional pytest options")
    args = parser.parse_args()
    try:
        suite_targets = targets(args.suite)
    except ValueError as exc:
        parser.error(str(exc))
    return subprocess.call(
        [sys.executable, "-m", "pytest", "-q", *suite_targets, *args.pytest_args],
        cwd=ROOT,
    )


if __name__ == "__main__":
    sys.exit(main())
