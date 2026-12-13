"""Compare full-source mypy diagnostics in one environment and publish both reports."""

import argparse
import json
import subprocess
import sys
from collections import Counter
from pathlib import Path


def errors(report):
    """Keep multiplicity and messages. Moving the same line within a file is harmless."""
    return Counter(
        (item["file"], item["code"], item["message"])
        for item in report
        if item["severity"] == "error"
    )


def run_mypy(root, target):
    command = [sys.executable, "-m", "mypy", "--output", "json", "src/structax"]
    if not (root / "src/structax/__init__.py").is_file():
        raise ValueError(f"Missing Structax source in {root}")
    run = subprocess.run(command, cwd=root, stdout=subprocess.PIPE, text=True)
    target.write_text(run.stdout)
    report = [json.loads(line) for line in run.stdout.splitlines()]
    result = errors(report)
    if run.returncode != int(bool(result)):
        raise RuntimeError(f"mypy failed to check {root} (exit {run.returncode})")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", required=True, type=Path)
    parser.add_argument("--reports", required=True, type=Path)
    args = parser.parse_args()
    args.reports.mkdir(parents=True, exist_ok=True)
    before = run_mypy(args.base, args.reports / "before.jsonl")
    after = run_mypy(Path.cwd(), args.reports / "after.jsonl")
    added = after - before
    print(
        f"Full-source mypy reported {after.total()} errors, previously {before.total()}. "
        f"{(before - after).total()} removed, {added.total()} added."
    )
    for (file, code, message), count in sorted(added.items()):
        print(f"{file} [{code}] {message} ({count} added)")
    if added:
        raise SystemExit("New source type errors")


if __name__ == "__main__":
    main()
