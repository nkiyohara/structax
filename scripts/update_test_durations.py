"""Refresh the committed duration tables from downloaded CI shard artifacts."""

import argparse
import json
import math
from pathlib import Path

from merge_junit_and_manifests import merge

DURATIONS = Path(__file__).resolve().parents[1] / "tests/test_durations.json"


def junit_key(nodeid):
    # Match pytest's JUnit names without interpreting separators inside parameters.
    path, bracket, params = nodeid.partition("[")
    file, *classes, name = path.split("::")
    module = file.removesuffix(".py").replace("/", ".")
    return ".".join([module, *classes]), name + bracket + params


def durations(reports, version, total):
    nodeids, suite = merge(reports, version, total)
    lookup = {junit_key(nodeid): nodeid for nodeid in nodeids}
    table = {}
    for case in suite:
        key = case.attrib["classname"], case.attrib["name"]
        nodeid = lookup[key]
        seconds = float(case.attrib["time"])
        if nodeid in table or seconds < 0 or not math.isfinite(seconds):
            raise ValueError(f"{version}: invalid or duplicate duration for {nodeid}")
        table[nodeid] = seconds
    if len(table) < 0.95 * len(nodeids):
        raise ValueError(f"{version}: duration coverage below 95%")
    return table


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reports", type=Path, help="artifacts from one successful CI run")
    args = parser.parse_args()
    tables = {v: durations(args.reports, v, n) for v, n in (("3.11", 12), ("3.13", 7))}
    DURATIONS.write_text(json.dumps(tables, indent=2, sort_keys=True) + "\n")
