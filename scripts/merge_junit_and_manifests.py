"""Verify a complete partition from one workflow run and combine its JUnit cases."""

import argparse
import json
from collections import Counter
from pathlib import Path
from xml.etree import ElementTree


def junit_key(nodeid):
    # Match pytest's JUnit names without interpreting separators inside parameters.
    path, bracket, params = nodeid.partition("[")
    file, *classes, name = path.split("::")
    module = file.removesuffix(".py").replace("/", ".")
    return ".".join([module, *classes]), name + bracket + params


def merge(reports: Path, version: str, total: int):
    suite = ElementTree.Element("testsuite", name=f"Python {version}")
    collected = None
    selected: Counter[str] = Counter()
    for part in range(1, total + 1):
        suffix = f"{version}-{part}"
        manifest = json.loads((reports / f"manifest-{suffix}/manifest.json").read_text())
        cases = ElementTree.parse(reports / f"junit-{suffix}/results.xml").findall(".//testcase")
        if collected is None:
            collected = manifest["collected"]
        if manifest["collected"] != collected:
            raise ValueError(f"{suffix}: inconsistent collection")
        ids = manifest["selected"]
        if not isinstance(ids, list) or not ids or len(ids) != len(cases):
            raise ValueError(f"{suffix}: empty shard or JUnit count differs from selection")
        unique_ids = set(ids)
        if len(unique_ids) != len(ids):
            raise ValueError(f"{suffix}: duplicate selection within shard")
        if selected.keys() & unique_ids:
            raise ValueError(f"{suffix}: overlapping selections")
        actual = Counter((case.get("classname"), case.get("name")) for case in cases)
        if actual != Counter(map(junit_key, ids)):
            raise ValueError(f"{suffix}: JUnit cases differ from selection")
        selected.update(ids)
        suite.extend(cases)
    if not isinstance(collected, list) or selected != Counter(collected):
        raise ValueError(f"{version}: selections do not cover collection exactly")
    print(f"Python {version}: {len(collected)} items in {total} shards")
    return collected, suite


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reports", type=Path)
    parser.add_argument("version")
    parser.add_argument("total", type=int)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    _, suite = merge(args.reports, args.version, args.total)
    ElementTree.ElementTree(suite).write(args.output, encoding="utf-8", xml_declaration=True)
