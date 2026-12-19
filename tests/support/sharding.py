"""Partition the filtered pytest collection and attest to each worker's selection."""

import json
import math
import re
import sys
from bisect import bisect_left
from collections import defaultdict
from itertools import accumulate
from pathlib import Path
from statistics import median
from xml.etree import ElementTree

import pytest

DURATIONS = Path(__file__).resolve().parents[1] / "test_durations.json"


def item_weights(nodeids, tables, minor=sys.version_info.minor):
    """Use the closest measured runtime, preferring the lower minor on ties."""
    version = min(tables, key=lambda v: (abs(int(v.split(".")[1]) - minor), int(v.split(".")[1])))
    table = tables[version]
    by_file = defaultdict(list)
    for nodeid, seconds in table.items():
        by_file[nodeid.partition("::")[0]].append(seconds)
    typical = {file: median(times) for file, times in by_file.items()}
    fallback = median(table.values()) if table else 1.0
    return [
        table.get(nodeid, typical.get(nodeid.partition("::")[0], fallback)) for nodeid in nodeids
    ]


def shard_indices(weights, part, total, groups=None):
    """Return a contiguous, one-based shard as a range of zero-based item indices."""
    size = len(weights)
    if not 1 <= part <= total or not 2 <= total <= size:
        raise pytest.UsageError(f"invalid or empty shard {part}/{total} for {size} items")
    if groups is not None and len(groups) != size:
        raise pytest.UsageError("expected one group per item")
    if any(w < 0 or not math.isfinite(w) for w in weights):
        raise pytest.UsageError("shard weights must be finite and nonnegative")
    # JUnit rounds to milliseconds. A collection of very fast cases can time at zero.
    prefix = list(accumulate(weights if any(weights) else [1] * size, initial=0))
    width = prefix[-1] / total
    boundaries = [i for i in range(1, size) if groups is None or groups[i - 1] != groups[i]]
    start = 0
    for j in range(1, total):
        target = j * width
        # Reserve one item per remaining shard even if one case dominates the run.
        lo, hi = start + 1, size - (total - j)
        right = bisect_left(prefix, target, lo, hi)
        cut = min((right, max(lo, right - 1)), key=lambda i: (abs(prefix[i] - target), i))
        pos = bisect_left(boundaries, right)
        nearby = [
            i
            for i in boundaries[max(0, pos - 1) : pos + 1]
            if lo <= i <= hi and abs(prefix[i] - target) <= width * 0.05
        ]
        if nearby:
            cut = min(nearby, key=lambda i: abs(prefix[i] - target))
        if j == part:
            return range(start, cut)
        start = cut
    return range(start, size)


def pytest_addoption(parser):
    parser.addoption("--shard", metavar="K/N", help="run one duration-weighted item shard")
    parser.addoption(
        "--shard-manifest", type=Path, metavar="PATH", help="record collected and selected IDs"
    )


def pytest_configure(config):
    shard = config.getoption("shard")
    manifest = config.getoption("shard_manifest")
    if shard is None and manifest is None:
        return
    if shard is not None and not re.fullmatch(r"[1-9]\d*/[1-9]\d*", shard):
        raise pytest.UsageError("--shard requires K/N")
    config.pluginmanager.register(Shard(shard, manifest))


class Shard:
    def __init__(self, shard, manifest):
        self.shard = shard
        self.manifest = manifest
        self.workers = set()
        self.collections = {}
        self.reports = {}

    @pytest.hookimpl(trylast=True)
    def pytest_collection_modifyitems(self, session, config, items):
        collected = [item.nodeid for item in items]
        if self.shard:
            part, total = map(int, self.shard.split("/"))
            weights = item_weights(collected, json.loads(DURATIONS.read_text()))
            groups = [
                (item.path, getattr(item, "cls", None), getattr(item, "originalname", item.name))
                for item in items
            ]
            indices = shard_indices(weights, part, total, groups)
            deselected = items[: indices.start] + items[indices.stop :]
            items[:] = items[indices.start : indices.stop]
            config.hook.pytest_deselected(items=deselected)
        report = {"collected": collected, "selected": [item.nodeid for item in items]}
        if hasattr(config, "workerinput"):
            config.workeroutput["shard"] = report
        elif self.manifest:
            self.manifest.write_text(json.dumps(report))

    @pytest.hookimpl(optionalhook=True)
    def pytest_configure_node(self, node):
        self.workers.add(node.gateway.id)

    @pytest.hookimpl(optionalhook=True)
    def pytest_xdist_node_collection_finished(self, node, ids):
        self.collections[node.gateway.id] = list(ids)

    @pytest.hookimpl(optionalhook=True)
    def pytest_testnodedown(self, node, error):
        self.reports[node.gateway.id] = getattr(node, "workeroutput", {}).get("shard")

    def agreed_report(self):
        if self.workers != self.collections.keys() or self.workers != self.reports.keys():
            pytest.exit("missing shard worker report or collection", returncode=1)
        common = None
        for worker, report in self.reports.items():
            if not report or not isinstance(report.get("collected"), list):
                pytest.exit(f"missing shard worker report from {worker}", returncode=1)
            if report.get("selected") != self.collections[worker]:
                pytest.exit(f"shard report differs from xdist collection on {worker}", returncode=1)
            if common is not None and report != common:
                pytest.exit(f"inconsistent shard worker report from {worker}", returncode=1)
            common = report
        return common

    @pytest.hookimpl(wrapper=True)
    def pytest_sessionfinish(self, session):
        yield
        if hasattr(session.config, "workerinput"):
            return
        # DSession suppresses controller collection. Only workers saw the input.
        if self.workers:
            report = self.agreed_report()
            if self.manifest:
                self.manifest.write_text(json.dumps(report))
        if self.shard and (path := session.config.getoption("xmlpath", default=None)):
            _item_junit(path)


def _item_junit(path):
    """Keep item skips. Module import skips have no item and recur in every shard."""
    tree = ElementTree.parse(path)
    for suite in tree.iter("testsuite"):
        skipped = suite.findall("testcase[@classname='']/skipped[@message='collection skipped']/..")
        for case in skipped:
            suite.remove(case)
        for key in ("tests", "skipped"):
            suite.set(key, str(int(suite.get(key)) - len(skipped)))
    tree.write(path, encoding="utf-8", xml_declaration=True)
