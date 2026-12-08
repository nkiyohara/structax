"""Run the Python blocks of a Markdown file.

Every ```python block runs in a fresh namespace, so a reader can copy it and run it as it
stands. A check is the exception: a block inside a `??? success` admonition, or inside an
HTML `<details>` element, runs after the visible block before it in the same content
tab, and in its namespace. When a ```text block follows a Python block, separated only by
a blank line, the block's standard output must equal that text.

A page generated from a notebook, one that begins with
`<!-- generated-from: notebooks/<slug>.py -->`, runs as the notebook does: all its blocks
in order, in one namespace, as a single test named `<page>-notebook`.

Blocks may be indented inside content tabs (`=== "PyTorch"`) and admonitions. A test id
names the page, the block and its tab, as in `second-order-training-3-pytorch`, so
`pytest -k torch` selects the PyTorch tabs. A block that imports a missing optional
library is skipped, unless `STRUCTAX_DOCS_REQUIRE=all`, which makes that a failure.
"""

import contextlib
import difflib
import io
import os
import re
from dataclasses import dataclass
from importlib.util import find_spec
from pathlib import Path

import jax
import pytest

ROOT = Path(__file__).resolve().parents[2]
GENERATED = "<!-- generated-from: notebooks/"
TAB_LABELS = ("JAX", "Flax NNX", "Flax Linen", "Equinox", "PyTorch", "NumPy / SciPy", "Lineax")

FENCE = re.compile(
    r"^(?P<indent>[ \t]*)```python[ \t]*\n(?P<code>.*?)^(?P=indent)```[ \t]*\n"
    r"(?:[ \t]*\n(?P=indent)```text[ \t]*\n(?P<output>.*?)^(?P=indent)```[ \t]*$)?",
    re.MULTILINE | re.DOTALL,
)
CONTAINER = re.compile(r"^(?P<indent>[ \t]*)(?P<kind>===|\?\?\?\+?|!!!)[ \t]+(?P<rest>.*)$")
IMPORT = re.compile(
    r"^[ \t]*(?:from[ \t]+([\w.]+)[ \t]+import[ \t]+([\w, ]+)|import[ \t]+([\w.]+))", re.M
)
OPTIONAL = ("equinox", "flax", "lineax", "optax", "scipy", "torch")


@dataclass(frozen=True)
class Block:
    """One Python block: its code, padded to keep Markdown line numbers, and its output."""

    code: str
    output: str | None
    tab: str | None
    check: bool


def _dedent(text: str, indent: str) -> str:
    return "\n".join(
        line[len(indent) :] if line.startswith(indent) else line.lstrip()
        for line in text.split("\n")
    )


def _containers(lines: list[str], line: int, indent: int):
    """The tab label and whether a `??? success` encloses the line at `line`."""
    tab, check = None, False
    for previous in reversed(lines[:line]):
        if not previous.strip():
            continue
        width = len(previous) - len(previous.lstrip())
        if width >= indent:
            continue
        indent = width
        match = CONTAINER.match(previous)
        if match and match["kind"] == "===" and tab is None:
            tab = match["rest"].strip().strip('"')
        elif match and match["kind"].startswith("???") and match["rest"].startswith("success"):
            check = True
        if indent == 0:
            break
    return tab, check


def _parse(markdown: str) -> list[Block]:
    lines = markdown.split("\n")
    parsed = []
    for match in FENCE.finditer(markdown):
        indent = match["indent"]
        line = markdown.count("\n", 0, match.start())
        tab, check = _containers(lines, line, len(indent))
        before = markdown[: match.start()]
        check = check or before.count("<details") > before.count("</details>")
        padding = "\n" * markdown.count("\n", 0, match.start("code"))
        output = match["output"]
        parsed.append(
            Block(
                padding + _dedent(match["code"], indent),
                None if output is None else _dedent(output, indent),
                tab,
                check,
            )
        )
    return parsed


def _slug(label: str | None) -> str:
    return "" if label is None else "-" + re.sub(r"\W+", "_", label).strip("_").lower()


def blocks(path: Path):
    """Each visible Python block of `path`, with the checks that follow it, as a pytest
    parameter: a tuple of `(code, output)` segments run in one namespace."""
    text = path.read_text(encoding="utf-8")
    parsed = _parse(text)
    if text.startswith(GENERATED):
        if any(b.tab is not None for b in parsed):
            # Tabbed notebook: untabbed prelude + per-tab shared namespaces;
            # untabbed blocks after tabs follow the primary tab, matching execute().
            prelude: list[tuple[str, str | None]] = []
            by_tab: dict[str, list[tuple[str, str | None]]] = {}
            for b in parsed:
                if b.tab is None:
                    if not by_tab:
                        prelude.append((b.code, b.output))
                    else:
                        by_tab[next(iter(by_tab))].append((b.code, b.output))
                else:
                    by_tab.setdefault(b.tab, list(prelude)).append((b.code, b.output))
            for tab_name, segs in by_tab.items():
                yield pytest.param(path, tuple(segs), id=f"{path.stem}-notebook{_slug(tab_name)}")
            return
        segments = tuple((b.code, b.output) for b in parsed)
        yield pytest.param(path, segments, id=f"{path.stem}-notebook")
        return
    groups: list[tuple[int, Block, list[Block]]] = []
    for index, block in enumerate(parsed, start=1):
        if block.check:
            owner = next((g for g in reversed(groups) if g[1].tab == block.tab), None)
            if owner is None:
                raise ValueError(f"{path.name}: block {index} is a check with no block before it")
            owner[2].append(block)
        else:
            groups.append((index, block, []))
    for index, first, checks in groups:
        segments = tuple((b.code, b.output) for b in (first, *checks))
        yield pytest.param(path, segments, id=f"{path.stem}-{index}{_slug(first.tab)}")


def tab_labels(path: Path) -> list[list[str]]:
    """The labels of each set of content tabs in `path`, in order."""
    sets, current, at = [], [], None
    for line in path.read_text(encoding="utf-8").split("\n"):
        if not line.strip():
            continue
        width = len(line) - len(line.lstrip())
        match = CONTAINER.match(line)
        if match and match["kind"] == "===":
            if at is not None and width != at:
                sets.append(current)
                current = []
            current.append(match["rest"].strip().strip('"'))
            at = width
        elif at is not None and width <= at:
            sets.append(current)
            current, at = [], None
    if current:
        sets.append(current)
    return sets


def requirements(code: str) -> set[str]:
    """The optional libraries that `code` imports, directly or through `structax.interop`."""
    needed = set()
    for package, names, module in IMPORT.findall(code):
        path = (package or module).split(".")
        if path[:2] == ["structax", "interop"]:
            needed.update(path[2:3] or (n.split()[0] for n in names.split(",") if n.strip()))
        else:
            needed.add(path[0])
    return needed & set(OPTIONAL)


def run(path: Path, segments, monkeypatch) -> None:
    """Run one block and its checks from the repository root, comparing what each prints."""
    for module in sorted(set().union(*(requirements(code) for code, _ in segments))):
        if find_spec(module) is None:
            if os.environ.get("STRUCTAX_DOCS_REQUIRE") == "all":
                pytest.fail(f"needs {module}, and STRUCTAX_DOCS_REQUIRE=all")
            pytest.skip(f"needs {module}")
    monkeypatch.chdir(ROOT)
    namespace = {"__name__": "__main__"}
    x64 = jax.config.jax_enable_x64  # Pages enable 64-bit JAX; later tests expect the default.
    try:
        for code, output in segments:
            printed = io.StringIO()
            with contextlib.redirect_stdout(printed):
                exec(compile(code, str(path), "exec"), namespace)
            if output is not None:
                actual = _lines(printed.getvalue())
                expected = _lines(output)
                if actual != expected:
                    diff = "\n".join(
                        difflib.unified_diff(
                            expected, actual, fromfile="expected", tofile="actual", lineterm=""
                        )
                    )
                    pytest.fail(f"stdout mismatch in {path.name}:\n{diff}")
    finally:
        jax.config.update("jax_enable_x64", x64)


def _lines(text: str) -> list[str]:
    return [line.rstrip() for line in text.rstrip("\n").splitlines()]
