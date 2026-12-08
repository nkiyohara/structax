"""Render the notebooks: Jupytext sources to Colab notebooks, site pages and figures.

Each `notebooks/<slug>.py` is a notebook in Jupytext's percent format, the one source
for three outputs:

- `notebooks/<slug>.ipynb`, executed, with its printed output and figures, ready to
  open in Google Colab. A first cell installs Structax and the figure helper when
  they are missing.
- `docs/examples/<page>.md`, the same notebook as a page of the site, where `<page>` is
  the slug with hyphens. Its Python blocks run in order in one namespace, as in the
  notebook, and the documentation tests compare what each prints with its `text` block.
- `docs/figures/examples/<figure>-light.svg` and `-dark.svg`, one per colour scheme,
  from each figure the notebook shows.

A source starts with a commented YAML header of `key: value` lines (`title`,
`description`, `category`); a value may be folded over indented lines after `>-`, and
nested blocks such as Jupytext's `jupyter:` are ignored. A `# %% [markdown]` cell is
prose, each line commented. A `# %%` cell is code. A code cell tagged `colab-only`
appears only in the notebook, with Jupytext's commented magics (`# !pip ...`)
restored. A cell tagged `figure` draws with `notebooks/svgplot.py` and calls
`svgplot.show`; it appears on the page as its figures, without its code.

`uv run python scripts/render_notebooks.py` executes every notebook and writes the
outputs. `--check` executes nothing: it checks that each notebook's cells match its
source, that each page is the one its notebook renders to, and that each figure file
is the scheme variant of the figure stored in the notebook. Name notebooks to render
only those. After editing only prose, `--reuse-outputs` rewrites the outputs from the
outputs already stored, without executing.
"""

from __future__ import annotations

import argparse
import contextlib
import io
import json
import os
import re
import sys
from dataclasses import dataclass
from pathlib import Path

# One BLAS thread: on a busy host, threaded dense products can run far slower, and the
# printed output does not depend on it. Set before the notebooks import NumPy.
for _name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_name, "1")

ROOT = Path(__file__).resolve().parents[1]
NOTEBOOKS = ROOT / "notebooks"
PAGES = ROOT / "docs" / "examples"
FIGURES = ROOT / "docs" / "figures" / "examples"
HELPER = "svgplot"
REPOSITORY = "nkiyohara/structax"
BRANCH = "main"

CELL = re.compile(r"^# %%(?P<rest>.*)$")
TAGS = re.compile(r"tags=\[(?P<tags>[^\]]*)\]")
TAB = re.compile(r'tab="([^"]+)"')
CHECK = re.compile(r'check="([^"]+)"')
MAGIC = re.compile(r"^# (?=[!%])")
GENERATED = "<!-- generated-from: notebooks/{slug}.py -->"


@dataclass(frozen=True)
class Cell:
    kind: str  # "markdown" or "code"
    source: str
    tags: tuple[str, ...] = ()
    tab: str | None = None
    check: str | None = None


@dataclass(frozen=True)
class Notebook:
    slug: str
    meta: dict[str, str]
    cells: tuple[Cell, ...]

    @property
    def page(self) -> str:
        return self.slug.replace("_", "-")

    @property
    def title(self) -> str:
        return self.meta["title"]


def sources(names=()) -> list[Path]:
    """The notebook sources, all of them or those named by slug or path."""
    paths = sorted(p for p in NOTEBOOKS.glob("*.py") if p.stem != HELPER)
    if names:
        wanted = {Path(n).stem for n in names}
        paths = [p for p in paths if p.stem in wanted]
        if missing := wanted - {p.stem for p in paths}:
            raise SystemExit(f"no notebook named {', '.join(sorted(missing))}")
    return paths


def parse(path: Path) -> Notebook:
    """The header and cells of a percent-format source."""
    lines = path.read_text(encoding="utf-8").split("\n")
    meta: dict[str, str] = {}
    if lines and lines[0] == "# ---":
        end = lines.index("# ---", 1)
        key = None
        for line in lines[1:end]:
            text = line[2:]
            if text.startswith(" "):
                # A folded continuation of a scalar, or a nested block, which is skipped.
                if key is not None:
                    meta[key] = f"{meta[key]} {text.strip()}".strip()
                continue
            name, _, value = text.partition(":")
            value = value.strip().strip('"')
            key = name.strip() if value in (">-", ">", "|") else None
            meta[name.strip()] = "" if key else value
        meta = {k: v for k, v in meta.items() if v}
        lines = lines[end + 1 :]
    missing = {"title", "description", "category"} - set(meta)
    if missing:
        raise ValueError(f"{path.name}: the header has no {', '.join(sorted(missing))}")
    cells, kind, tags, tab, check_title, body = [], None, (), None, None, []

    def close():
        text = "\n".join(body).strip("\n")
        if kind is not None and text:
            if kind == "markdown":
                text = "\n".join(_uncomment(line, path) for line in text.split("\n"))
            cells.append(Cell(kind, text, tags, tab, check_title))

    for line in lines:
        if match := CELL.match(line):
            close()
            rest = match["rest"]
            kind = "markdown" if "[markdown]" in rest else "code"
            found = TAGS.search(rest)
            tags = tuple(re.findall(r'"([^"]+)"', found["tags"])) if found else ()
            tab_match = TAB.search(rest)
            tab = tab_match[1] if tab_match else None
            check_match = CHECK.search(rest)
            check_title = check_match[1] if check_match else None
            body = []
        elif kind is not None:
            body.append(line)
        elif line.strip():
            raise ValueError(f"{path.name}: text before the first cell: {line!r}")
    close()
    return Notebook(path.stem, meta, tuple(cells))


def _uncomment(line: str, path: Path) -> str:
    if line == "#":
        return ""
    if not line.startswith("# "):
        raise ValueError(f"{path.name}: a Markdown line is not commented: {line!r}")
    return line[2:]


# Execution ----------------------------------------------------------------------------


def execute(notebook: Notebook) -> list[list[dict]]:
    """Run the code cells in one namespace, from the repository root. Each cell's
    outputs, in nbformat's form; Markdown and `colab-only` cells have none."""
    sys.path.insert(0, str(NOTEBOOKS))
    try:
        import svgplot
    finally:
        sys.path.remove(str(NOTEBOOKS))
    base_ns = {"__name__": "__main__"}
    tab_ns: dict[str, dict] = {}
    sys.modules[HELPER] = svgplot
    outputs = []
    with contextlib.chdir(ROOT):
        for index, cell in enumerate(notebook.cells):
            if cell.kind != "code" or "colab-only" in cell.tags:
                outputs.append([])
                continue
            if cell.tab is None:
                if "figure" in cell.tags and tab_ns:
                    ns = {**base_ns, **tab_ns[next(iter(tab_ns))]}
                else:
                    ns = base_ns
            else:
                if cell.tab not in tab_ns:
                    tab_ns[cell.tab] = dict(base_ns)
                ns = tab_ns[cell.tab]
            printed = io.StringIO()
            svgplot.SHOWN.clear()
            with contextlib.redirect_stdout(printed):
                code = compile(cell.source, f"{notebook.slug}.py:cell-{index}", "exec")
                exec(code, ns)
            cell_outputs = []
            if text := printed.getvalue():
                cell_outputs.append(
                    {"name": "stdout", "output_type": "stream", "text": _split(text)}
                )
            for figure in svgplot.SHOWN:
                cell_outputs.append(
                    {
                        "data": {
                            "image/svg+xml": _split(figure.svg()),
                            "text/plain": [f"<Figure {figure.name}>"],
                        },
                        "metadata": {"structax": {"figure": figure.name}},
                        "output_type": "display_data",
                    }
                )
            if "figure" in cell.tags and not svgplot.SHOWN:
                raise ValueError(f"{notebook.slug}: figure cell {index} shows no figure")
            outputs.append(cell_outputs)
    return outputs


def _split(text: str) -> list[str]:
    return text.splitlines(keepends=True)


# The notebook -------------------------------------------------------------------------


def colab_url(notebook: Notebook) -> str:
    return f"https://colab.research.google.com/github/{REPOSITORY}/blob/{BRANCH}/notebooks/{notebook.slug}.ipynb"


def download_url(notebook: Notebook) -> str:
    return (
        f"https://raw.githubusercontent.com/{REPOSITORY}/{BRANCH}/notebooks/{notebook.slug}.ipynb"
    )


SETUP = """\
# Colab and fresh environments: install Structax and fetch the figure helper.
import importlib.util
import pathlib
import subprocess
import sys
import urllib.request

if importlib.util.find_spec("structax") is None:
    subprocess.run(
        [sys.executable, "-m", "pip", "install", "-q", "{package}"],
        check=True,
    )
if importlib.util.find_spec("svgplot") is None and not pathlib.Path("svgplot.py").exists():
    urllib.request.urlretrieve(
        "https://raw.githubusercontent.com/{repository}/{branch}/notebooks/svgplot.py",
        "svgplot.py",
    )"""


def notebook_cells(notebook: Notebook) -> list[tuple[Cell, bool]]:
    """The cells of the `.ipynb`, each with whether it has a counterpart in the source."""
    title = Cell("markdown", f"# {notebook.title}\n\n{notebook.meta['description']}")
    extras = notebook.meta.get("extras", "").strip()
    package = f"structax[{extras}]>=0.2" if extras else "structax>=0.2"
    setup = Cell(
        "code",
        SETUP.format(repository=REPOSITORY, branch=BRANCH, package=package),
        ("colab-only",),
    )
    cells = [(title, False), (setup, False)]
    prev_tab: str | None = None
    for cell in notebook.cells:
        if "colab-only" in cell.tags:
            source = "\n".join(MAGIC.sub("", line) for line in cell.source.split("\n"))
            cell = Cell(cell.kind, source, cell.tags, cell.tab, cell.check)
        if cell.tab is not None and cell.tab != prev_tab:
            cells.append((Cell("markdown", f"### {cell.tab}"), False))
        prev_tab = cell.tab
        cells.append((cell, True))
    return cells


def to_ipynb(notebook: Notebook, outputs: list[list[dict]]) -> str:
    """The `.ipynb` JSON text, in nbformat 4.5, with `outputs` for the source cells."""
    produced = iter(outputs)
    cells, count = [], 0
    for index, (cell, from_source) in enumerate(notebook_cells(notebook)):
        cell_outputs = next(produced) if from_source else []
        entry = {
            "cell_type": cell.kind,
            "id": f"{notebook.page}-{index:02d}",
            "metadata": {"tags": list(cell.tags)} if cell.tags else {},
            "source": _split(cell.source),
        }
        if cell.kind == "code":
            executed = from_source and "colab-only" not in cell.tags
            count += executed
            entry["execution_count"] = count if executed else None
            entry["outputs"] = cell_outputs
        cells.append(entry)
    document = {
        "cells": cells,
        "metadata": {
            "colab": {"name": f"{notebook.slug}.ipynb", "provenance": [], "toc_visible": True},
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python"},
            "structax": {"source": f"notebooks/{notebook.slug}.py", **notebook.meta},
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }
    return json.dumps(document, indent=1, ensure_ascii=False) + "\n"


def stored_outputs(notebook: Notebook, text: str) -> list[list[dict]] | None:
    """The outputs of the source cells in an `.ipynb`, or None if its cells differ."""
    stored = json.loads(text)["cells"]
    expected = notebook_cells(notebook)
    if len(stored) != len(expected):
        return None
    outputs = []
    for entry, (cell, from_source) in zip(stored, expected):
        if entry["cell_type"] != cell.kind or "".join(entry["source"]) != cell.source:
            return None
        if from_source:
            outputs.append(entry.get("outputs", []))
    return outputs


# The page -----------------------------------------------------------------------------


def figure_paths(name: str) -> dict[str, Path]:
    return {scheme: FIGURES / f"{name}-{scheme}.svg" for scheme in ("light", "dark")}


def _indent(block: str, prefix: str) -> str:
    return "\n".join(f"{prefix}{line}" if line else "" for line in block.split("\n"))


def to_markdown(notebook: Notebook, outputs: list[list[dict]]) -> str:
    """The site page: title, links to Colab and the `.ipynb`, prose, code and outputs."""
    parts = [
        GENERATED.format(slug=notebook.slug),
        "",
        f"# {notebook.title}",
        "",
        '<div class="notebook-actions" markdown>',
        "",
        f"[Open in Colab]({colab_url(notebook)}){{ .md-button .md-button--primary "
        f'.notebook-colab target="_blank" rel="noopener" }}',
        f"[Download .ipynb]({download_url(notebook)}){{ .md-button .notebook-download "
        f'download="{notebook.slug}.ipynb" }}',
        "",
        "</div>",
    ]
    current_tab: str | None = None
    for cell, cell_outputs in zip(notebook.cells, outputs):
        if "colab-only" in cell.tags:
            continue
        if cell.tab != current_tab:
            current_tab = cell.tab
            if current_tab is not None:
                parts += ["", f'=== "{current_tab}"']
        prefix = "    " if current_tab is not None else ""
        if cell.kind == "markdown":
            parts += ["", _indent(cell.source, prefix) if prefix else cell.source]
            continue
        inner_parts: list[str] = []
        if "figure" not in cell.tags:
            inner_parts += ["```python", cell.source, "```"]
        text = "".join("".join(o["text"]) for o in cell_outputs if o["output_type"] == "stream")
        if text and "figure" not in cell.tags:
            inner_parts += ["", "```text", text.rstrip("\n"), "```"]
        for output in cell_outputs:
            if output["output_type"] != "display_data":
                continue
            name = output["metadata"]["structax"]["figure"]
            alt = _alt("".join(output["data"]["image/svg+xml"]), name)
            if inner_parts:
                inner_parts.append("")
            inner_parts += [
                f"![{alt}](../figures/examples/{name}-light.svg#only-light)",
                f"![{alt}](../figures/examples/{name}-dark.svg#only-dark)",
            ]
        if not inner_parts:
            continue
        rendered = "\n".join(inner_parts)
        if cell.check is not None:
            rendered = f'??? success "{cell.check}"\n\n{_indent(rendered, "    ")}'
        parts += ["", _indent(rendered, prefix) if prefix else rendered]
    return "\n".join(parts) + "\n"


def _alt(svg: str, name: str) -> str:
    match = re.search(r'aria-label="([^"]*)"', svg)
    label = match[1] if match else name
    return label.replace("&amp;", "&").replace("[", "(").replace("]", ")")


def figures(outputs: list[list[dict]]) -> dict[Path, str]:
    """Each figure file and its text, from the figures stored in the outputs."""
    sys.path.insert(0, str(NOTEBOOKS))
    try:
        from svgplot import themed
    finally:
        sys.path.remove(str(NOTEBOOKS))
    files = {}
    for cell_outputs in outputs:
        for output in cell_outputs:
            if output["output_type"] == "display_data":
                svg = "".join(output["data"]["image/svg+xml"])
                name = output["metadata"]["structax"]["figure"]
                for scheme, path in figure_paths(name).items():
                    files[path] = themed(svg, scheme)
    return files


# Commands -----------------------------------------------------------------------------


def reused_outputs(notebook: Notebook, path: Path) -> list[list[dict]] | None:
    """The outputs stored in the `.ipynb`, aligned with the source's cells, if its code
    cells are unchanged; prose may differ."""
    if not path.exists():
        return None
    stored = json.loads(path.read_text(encoding="utf-8"))["cells"]
    code = [
        ("".join(c["source"]), c.get("outputs", []))
        for c in stored
        if c["cell_type"] == "code" and "colab-only" not in c.get("metadata", {}).get("tags", [])
    ]
    wanted = [c for c in notebook.cells if c.kind == "code" and "colab-only" not in c.tags]
    if [source for source, _ in code] != [c.source for c in wanted]:
        return None
    produced = iter(outputs for _, outputs in code)
    return [
        next(produced) if c.kind == "code" and "colab-only" not in c.tags else []
        for c in notebook.cells
    ]


def render(path: Path, *, reuse: bool = False) -> list[Path]:
    """Execute one notebook and write its `.ipynb`, page and figures. With `reuse`, keep
    the stored outputs instead when no code cell has changed."""
    notebook = parse(path)
    outputs = reused_outputs(notebook, path.with_suffix(".ipynb")) if reuse else None
    if outputs is None:
        outputs = execute(notebook)
    written = {
        path.with_suffix(".ipynb"): to_ipynb(notebook, outputs),
        PAGES / f"{notebook.page}.md": to_markdown(notebook, outputs),
        **figures(outputs),
    }
    FIGURES.mkdir(parents=True, exist_ok=True)
    for target, text in written.items():
        target.write_text(text, encoding="utf-8")
    return list(written)


def check(paths=None) -> list[str]:
    """What is out of date, without executing anything: an empty list if all is current."""
    problems = []
    for path in sources() if paths is None else paths:
        notebook = parse(path)
        ipynb = path.with_suffix(".ipynb")
        page = PAGES / f"{notebook.page}.md"
        if not ipynb.exists():
            problems.append(f"{ipynb.relative_to(ROOT)} is missing")
            continue
        outputs = stored_outputs(notebook, ipynb.read_text(encoding="utf-8"))
        if outputs is None:
            problems.append(f"{ipynb.relative_to(ROOT)} does not match {path.name}")
            continue
        if ipynb.read_text(encoding="utf-8") != to_ipynb(notebook, outputs):
            problems.append(f"{ipynb.relative_to(ROOT)} is not in canonical form")
        expected = to_markdown(notebook, outputs)
        if not page.exists() or page.read_text(encoding="utf-8") != expected:
            problems.append(f"{page.relative_to(ROOT)} does not match {ipynb.name}")
        files = figures(outputs)
        if not files:
            problems.append(f"{path.name} shows no figure")
        for target, text in files.items():
            if not target.exists() or target.read_text(encoding="utf-8") != text:
                problems.append(f"{target.relative_to(ROOT)} does not match {ipynb.name}")
    return problems


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("names", nargs="*", help="notebooks to render, by slug; all if none")
    parser.add_argument("--check", action="store_true", help="check, without executing")
    parser.add_argument(
        "--reuse-outputs",
        action="store_true",
        help="keep the stored outputs of a notebook whose code cells are unchanged",
    )
    args = parser.parse_args(argv)
    paths = sources(args.names)
    if args.check:
        problems = check(paths)
        for problem in problems:
            print(problem)
        if not problems:
            print(f"{len(paths)} notebooks current")
        return 1 if problems else 0
    for path in paths:
        for written in render(path, reuse=args.reuse_outputs):
            print(written.relative_to(ROOT))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
