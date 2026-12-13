"""Computation graphs for SSA programs, with optional Graphviz image export."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
from collections.abc import Sequence
from dataclasses import dataclass
from functools import cached_property
from html import escape
from itertools import count
from pathlib import Path
from typing import Literal

from ..errors import Unsupported
from .pretty import ProgramPrinter, _unique, _values, program_view, value_labels
from .program import Program, Region

_Format = Literal["mermaid", "dot"]
_Checks = Literal["summary", "full"]
_MERMAID_LIMIT = 200


@dataclass(frozen=True, repr=False)
class Diagram:
    """A drawing of a plan, from `Plan.diagram()` or `ComputeFunction.diagram(...)`.

    It renders itself in notebooks, prints as its `source`, and converts to Mermaid
    and Graphviz DOT text, or, with Graphviz installed, to SVG, PNG and PDF.
    """

    format: _Format
    _mermaid: str
    _dot: str
    _node_count: int

    @property
    def source(self) -> str:
        """The diagram as text, in its `format`."""
        return self.to_mermaid() if self.format == "mermaid" else self.to_dot()

    def __str__(self) -> str:
        return self.source

    def __repr__(self) -> str:
        return f"Diagram(format={self.format!r}, nodes={self._node_count})"

    def to_mermaid(self) -> str:
        """Mermaid source. Very large graphs raise `ValueError`; use DOT for them."""
        if self._node_count > _MERMAID_LIMIT:
            raise ValueError(f'This graph has {self._node_count} nodes. Use format="dot".')
        return self._mermaid

    def to_dot(self) -> str:
        """Graphviz DOT source."""
        return self._dot

    def _graphviz(self, fmt: str) -> bytes:
        if not shutil.which("dot"):
            raise Unsupported("Install Graphviz (dot), or use .to_mermaid() or .to_dot().")
        process = subprocess.run(["dot", f"-T{fmt}"], input=self._dot.encode(), capture_output=True)
        if process.returncode:
            raise RuntimeError(f"Graphviz failed: {process.stderr.decode(errors='replace')}")
        return process.stdout

    def to_svg(self) -> str:
        """SVG rendered by Graphviz, which must be installed."""
        return self._graphviz("svg").decode()

    def to_png(self) -> bytes:
        """PNG rendered by Graphviz, which must be installed."""
        return self._graphviz("png")

    def to_pdf(self) -> bytes:
        """PDF rendered by Graphviz, which must be installed."""
        return self._graphviz("pdf")

    def save(
        self,
        path: str | os.PathLike[str],
        *,
        format: Literal["mermaid", "dot", "svg", "png", "pdf"] | None = None,
    ) -> Path:
        """Write the diagram to `path`, in the format its suffix names.

        Args:
            path: The destination. ``.mmd`` is Mermaid and ``.gv`` is DOT.
            format: ``"mermaid"``, ``"dot"``, ``"svg"``, ``"png"`` or ``"pdf"``, when
                the suffix does not say.

        Returns:
            The path written.
        """
        dest = Path(path)
        suffix = dest.suffix.lower().lstrip(".")
        if format is None and not suffix:
            raise ValueError("Add a file suffix or pass format=...")
        fmt = {"mmd": "mermaid", "gv": "dot"}.get(suffix, suffix) if format is None else format
        if fmt not in {"mermaid", "dot", "svg", "png", "pdf"}:
            raise ValueError(f"Unknown diagram format {fmt!r}")
        data = getattr(self, f"to_{fmt}")()
        if isinstance(data, str):
            dest.write_text(data, encoding="utf-8")
        else:
            dest.write_bytes(data)
        return dest

    @cached_property
    def _notebook_svg(self) -> str:
        return self.to_svg()

    def _repr_svg_(self) -> str | None:
        return self._notebook_svg if shutil.which("dot") else None

    def _repr_html_(self) -> str:
        if svg := self._repr_svg_():
            return svg[svg.index("<svg") :]
        if self._node_count > _MERMAID_LIMIT:
            return f"<pre>{escape(self._dot)}</pre>"
        return f'<pre class="mermaid">{escape(self._mermaid)}</pre>'

    def _repr_mimebundle_(self, include=None, exclude=None):
        formats = {"text/plain", "text/html", "image/svg+xml", "text/vnd.mermaid"}
        if include is not None:
            formats.intersection_update(include)
        formats.difference_update(exclude or ())
        bundle = {}
        if "text/plain" in formats:
            bundle["text/plain"] = repr(self)
        if "text/vnd.mermaid" in formats and self._node_count <= _MERMAID_LIMIT:
            bundle["text/vnd.mermaid"] = self.to_mermaid()
        if "image/svg+xml" in formats and (svg := self._repr_svg_()):
            bundle["image/svg+xml"] = svg
        if "text/html" in formats:
            bundle["text/html"] = self._repr_html_()
        return bundle


def render_diagram(
    program: Program,
    *,
    format: _Format = "mermaid",
    checks: _Checks = "summary",
    input_names: Sequence[str] | None = None,
    output_names: Sequence[str] | None = None,
    objective: str = "",
) -> Diagram:
    """Draw dependencies between inputs, instructions, region results and outputs."""
    if format not in ("mermaid", "dot"):
        raise ValueError('format must be "mermaid" or "dot"')
    if checks not in ("summary", "full"):
        raise ValueError('checks must be "summary" or "full"')
    view = program_view(program, checks == "full")
    printer = ProgramPrinter(program.inputs, body=program.body)
    mermaid = ["flowchart LR"]
    dot = ["digraph program {", "  rankdir=LR;", "  node [shape=box];"]
    if objective:
        mermaid.append('  objective["' + escape(objective).replace("\n", "<br/>") + '"]')
        dot.append("  graph [labelloc=t, label=" + json.dumps(objective, ensure_ascii=False) + "];")
    edges = []
    nodes = {}
    ids, regions = count(), count()
    indent = "  "

    def node(label, sources=(), hot=False):
        name = f"v{next(ids)}"
        safe = escape(label).replace("\n", "<br/>")
        mermaid.append(f'{indent}{name}["{safe}"]' + (":::hot" if hot else ""))
        style = ', style=filled, fillcolor="#ffdfac"' if hot else ""
        dot.append(f"{indent}{name} [label={json.dumps(label, ensure_ascii=False)}{style}];")
        edges.extend((src, name) for src in _unique(sources))
        return name

    def input_node(value, label, scope):
        printer.variables[value] = label
        nodes[value] = node(printer.typed(value, scope))

    def body(scope):
        nonlocal indent
        total = sum(
            float(ins.work.flops)
            for ins in scope.body
            if ins.outputs[0] not in scope.aliases and not scope.visible.isdisjoint(ins.outputs)
        )
        for ins in scope.body:
            if ins.outputs[0] in scope.aliases:
                nodes[ins.outputs[0]] = nodes[scope.aliases[ins.outputs[0]]]
                continue
            if scope.visible.isdisjoint(ins.outputs):
                continue
            sources = []
            for arg in ins.inputs:
                if isinstance(arg, Region):
                    index = next(regions)
                    title = (
                        ins.op
                        if ins.op.endswith("-mode derivative")
                        else f"{ins.op.replace('_', ' ')} region {index}"
                    )
                    mermaid.append(f'{indent}subgraph region{index}["{title}"]')
                    dot.append(f'{indent}subgraph cluster_{index} {{ label="{title}";')
                    indent += "  "
                    nested = scope.regions[id(arg)]
                    enclosing = nodes.copy()
                    for i, value in enumerate(arg.params):
                        input_node(value, f"p{i}", nested)
                        if value in enclosing:
                            edges.append((enclosing[value], nodes[value]))
                    body(nested)
                    sources.extend(nodes[v] for v in arg.results)
                    if scope.verbose:
                        sources.append(nodes[arg.status])
                    nodes.clear()
                    nodes.update(enclosing)
                    indent = indent[:-2]
                    mermaid.append(f"{indent}end")
                    dot.append(f"{indent}}}")
                else:
                    sources.append(nodes[arg])
            labels = [ins.op]
            if ins.op == "constant":
                labels.append(printer.static(dict(ins.static)["value"]))
            flops = float(ins.work.flops)
            if flops:
                formula = printer.polynomial(ins.work.flops)
                labels.append(f"{formula} {'FLOP' if formula == '1' else 'FLOPs'}")
            if not scope.verbose:
                checks = (s for v in ins.outputs for s in scope.notes.get(v, ()))
                summary = dict(ins.static).get("checks", ()) if ins.op == "primal" else ()
                labels.extend(f"! {s}" for s in _unique((*checks, *summary)))
            name = node(
                "\n".join(labels),
                sources,
                hot=flops > 0 and flops >= 0.25 * total,
            )
            nodes.update((v, name) for v in ins.outputs)

    labels = value_labels(input_names, len(program.inputs), "input")
    for v, name in zip(program.inputs, labels, strict=True):
        input_node(v, name, view)
    body(view)
    labels = value_labels(output_names, len(program.results), "output")
    for output, name in zip(program.results, labels, strict=True):
        args = output.leaves() if view.verbose else _values(output.value)
        node(name, (nodes[v] for v in args))
    mermaid.extend(f"  {a} --> {b}" for a, b in edges)
    dot.extend(f"  {a} -> {b};" for a, b in edges)
    mermaid.append("  classDef hot fill:#ffdfac,stroke:#a45a00,stroke-width:2px")
    dot.append("}")
    diagram = Diagram(format, "\n".join(mermaid), "\n".join(dot), next(ids))
    if format == "mermaid":
        diagram.to_mermaid()
    return diagram


def format_diagram(
    program: Program,
    *,
    format: _Format = "mermaid",
    checks: _Checks = "summary",
    input_names: Sequence[str] | None = None,
    output_names: Sequence[str] | None = None,
) -> str:
    """Return the Mermaid or DOT source of a program's computation graph."""
    return render_diagram(
        program, format=format, checks=checks, input_names=input_names, output_names=output_names
    ).source
