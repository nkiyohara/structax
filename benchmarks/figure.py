"""Draw the documentation figures.

Each source figure is a standalone SVG that follows the reader's colour scheme, for
GitHub and PyPI. The site needs one fixed variant per scheme, since an image cannot see
the page's palette toggle. Regenerate the goal graph and every variant with
`uv run python -m benchmarks.figure`; the scaling source comes from
`uv run python -m benchmarks.scaling --svg docs/figures/scaling.svg`.
"""

import re
from math import ceil, floor, log10
from pathlib import Path

FIGURES = Path(__file__).resolve().parents[1] / "docs" / "figures"

WIDTH, HEIGHT = 720, 400
LEFT, RIGHT, TOP, BOTTOM = 64, 160, 100, 48
STYLE = """
  .surface { fill: #ffffff; stroke: #e3e3e3; }
  .title { fill: #191919; font-weight: 600; font-size: 15px; }
  .text { fill: #666666; font-size: 12px; }
  .label { fill: #191919; font-size: 12px; font-weight: 600; }
  .grid { stroke: #ececec; stroke-width: 1; }
  .structax { stroke: #257de0; }
  .dense { stroke: #f47230; }
  .dot.structax { fill: #257de0; }
  .dot.dense { fill: #f47230; }
  .line { fill: none; stroke-width: 2; stroke-linejoin: round; stroke-linecap: round; }
  .dot { stroke: #ffffff; stroke-width: 2; }
  @media (prefers-color-scheme: dark) {
    .surface { fill: #191919; stroke: #333333; }
    .title, .label { fill: #efefef; }
    .text { fill: #9c9c9c; }
    .grid { stroke: #2b2b2b; }
    .structax { stroke: #338ced; }
    .dense { stroke: #e76624; }
    .dot.structax { fill: #338ced; }
    .dot.dense { fill: #e76624; }
    .dot { stroke: #191919; }
  }
"""


def _duration(seconds):
    for unit, size in (("s", 1), ("ms", 1e-3), ("µs", 1e-6)):
        if seconds >= size:
            return f"{seconds / size:g} {unit}"
    return f"{seconds / 1e-6:g} µs"


def _count(n):
    exponent = round(log10(n))
    return f"10{str(exponent).translate(str.maketrans('0123456789', '⁰¹²³⁴⁵⁶⁷⁸⁹'))}"


def scaling_figure(times):
    """The SVG source for seconds per call against n, from `benchmarks.scaling.measure`."""
    structax = {int(n): t for n, t in times["structax"].items()}
    dense = {int(n): t for n, t in times["dense"].items()}
    sizes = [*structax, *dense]
    seconds = [*structax.values(), *dense.values()]
    x0, x1 = floor(log10(min(sizes))), ceil(log10(max(sizes)))
    y0, y1 = floor(log10(min(seconds))), ceil(log10(max(seconds)))
    right, bottom = WIDTH - RIGHT, HEIGHT - BOTTOM

    def x(n):
        return LEFT + (log10(n) - x0) / (x1 - x0) * (right - LEFT)

    def y(t):
        return bottom - (log10(t) - y0) / (y1 - y0) * (bottom - TOP)

    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {WIDTH} {HEIGHT}" '
        f'width="{WIDTH}" height="{HEIGHT}" role="img" font-family="system-ui, sans-serif" '
        'aria-label="Time per call against matrix size for Structax and dense JAX">',
        f"<style>{STYLE}</style>",
        f'<rect class="surface" x="0.5" y="0.5" width="{WIDTH - 1}" height="{HEIGHT - 1}" rx="8"/>',
        '<text class="title" x="24" y="32">Solve and log determinant of a diagonal plus '
        "rank-50 matrix</text>",
        '<text class="text" x="24" y="52">Time per call on one CPU core, float64, '
        "after compilation</text>",
    ]
    for exponent in range(y0, y1 + 1):
        height = y(10.0**exponent)
        parts.append(f'<line class="grid" x1="{LEFT}" x2="{right}" y1="{height}" y2="{height}"/>')
        parts.append(
            f'<text class="text" x="{LEFT - 10}" y="{height + 4}" text-anchor="end">'
            f"{_duration(10.0**exponent)}</text>"
        )
    for exponent in range(x0, x1 + 1):
        parts.append(
            f'<text class="text" x="{x(10.0**exponent)}" y="{bottom + 22}" text-anchor="middle">'
            f"n = {_count(10.0**exponent)}</text>"
        )
    for name, label, rows in (
        ("dense", "Dense JAX", dense),
        ("structax", "Structax", structax),
    ):
        points = [(x(n), y(t)) for n, t in sorted(rows.items())]
        path = " ".join(f"{px:.1f},{py:.1f}" for px, py in points)
        parts.append(f'<polyline class="line {name}" points="{path}"/>')
        parts += [
            f'<circle class="dot {name}" cx="{px:.1f}" cy="{py:.1f}" r="5"/>' for px, py in points
        ]
        end_x, end_y = points[-1]
        last = max(rows)
        parts.append(f'<text class="label" x="{end_x + 12}" y="{end_y - 2}">{label}</text>')
        parts.append(
            f'<text class="text" x="{end_x + 12}" y="{end_y + 14}">'
            f"{_duration(float(f'{rows[last]:.2g}'))} at n = {last:,}</text>"
        )
        legend = 24 + 110 * (name == "dense")
        parts.append(f'<circle class="dot {name}" cx="{legend + 5}" cy="74" r="5"/>')
        parts.append(f'<text class="text" x="{legend + 16}" y="78">{label}</text>')
    parts.append("</svg>")
    return "\n".join(parts) + "\n"


_DARK = re.compile(
    r"\n?[ \t]*@media \(prefers-color-scheme: dark\) \{(?P<rules>.*?)\n[ \t]*\}", re.S
)


def themed(svg, scheme):
    """`svg` with its colours fixed to `scheme`, "light" or "dark"."""
    match = _DARK.search(svg)
    if match is None:
        raise ValueError("the figure has no dark colour scheme")
    rules = "" if scheme == "light" else match["rules"]
    return svg[: match.start()] + rules + svg[match.end() :]


GOAL_STYLE = """
  .surface { fill: #ffffff; stroke: #e3e3e3; }
  .head { fill: #666666; font-size: 12px; }
  .box { fill: #f6f6f6; stroke: #d4d4d4; }
  .chosen { fill: #eaf2fd; stroke: #257de0; stroke-width: 1.5; }
  .rejected { fill: none; stroke: #c4c4c4; stroke-dasharray: 4 3; }
  .name, .faint { font-size: 12px; font-family: ui-monospace, SFMono-Regular, Menlo, monospace; }
  .name { fill: #191919; }
  .faint { fill: #9c9c9c; }
  .note { fill: #666666; font-size: 11px; }
  .strong { fill: #191919; font-size: 12px; font-weight: 600; }
  .arrow { stroke: #8a8a8a; stroke-width: 1.5; fill: none; }
  .arrow.chosen-path { stroke: #257de0; }
  .arrow.rejected-path { stroke: #c4c4c4; stroke-dasharray: 4 3; }
  .tip { fill: #8a8a8a; }
  .tip.blue { fill: #257de0; }
  .tip.grey { fill: #c4c4c4; }
  @media (prefers-color-scheme: dark) {
    .surface { fill: #191919; stroke: #333333; }
    .head, .note { fill: #9c9c9c; }
    .box { fill: #242424; stroke: #444444; }
    .chosen { fill: #17283d; stroke: #338ced; }
    .rejected { stroke: #555555; }
    .name, .strong { fill: #efefef; }
    .faint { fill: #777777; }
    .arrow.chosen-path { stroke: #338ced; }
    .arrow.rejected-path { stroke: #555555; }
    .tip.blue { fill: #338ced; }
    .tip.grey { fill: #555555; }
  }
"""


def goal_graph():
    """The SVG source of the planner's choice for a solve and a log determinant of
    diag(d) + U Uᴴ: the rules that could answer each goal, the ones chosen, and the
    factorization they share."""
    width, height = 780, 400
    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" '
        f'width="{width}" height="{height}" role="img" font-family="system-ui, sans-serif" '
        "aria-label=\"The planner's goals for a solve and a log determinant of a diagonal plus "
        "low-rank matrix, the rules that could meet them, the ones chosen, and the work they "
        'share">',
        f"<style>{GOAL_STYLE}</style>",
        "<defs>",
        *(
            f'<marker id="tip-{name}" viewBox="0 0 8 8" refX="7" refY="4" markerWidth="7" '
            f'markerHeight="7" orient="auto">'
            f'<path class="tip {name}" d="M0,0 L8,4 L0,8 z"/></marker>'
            for name in ("plain", "blue", "grey")
        ),
        "</defs>",
        f'<rect class="surface" x="0.5" y="0.5" width="{width - 1}" height="{height - 1}" rx="8"/>',
        '<text class="head" x="24" y="34">Goals</text>',
        '<text class="head" x="186" y="34">Rules that could meet them</text>',
        '<text class="head" x="418" y="34">Smaller goals</text>',
        '<text class="head" x="604" y="34">One program</text>',
    ]

    def box(x, y, w, h, kind, lines):
        parts.append(f'<rect class="{kind}" x="{x}" y="{y}" width="{w}" height="{h}" rx="6"/>')
        for i, (cls, text) in enumerate(lines):
            if text:  # an empty line is a gap
                top = y + 20 + 16 * i
                parts.append(f'<text class="{cls}" x="{x + 12}" y="{top}">{text}</text>')

    def arrow(points, kind="plain"):
        cls = {"plain": "arrow", "blue": "arrow chosen-path", "grey": "arrow rejected-path"}[kind]
        path = " ".join(f"{x},{y}" for x, y in points)
        parts.append(f'<polyline class="{cls}" points="{path}" marker-end="url(#tip-{kind})"/>')

    box(24, 96, 136, 36, "box", [("name", "solve(K, y)")])
    box(24, 270, 136, 36, "box", [("name", "logdet(K)")])
    box(
        186,
        52,
        206,
        52,
        "rejected",
        [("faint", "form K, then lu"), ("note", "200 × 200 is over the limit")],
    )
    box(186, 118, 206, 52, "chosen", [("name", "woodbury"), ("note", "Woodbury identity")])
    box(
        186,
        226,
        206,
        52,
        "rejected",
        [("faint", "form K, then cholesky"), ("note", "200 × 200 is over the limit")],
    )
    box(
        186,
        292,
        206,
        52,
        "chosen",
        [("name", "logdet_lowrank_update"), ("note", "matrix determinant lemma")],
    )
    box(418, 82, 160, 52, "box", [("name", "solve(D, ·)"), ("note", "divide by d")])
    box(
        418, 182, 160, 52, "chosen", [("strong", "Cholesky of the"), ("strong", "5 × 5 core, once")]
    )
    box(418, 292, 160, 52, "box", [("name", "logdet(D)"), ("note", "sum of log d")])
    box(
        604,
        82,
        152,
        262,
        "box",
        [
            ("note", "divide by d"),
            ("note", "form the 5 × 5 core"),
            ("note", "Cholesky factor"),
            ("note", "triangular solves"),
            ("note", "sum of logs"),
            ("", ""),
            ("strong", "then check"),
            ("note", "the backward error"),
            ("note", "of the solve against"),
            ("note", "K as written"),
        ],
    )
    arrow([(160, 114), (172, 114), (172, 78), (184, 78)], "grey")
    arrow([(160, 114), (172, 114), (172, 144), (184, 144)], "blue")
    arrow([(160, 288), (172, 288), (172, 252), (184, 252)], "grey")
    arrow([(160, 288), (172, 288), (172, 318), (184, 318)], "blue")
    arrow([(392, 138), (404, 138), (404, 108), (416, 108)], "blue")
    arrow([(392, 152), (404, 152), (404, 202), (416, 202)], "blue")
    arrow([(392, 310), (404, 310), (404, 216), (416, 216)], "blue")
    arrow([(392, 324), (404, 324), (404, 318), (416, 318)], "blue")
    for y in (108, 208, 318):
        arrow([(578, y), (602, y)])
    parts.append(
        '<text class="note" x="24" y="378">K = diag(d) + U Uᴴ with d of length 200 and U of '
        "size 200 × 5. Blue: chosen. Dashed: refused before anything runs.</text>"
    )
    parts.append("</svg>")
    return "\n".join(parts) + "\n"


def write_figures(root=FIGURES):
    """Write the goal graph and the light and dark variant of every source figure."""
    (root / "goal-graph.svg").write_text(goal_graph(), encoding="utf-8")
    for name in ("goal-graph", "plan", "scaling", "stack"):
        source = (root / f"{name}.svg").read_text(encoding="utf-8")
        for scheme in ("light", "dark"):
            (root / f"{name}-{scheme}.svg").write_text(themed(source, scheme), encoding="utf-8")


if __name__ == "__main__":
    write_figures()
