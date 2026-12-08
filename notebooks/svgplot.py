"""Small vector charts for the notebooks, in the colours of the Structax figures.

A `Figure` holds one or more panels side by side. Each panel draws lines, markers,
shaded bands and reference lines on linear or logarithmic axes. The SVG follows the
reader's colour scheme through a `prefers-color-scheme` media query, so it reads well
in Jupyter, Colab and on GitHub; `themed` fixes it to one scheme for the documentation
site. The module needs only the standard library, so a notebook in Colab can fetch it
next to itself.

```python
fig = Figure("decay", title="Error against steps")
ax = fig.panel(xlabel="steps", ylabel="relative error", yscale="log")
ax.line(steps, errors, color="blue", label="Lanczos", markers=True)
show(fig)
```
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass, field
from html import escape

__all__ = ["Figure", "Panel", "show", "themed", "SHOWN"]

COLORS = ("blue", "orange", "green", "violet", "fg", "muted")

STYLE = """
  .surface { fill: #ffffff; stroke: #e3e3e3; }
  .title { fill: #191919; font-weight: 600; font-size: 15px; }
  .subtitle, .tick { fill: #666666; font-size: 12px; }
  .axis-label { fill: #666666; font-size: 12px; }
  .legend { fill: #191919; font-size: 12px; }
  .legend-box { fill: #ffffff; fill-opacity: 0.85; stroke: #e3e3e3; }
  .grid { stroke: #ececec; stroke-width: 1; }
  .frame { stroke: #c4c4c4; stroke-width: 1; fill: none; }
  .ref { stroke: #666666; stroke-width: 1; stroke-dasharray: 4 3; fill: none; }
  .line { fill: none; stroke-width: 2; stroke-linejoin: round; stroke-linecap: round; }
  .thin { stroke-width: 1.2; }
  .dashed { stroke-dasharray: 6 4; }
  .band { stroke: none; fill-opacity: 0.18; }
  .dot { stroke: #ffffff; stroke-width: 1.5; }
  .s-blue { stroke: #257de0; } .f-blue { fill: #257de0; }
  .s-orange { stroke: #f47230; } .f-orange { fill: #f47230; }
  .s-green { stroke: #0f9d58; } .f-green { fill: #0f9d58; }
  .s-violet { stroke: #7c3aed; } .f-violet { fill: #7c3aed; }
  .s-fg { stroke: #191919; } .f-fg { fill: #191919; }
  .s-muted { stroke: #666666; } .f-muted { fill: #666666; }
  @media (prefers-color-scheme: dark) {
    .surface { fill: #191919; stroke: #333333; }
    .title, .legend { fill: #efefef; }
    .legend-box { fill: #191919; stroke: #333333; }
    .subtitle, .tick, .axis-label { fill: #9c9c9c; }
    .grid { stroke: #2b2b2b; }
    .frame { stroke: #444444; }
    .ref { stroke: #9c9c9c; }
    .dot { stroke: #191919; }
    .s-blue { stroke: #338ced; } .f-blue { fill: #338ced; }
    .s-orange { stroke: #e76624; } .f-orange { fill: #e76624; }
    .s-green { stroke: #34d399; } .f-green { fill: #34d399; }
    .s-violet { stroke: #a78bfa; } .f-violet { fill: #a78bfa; }
    .s-fg { stroke: #efefef; } .f-fg { fill: #efefef; }
    .s-muted { stroke: #9c9c9c; } .f-muted { fill: #9c9c9c; }
  }
"""

_SUPERSCRIPT = str.maketrans("-0123456789", "⁻⁰¹²³⁴⁵⁶⁷⁸⁹")


def _floats(values) -> list[float]:
    return [float(v) for v in (values.tolist() if hasattr(values, "tolist") else values)]


def _nice_step(span: float, count: int) -> float:
    raw = span / max(count, 1)
    power = 10 ** math.floor(math.log10(raw))
    return next(m * power for m in (1, 2, 2.5, 5, 10) if m * power >= raw)


def _number(value: float) -> str:
    if value == 0:
        return "0"
    if abs(value) >= 1e4 or abs(value) < 1e-3:
        exponent = math.floor(math.log10(abs(value)))
        mantissa = value / 10**exponent
        head = "" if round(mantissa, 6) == 1 else f"{mantissa:g}×"
        return f"{head}10{str(exponent).translate(_SUPERSCRIPT)}"
    return f"{value:g}"


def _power(exponent: int) -> str:
    return {0: "1", 1: "10"}.get(exponent, f"10{str(exponent).translate(_SUPERSCRIPT)}")


@dataclass
class _Scale:
    kind: str
    low: float
    high: float

    def fraction(self, value: float) -> float:
        if self.kind == "log":
            value = math.log10(value)
        return (value - self.low) / (self.high - self.low)

    def ticks(self) -> list[tuple[float, str]]:
        if self.kind == "log":
            first, last = math.ceil(self.low - 1e-9), math.floor(self.high + 1e-9)
            stride = max(1, math.ceil((last - first + 1) / 7))
            return [(10.0**e, _power(e)) for e in range(first, last + 1, stride)]
        step = _nice_step(self.high - self.low, 5)
        start = math.ceil(self.low / step - 1e-9) * step
        count = int(math.floor((self.high - start) / step + 1e-9)) + 1
        return [(start + i * step, _number(round(start + i * step, 12))) for i in range(count)]


def _scale(kind: str, values: list[float], limits) -> _Scale:
    if limits is not None:
        low, high = limits
        if kind == "log":
            low, high = math.log10(low), math.log10(high)
        return _Scale(kind, low, high)
    if kind == "log":
        logs = [math.log10(v) for v in values if v > 0 and math.isfinite(v)]
        return _Scale(kind, math.floor(min(logs)), math.ceil(max(logs)))
    finite = [v for v in values if math.isfinite(v)]
    low, high = min(finite), max(finite)
    if high == low:
        low, high = low - 1, high + 1
    step = _nice_step(high - low, 5)
    return _Scale(kind, math.floor(low / step) * step, math.ceil(high / step) * step)


@dataclass
class Panel:
    """One set of axes. Draw on it with `line`, `scatter`, `band` and `reference`.

    `legend` places the labels: "upper right", "upper left", "lower right" or
    "lower left".
    """

    xlabel: str = ""
    ylabel: str = ""
    title: str = ""
    xscale: str = "linear"
    yscale: str = "linear"
    xlim: tuple[float, float] | None = None
    ylim: tuple[float, float] | None = None
    equal: bool = False
    legend: str = "upper right"
    items: list[tuple] = field(default_factory=list)

    def line(self, x, y, *, color="blue", label=None, markers=False, dashed=False, thin=False):
        """A polyline through `(x, y)`, with a dot at each point if `markers`."""
        self.items.append(("line", _floats(x), _floats(y), color, label, markers, dashed, thin))
        return self

    def scatter(self, x, y, *, color="blue", label=None, size=3.5):
        """A dot at each point `(x, y)`."""
        self.items.append(("scatter", _floats(x), _floats(y), color, label, size))
        return self

    def band(self, x, low, high, *, color="blue", label=None):
        """The region between `low` and `high` along `x`, shaded."""
        self.items.append(("band", _floats(x), _floats(low), _floats(high), color, label))
        return self

    def reference(self, *, x=None, y=None, label=None):
        """A dashed vertical line at `x` or horizontal line at `y`."""
        self.items.append(("ref", x, y, label))
        return self

    def _data(self):
        xs, ys = [], []
        for item in self.items:
            if item[0] in ("line", "scatter"):
                xs += item[1]
                ys += item[2]
            elif item[0] == "band":
                xs += item[1]
                ys += item[2] + item[3]
            elif item[0] == "ref":
                xs += [item[1]] if item[1] is not None else []
                ys += [item[2]] if item[2] is not None else []
        return xs, ys

    def _svg(self, left: float, top: float, width: float, height: float) -> list[str]:
        xs, ys = self._data()
        sx, sy = _scale(self.xscale, xs, self.xlim), _scale(self.yscale, ys, self.ylim)
        if self.equal:
            span = max(sx.high - sx.low, sy.high - sy.low) / 2
            cx, cy = (sx.high + sx.low) / 2, (sy.high + sy.low) / 2
            sx, sy = _Scale("linear", cx - span, cx + span), _Scale("linear", cy - span, cy + span)
            side = min(width, height)
            left, top = left + (width - side) / 2, top + (height - side) / 2
            width = height = side
        right, bottom = left + width, top + height

        def px(v):
            return left + sx.fraction(v) * width

        def py(v):
            return bottom - sy.fraction(v) * height

        out = []
        if self.title:
            out.append(
                f'<text class="legend" x="{left:.1f}" y="{top - 10:.1f}">'
                f"{escape(self.title)}</text>"
            )
        for value, text in sy.ticks():
            y = py(value)
            out.append(
                f'<line class="grid" x1="{left:.1f}" x2="{right:.1f}" y1="{y:.1f}" y2="{y:.1f}"/>'
            )
            out.append(
                f'<text class="tick" x="{left - 8:.1f}" y="{y + 4:.1f}" '
                f'text-anchor="end">{text}</text>'
            )
        for value, text in sx.ticks():
            x = px(value)
            out.append(
                f'<line class="grid" x1="{x:.1f}" x2="{x:.1f}" y1="{top:.1f}" y2="{bottom:.1f}"/>'
            )
            out.append(
                f'<text class="tick" x="{x:.1f}" y="{bottom + 18:.1f}" '
                f'text-anchor="middle">{text}</text>'
            )
        out.append(
            f'<rect class="frame" x="{left:.1f}" y="{top:.1f}" '
            f'width="{width:.1f}" height="{height:.1f}"/>'
        )
        if self.xlabel:
            out.append(
                f'<text class="axis-label" x="{(left + right) / 2:.1f}" y="{bottom + 38:.1f}" '
                f'text-anchor="middle">{escape(self.xlabel)}</text>'
            )
        if self.ylabel:
            cy = (top + bottom) / 2
            out.append(
                f'<text class="axis-label" x="{left - 50:.1f}" y="{cy:.1f}" text-anchor="middle" '
                f'transform="rotate(-90 {left - 50:.1f} {cy:.1f})">{escape(self.ylabel)}</text>'
            )
        clip = f"clip-{abs(hash((left, top, width, height))) % 10**8}"
        out.append(
            f'<clipPath id="{clip}"><rect x="{left:.1f}" y="{top:.1f}" '
            f'width="{width:.1f}" height="{height:.1f}"/></clipPath>'
        )
        out.append(f'<g clip-path="url(#{clip})">')
        legend = []
        for item in self.items:
            kind = item[0]
            if kind == "band":
                _, x, low, high, color, label = item
                points = [(px(a), py(b)) for a, b in zip(x, low)]
                points += [(px(a), py(b)) for a, b in reversed(list(zip(x, high)))]
                path = " ".join(f"{a:.1f},{b:.1f}" for a, b in points)
                out.append(f'<polygon class="band f-{color}" points="{path}"/>')
                legend.append(("band", color, label))
            elif kind == "line":
                _, x, y, color, label, markers, dashed, thin = item
                points = [(px(a), py(b)) for a, b in zip(x, y) if self._valid(a, b)]
                path = " ".join(f"{a:.1f},{b:.1f}" for a, b in points)
                extra = " dashed" * dashed + " thin" * thin
                out.append(f'<polyline class="line s-{color}{extra}" points="{path}"/>')
                if markers:
                    out += [
                        f'<circle class="dot f-{color}" cx="{a:.1f}" cy="{b:.1f}" r="3.5"/>'
                        for a, b in points
                    ]
                legend.append(("line", color, label))
            elif kind == "scatter":
                _, x, y, color, label, size = item
                out += [
                    f'<circle class="dot f-{color}" cx="{px(a):.1f}" cy="{py(b):.1f}" r="{size}"/>'
                    for a, b in zip(x, y)
                    if self._valid(a, b)
                ]
                legend.append(("dot", color, label))
            elif kind == "ref":
                _, x, y, label = item
                if x is not None:
                    out.append(
                        f'<line class="ref" x1="{px(x):.1f}" x2="{px(x):.1f}" '
                        f'y1="{top:.1f}" y2="{bottom:.1f}"/>'
                    )
                if y is not None:
                    out.append(
                        f'<line class="ref" x1="{left:.1f}" x2="{right:.1f}" '
                        f'y1="{py(y):.1f}" y2="{py(y):.1f}"/>'
                    )
                legend.append(("ref", "muted", label))
        out.append("</g>")
        entries = [entry for entry in legend if entry[2]]
        if entries:
            widest = max(len(label) for _, _, label in entries)
            box_w, box_h = 7 * widest + 44, 17 * len(entries) + 8
            upper = self.legend.startswith("upper")
            box_x = right - box_w - 6 if self.legend.endswith("right") else left + 6
            box_y = top + 6 if upper else bottom - box_h - 6
            out.append(
                f'<rect class="legend-box" x="{box_x:.1f}" y="{box_y:.1f}" '
                f'width="{box_w:.1f}" height="{box_h:.1f}" rx="4"/>'
            )
        for row, (kind, color, label) in enumerate(entries):
            y = box_y + 12 + 17 * row
            x = box_x + 8
            out.append(
                f'<text class="legend" x="{x + 26:.1f}" y="{y + 4:.1f}">{escape(label)}</text>'
            )
            if kind == "band":
                out.append(
                    f'<rect class="band f-{color}" x="{x:.1f}" y="{y - 5:.1f}" '
                    'width="18" height="10"/>'
                )
            elif kind == "dot":
                out.append(f'<circle class="dot f-{color}" cx="{x + 9:.1f}" cy="{y:.1f}" r="3.5"/>')
            else:
                cls = "ref" if kind == "ref" else f"line s-{color}"
                out.append(
                    f'<line class="{cls}" x1="{x:.1f}" x2="{x + 18:.1f}" '
                    f'y1="{y:.1f}" y2="{y:.1f}"/>'
                )
        return out

    def _valid(self, x: float, y: float) -> bool:
        ok = math.isfinite(x) and math.isfinite(y)
        return ok and (self.xscale != "log" or x > 0) and (self.yscale != "log" or y > 0)


@dataclass
class Figure:
    """A titled figure of panels side by side, `width` by `height` pixels."""

    name: str
    title: str = ""
    subtitle: str = ""
    width: int = 760
    height: int = 360
    panels: list[Panel] = field(default_factory=list)

    def panel(self, **options) -> Panel:
        """A new panel to the right of the others; options as in `Panel`."""
        self.panels.append(Panel(**options))
        return self.panels[-1]

    def svg(self) -> str:
        """The SVG source, following the reader's colour scheme."""
        top = 40 + 20 * bool(self.title) + 20 * bool(self.subtitle)
        top += 14 * any(p.title for p in self.panels)
        bottom = self.height - 52
        gap, left, right = 78, 72, 20
        count = len(self.panels)
        width = (self.width - left - right - gap * (count - 1)) / count
        label = escape(self.title or self.name, quote=True)
        parts = [
            f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {self.width} {self.height}" '
            f'width="{self.width}" height="{self.height}" role="img" '
            f'font-family="system-ui, -apple-system, Segoe UI, sans-serif" aria-label="{label}">',
            f"<style>{STYLE}</style>",
            f'<rect class="surface" x="0.5" y="0.5" width="{self.width - 1}" '
            f'height="{self.height - 1}" rx="8"/>',
        ]
        if self.title:
            parts.append(f'<text class="title" x="24" y="32">{escape(self.title)}</text>')
        if self.subtitle:
            parts.append(f'<text class="subtitle" x="24" y="52">{escape(self.subtitle)}</text>')
        for i, panel in enumerate(self.panels):
            parts += panel._svg(left + i * (width + gap), top, width, bottom - top)
        parts.append("</svg>")
        svg = "\n".join(parts) + "\n"
        # Clip ids from `hash` vary between runs; number them in order instead.
        ids = list(dict.fromkeys(re.findall(r'id="(clip-\d+)"', svg)))
        for k, old in enumerate(ids):
            svg = svg.replace(old, f"{self.name}-clip-{k}")
        return svg

    def _repr_svg_(self) -> str:
        return self.svg()


_DARK = re.compile(
    r"\n?[ \t]*@media \(prefers-color-scheme: dark\) \{(?P<rules>.*?)\n[ \t]*\}", re.S
)


def themed(svg: str, scheme: str) -> str:
    """`svg` with its colours fixed to `scheme`, "light" or "dark"."""
    match = _DARK.search(svg)
    if match is None:
        raise ValueError("the figure has no dark colour scheme")
    rules = "" if scheme == "light" else match["rules"]
    return svg[: match.start()] + rules + svg[match.end() :]


SHOWN: list[Figure] = []


def show(figure: Figure) -> None:
    """Display `figure` in a notebook, or record it for the renderer outside one."""
    SHOWN.append(figure)
    try:
        from IPython import get_ipython
        from IPython.display import SVG, display
    except ImportError:
        return
    if get_ipython() is not None:
        display(SVG(figure.svg()))
