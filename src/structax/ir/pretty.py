"""Canonical SSA text for executable programs and their nested regions."""

from __future__ import annotations

import os
import re
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from functools import cached_property
from html import escape
from itertools import chain, count
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

from ..kernels import Poly
from ..kernels.declare import SymbolicValue
from ..result import Status

if TYPE_CHECKING:
    from .program import Instruction, Program, Region

_SLOT = re.compile(r"\$\d+\.\d+")
_DIMS = ("n", "m", "p", "q", "r", "s", "t")
_SUPER = str.maketrans("0123456789", "⁰¹²³⁴⁵⁶⁷⁸⁹")
_COST_SYMBOLS = frozenset(("iters", "fn"))


def validate_axis_name(name):
    if isinstance(name, str) and name in _COST_SYMBOLS:
        raise ValueError(f"{name!r} is reserved for a cost symbol")


def cost_symbol_bounds(body):
    """The largest iteration bound and dense-equivalent callback estimate in the IR."""
    bounds = {}
    for ins in body:
        options = dict(ins.static)
        if (iterations := options.get("max_iterations")) is not None:
            polynomials = (ins.work.flops, ins.work.depth)
            if any(
                atom == "iters"
                for poly in polynomials
                for powers, _ in poly.terms
                for atom, _ in powers
            ):
                limit = max(int(iterations), int(options.get("steps") or 0))
                bounds["iters"] = max(bounds.get("iters", 0), limit)
        if ins.op in ("call", "call_if", "call_adjoint") and any(
            atom == "fn" for powers, _ in ins.work.flops.terms for atom, _ in powers
        ):
            x = ins.inputs[1 if ins.op == "call_if" else 0]
            y = ins.outputs[0]
            rows = int(y.shape[0]) if y.shape else 1
            columns = int(x.shape[0]) if x.shape else 1
            bounds["fn"] = max(bounds.get("fn", 0), rows * columns)
        for arg in ins.inputs:
            if not isinstance(arg, SymbolicValue):
                for name, bound in cost_symbol_bounds(arg.body).items():
                    bounds[name] = max(bounds.get(name, 0), bound)
    return bounds


def _dtype(dtype):
    if dtype == "key":
        return "key"
    dtype = np.dtype(dtype)
    return "bool" if dtype.kind == "b" else f"{dtype.kind}{dtype.itemsize * 8}"


def _values(v):
    return v if isinstance(v, tuple) else (v,)


def _unique(xs):
    return tuple(dict.fromkeys(xs))


class _View:
    """Choose the numerical slice of a block and associate hidden checks with values."""

    def __init__(self, body, results, diagnostics, verbose, enclosing=None):
        self.visible = set()
        self.body = body
        self.verbose = verbose
        self.defs = dict(enclosing or ())
        self.defs.update((v, ins) for ins in body for v in ins.outputs)
        self.regions = {}
        self.aliases = {}
        self.notes = {}
        self.needed = {v for v, _ in results}
        self.labels = {}
        self.diagnostics = diagnostics
        self.statuses = {s for _, s in results if s is not None}
        if not verbose:
            for v, status in results:
                if status is not None:
                    inherited = {label for g in v.guards for label in self.checks(g)}
                    extra = (label for label in self.checks(status) if label not in inherited)
                    self.notes[v] = _unique((*self.notes.get(v, ()), *extra))
        for ins in reversed(body):
            if self.statuses.intersection(ins.outputs) and ins.op in (
                "reshape",
                "max",
                "guard",
                "flip",
            ):
                self.statuses.add(ins.inputs[0])

        for ins in reversed(body):
            if not verbose and self.needed.isdisjoint(ins.outputs):
                continue
            self.visible.update(ins.outputs if verbose else self.needed.intersection(ins.outputs))
            self.needed.difference_update(ins.outputs)
            if not verbose:
                if ins.op == "guard":
                    x, *statuses = ins.inputs
                    self.alias(ins, x, (s for s in statuses if s not in x.guards))
                    continue
                if ins.op == "where":
                    condition, x, invalid = ins.inputs
                    test = self.defs.get(condition)
                    if test and test.op == "eq" and self.invalid(invalid):
                        status, zero = test.inputs
                        if status in self.statuses and self.literal(zero) == 0:
                            self.alias(ins, x, (status,))
                            continue
            for arg in ins.inputs:
                if isinstance(arg, SymbolicValue):
                    self.needed.add(arg)
                else:
                    view = _View(
                        arg.body, [(v, arg.status) for v in arg.results], {}, verbose, self.defs
                    )
                    for v in arg.captures:
                        if v in view.notes:
                            self.notes[v] = _unique((*self.notes.get(v, ()), *view.notes[v]))
                    self.regions[id(arg)] = view
                    self.needed.update(
                        arg.captures if verbose else view.needed.difference(arg.params)
                    )

    def literal(self, v):
        ins = self.defs.get(v)
        if ins and ins.op == "constant" and not v.shape:
            return dict(ins.static)["value"]
        return None

    def invalid(self, v):
        value = self.literal(v)
        return (value is not None and (value == 0 or np.isnan(value))) or (
            v in self.defs and self.defs[v].op == "zeros"
        )

    def condition(self, v, fallback):
        # Finiteness checks may reduce axes and be conditional on an earlier status.
        while (ins := self.defs.get(v)) is not None:
            if ins.op == "isfinite":
                return "finite"
            if ins.op == "all":
                v = ins.inputs[0]
            elif ins.op == "logical_and" and self.literal(ins.inputs[0]) == 1:
                v = ins.inputs[1]
            elif ins.op == "where" and self.literal(ins.inputs[2]) == 1:
                v = ins.inputs[1]
            elif ins.op in ("lt", "le") and ins.inputs[0] in self.diagnostics:
                return self.diagnostics[ins.inputs[0]]
            else:
                break
        return fallback

    def checks(self, status):
        # Status DAGs can be long and shared. Compute labels in postorder once.
        stack = [status]
        while stack:
            v = stack[-1]
            if v in self.labels:
                stack.pop()
                continue
            ins = self.defs.get(v)
            labels = ("status",)
            if ins:
                if ins.op in ("maximum", "max", "reshape", "guard", "where", "flip"):
                    if ins.op == "where":
                        # Either branch can supply the status, including the
                        # promise verified on the finite-input branch.
                        args = ins.inputs[1:]
                    else:
                        args = ins.inputs if ins.op == "maximum" else ins.inputs[:1]
                    missing = [a for a in args if a not in self.labels]
                    if missing:
                        stack.extend(missing)
                        continue
                    labels = _unique(label for a in args for label in self.labels[a])
                    if ins.op == "where" and self.literal(args[1]) == Status.UNRESOLVED:
                        labels = _unique(
                            (*self.labels[args[0]], self.condition(ins.inputs[0], "unresolved"))
                        )
                elif ins.op == "verify":
                    labels = (str(dict(ins.static)["property"]),)
                elif ins.op == "check":
                    failure = Status(dict(ins.static)["otherwise"]).name.lower()
                    labels = (self.condition(ins.inputs[0], failure),)
                elif ins.op == "constant" and self.literal(v) == 0:
                    labels = ()
            self.labels[v] = labels
        return self.labels[status]

    def alias(self, ins, x, statuses):
        (v,) = ins.outputs
        self.aliases[v] = x
        self.needed.add(x)
        labels = (label for status in statuses for label in self.checks(status))
        self.notes[x] = _unique((*self.notes.get(x, ()), *self.notes.pop(v, ()), *labels))


def _dimension_groups(body, equal_axes=()):
    """Slot axes constrained to agree in this shape specialization."""
    parent = {}

    def root(name):
        while name in parent:
            name = parent[name]
        return name

    def match(left, right):
        a, b = str(left), str(right)
        if left == right and _SLOT.fullmatch(a) and _SLOT.fullmatch(b):
            a, b = root(a), root(b)
            if a != b:
                parent[b] = a

    def visit(body):
        for ins in body:
            if ins.op == "matmul":
                left, right = ins.inputs
                match(left.shape[-1], right.shape[-2 if right.ndim > 1 else -1])
            elif ins.op in ("cholesky", "solve_triangular", "lu", "eigh", "eigvalsh"):
                matrix = ins.inputs[0]
                match(matrix.shape[0], matrix.shape[1])
                if ins.op == "solve_triangular":
                    match(matrix.shape[0], ins.inputs[1].shape[0])
            elif ins.op in ("add", "sub", "mul", "div", "maximum"):
                left, right = ins.inputs
                for a, b in zip(reversed(left.shape), reversed(right.shape)):
                    if int(a) != 1:  # Singleton axes may only be broadcasting.
                        match(a, b)
            for arg in ins.inputs:
                if not isinstance(arg, SymbolicValue):
                    visit(arg.body)

    for left, right in equal_axes:
        match(left, right)
    visit(body)
    return {name: root(name) for name in parent}


def _numbered_names(prefix, reserved, start=0):
    for i in count(start):
        name = f"{prefix}{i}"
        if name not in reserved:
            yield name


def unique_input_names(names, *, arguments=None):
    """Prefer direct builder arguments and keep suffixes clear of later labels."""
    arguments = arguments or {}
    result = list(names)
    for i, name in arguments.items():
        result[i] = name
    reserved = set(result)
    used = {"_"}  # A discarded instruction result.
    suffixes = {}
    remaining = (i for i in range(len(result)) if i not in arguments)
    for i in chain(arguments, remaining):
        name = result[i]
        if name in used:
            if name not in suffixes:
                suffixes[name] = _numbered_names(f"{name}_", reserved, start=2)
            result[i] = next(suffixes[name])
        used.add(result[i])
    return result


class ProgramPrinter:
    def __init__(self, inputs, names=None, body=(), *, equal_axes=(), input_names=None):
        labels = value_labels(input_names, len(inputs), "input")
        self.variables = dict(zip(inputs, unique_input_names(labels), strict=True))
        reserved = set(self.variables.values())
        self.ids = _numbered_names("%", reserved)
        self.params = _numbered_names("p", reserved)
        self.dims = {}
        self.sizes = {}
        for name in names or ():
            validate_axis_name(name)
        custom = iter(names or ())
        groups = _dimension_groups(body, equal_axes)
        aliases = {}
        defaults = (name for name in _DIMS if name not in (names or ()))
        for v in inputs:
            for dim in v.shape:
                for atom in _SLOT.findall(str(dim)):
                    if atom not in self.dims:
                        group = groups.get(atom, atom)
                        if group not in aliases:
                            name = next(custom, None)
                            aliases[group] = (
                                name if name is not None else next(defaults, f"d{len(aliases)}")
                            )
                        self.dims[atom] = aliases[group]
                        if str(dim) == atom:
                            self.sizes[aliases[group]] = int(dim)

    def polynomial(self, poly):
        if isinstance(poly, Poly):
            poly = poly.substitute(self.dims)
        text = _SLOT.sub(lambda m: self.dims.get(m[0], m[0]), str(poly))
        text = re.sub(r"\^(\d+)", lambda m: m[1].translate(_SUPER), text)
        return re.sub(r"(?<=\w) (?=\w)", "·", text)

    def typed(self, v, view):
        shape = ", ".join(self.polynomial(n) for n in v.shape)
        spec = f"{self.variables[v]}: {_dtype(v.dtype)}" + (f"[{shape}]" if v.shape else "")
        return spec + self.note(view.notes.get(v, ()))

    def static(self, v):
        if isinstance(v, Poly):
            return self.polynomial(v)
        if isinstance(v, np.dtype):
            return _dtype(v)
        if isinstance(v, (tuple, list)):
            items = [self.static(x) for x in v[:12]]
            if len(v) > 12:
                items.append("…")
            return "(" + ", ".join(items) + ("," if len(v) == 1 else "") + ")"
        if isinstance(v, np.generic):
            v = v.item()
        if isinstance(v, (float, complex)):
            return format(v, ".3g")
        if isinstance(v, (bool, int, str)) or v is None or v is Ellipsis:
            text = repr(v)
            return text if len(text) <= 100 else text[:97] + "…"
        if hasattr(v, "dtype") and hasattr(v, "shape"):
            if isinstance(v, np.ndarray) and not v.shape:
                return self.static(v.item())
            return f"{_dtype(v.dtype)}[{', '.join(map(str, v.shape))}]"
        return getattr(v, "__qualname__", type(v).__qualname__)

    def index(self, part):
        if isinstance(part, tuple) and part[0] == "slice":
            bounds = ["" if x is None else self.static(x) for x in part[1:]]
            return ":".join(bounds[:2] if part[-1] is None else bounds)
        return "..." if part is Ellipsis else self.static(part)

    def value(self, v):
        if isinstance(v, tuple):
            return "(" + ", ".join(map(self.value, v)) + ("," if len(v) == 1 else "") + ")"
        return self.variables[v]

    @staticmethod
    def note(labels):
        return ("  ! " + ", ".join(_unique(labels))) if labels else ""

    def body(self, view, indent):
        lines = []
        for ins in view.body:
            if ins.outputs[0] in view.aliases:
                self.variables[ins.outputs[0]] = self.value(view.aliases[ins.outputs[0]])
                continue
            if view.visible.isdisjoint(ins.outputs):
                continue
            for v in ins.outputs:
                if v in view.visible:
                    self.variables[v] = next(self.ids)
            lhs = ", ".join(self.variables.get(v, "_") for v in ins.outputs)
            args = []
            for v in ins.inputs:
                if isinstance(v, SymbolicValue):
                    args.append(self.value(v))
                else:
                    args.append(self.region(v, view.regions[id(v)], indent))
            args.extend(f"{k}={self.static(v)}" for k, v in ins.static)
            notes = _unique(s for v in ins.outputs for s in view.notes.get(v, ()))
            expression = f"{ins.op}({', '.join(args)})"
            if ins.op == "getitem" and not view.verbose:
                indices = ", ".join(map(self.index, dict(ins.static)["index"]))
                expression = f"{args[0]}[{indices}]"
            line = f"{indent}{lhs} = {expression}" + self.note(notes)
            if ins.work.flops.terms:
                cost = self.polynomial(ins.work.flops)
                if len(cost) > 64:
                    cost = f"{float(ins.work.flops):.3g} FLOPs"
                line += f"  # {cost}"
            lines.append(line)
        return lines

    def region(self, region, view, indent=""):
        for v in region.params:
            self.variables[v] = next(self.params)
        params = ", ".join(self.typed(v, view) for v in region.params)
        lines = [f"region({params}) {{", *self.body(view, indent + "  ")]
        values = self.value(region.results)
        if view.verbose:
            values += f" status={self.value(region.status)}"
        lines.extend([f"{indent}  return {values}", indent + "}"])
        return "\n".join(lines)


def value_labels(names, size, kind):
    if names is None:
        return [f"x{i}" if kind == "input" else f"output {i}" for i in range(size)]
    if isinstance(names, str) or len(names) != size or not all(isinstance(n, str) for n in names):
        raise ValueError(f"{kind}_names must contain {size} strings")
    return names


def program_view(program, show_checks):
    results = [(v, r.status) for r in program.results for v in _values(r.value)]
    diagnostics = {
        v: "residual" for r in program.results for k, v in r.diagnostics if k == "backward_error"
    }
    return _View(program.body, results, diagnostics, show_checks)


@dataclass(frozen=True, repr=False)
class ProgramText:
    """Experimental, display-only SSA from `Plan.program()` or `ComputeFunction.program(...)`.

    `str` gives the text, and notebooks show it as preformatted text. The text has no
    stable syntax, parser or round trip, and a hash of it is not a verification
    fingerprint. `save` writes the text after a header that names the Structax
    version and the plan fingerprint, for reference only.

    Attributes:
        source: The SSA text.

    Examples:
        >>> K = stx.diag(np.array([1.0, 2.0]), stx.positive_definite)
        >>> text = stx.plan(stx.solve(K, np.ones(2))).program()
        >>> print(repr(text))
        ProgramText(lines=11)
        >>> print(text.save("solve.ssa").read_text().splitlines()[:3])
        ['// structax ...', '// plan fingerprint: ...', '// checks omitted: use show_checks=True']
    """

    source: str
    _reference: Callable[[], tuple[str, str]] = field(compare=False)

    @cached_property
    def _header(self) -> str:
        version, fingerprint = self._reference()
        return f"// structax {version}\n// plan fingerprint: {fingerprint}\n"

    def __str__(self) -> str:
        return self.source

    def __repr__(self) -> str:
        return f"ProgramText(lines={len(self.source.splitlines())})"

    def _repr_html_(self) -> str:
        return f"<pre>{escape(self.source)}</pre>"

    def _repr_markdown_(self) -> str:
        fence = "```"
        while fence in self.source:
            fence += "`"
        return f"{fence}text\n{self.source}\n{fence}"

    def save(self, path: str | os.PathLike[str]) -> Path:
        """Write UTF-8 text with a reference header to any path and return it."""
        dest = Path(path)
        dest.write_text(self._header + self.source + "\n", encoding="utf-8")
        return dest


def format_program(
    program: Program,
    *,
    names: Sequence[str] | None = None,
    show_checks: bool = False,
    input_names: Sequence[str] | None = None,
    output_names: Sequence[str] | None = None,
) -> str:
    """Format numerical SSA, or include every check, diagnostic and region status.

    Optional names label symbolic input dimensions in order of first appearance.
    Axes tied by a contraction or a non-broadcast elementwise operation share a name.
    Repeated input labels receive numeric suffixes. Registers and region parameters
    skip names already used by inputs.
    """
    printer = ProgramPrinter(program.inputs, names, program.body, input_names=input_names)
    view = program_view(program, show_checks)
    labels = value_labels(output_names, len(program.results), "output")
    params = ", ".join(printer.typed(v, view) for v in program.inputs)
    header = f"program({params}) {{"
    sizes = printer.sizes | cost_symbol_bounds(program.body)
    if sizes:
        header += "  # " + ", ".join(
            f"{name}{'<=' if name == 'iters' else '='}{value}" for name, value in sizes.items()
        )
    lines = [header, *printer.body(view, "  ")]
    results = []
    for name, r in zip(labels, program.results, strict=True):
        result = printer.value(r.value)
        if show_checks:
            fields = [f"status={printer.value(r.status)}"]
            fields.extend(f"{k}={printer.value(v)}" for k, v in r.diagnostics)
            result = f"output({result}, {', '.join(fields)})"
        results.append(f"{name}={result}" if output_names is not None else result)
    lines.extend(["  return (" + ", ".join(results) + ")", "}"])
    return "\n".join(lines)


def format_region(region: Region) -> str:
    printer = ProgramPrinter((*region.captures, *region.params), body=region.body)
    view = _View(region.body, [(v, region.status) for v in region.results], {}, False)
    return printer.region(region, view)


def format_instruction(ins: Instruction) -> str:
    inputs = _unique(
        v for a in ins.inputs for v in ((a,) if isinstance(a, SymbolicValue) else a.captures)
    )
    printer = ProgramPrinter(inputs)
    return "\n".join(printer.body(_View((ins,), [(v, None) for v in ins.outputs], {}, True), ""))
