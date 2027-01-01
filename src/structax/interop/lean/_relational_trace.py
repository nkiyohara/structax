"""Typed SSA records and causal validation for relational proofs."""

import re
from dataclasses import dataclass
from typing import Literal

from ...errors import Unsupported
from ...ir.layout import InputSlot
from ._registers import shape_type

_ID_RE = re.compile(r"^[A-Za-z][A-Za-z0-9_]*$")
_WT_RE = re.compile(r"^\(?(-?[0-9]+)(?:\s*/\s*([1-9][0-9]*))?\)?$")
_VW_RE = re.compile(r"^(?:\.reshape|\.swap\s+[1-9][0-9]*\s+[1-9][0-9]*\s+[1-9][0-9]*)$")
_KW = frozenset(
    "abbrev admit axiom by def do else end false fun if import in inductive lemma let match "
    "namespace native_decide open sorry structure then theorem true where with".split()
)


def _req(cond: bool, msg: str) -> None:
    if not cond:
        raise Unsupported(msg)


def _ident(name: str, kind: str) -> str:
    _req(bool(_ID_RE.fullmatch(name)) and name not in _KW, f"Invalid {kind} {name!r}")
    return name


def _weight(w: str | None, name: str) -> str:
    m = _WT_RE.fullmatch(w.strip()) if w is not None else None
    _req(m is not None, f"Invalid rational weight {w!r} on step {name!r}")
    assert m is not None
    n, d = int(m.group(1)), int(m.group(2)) if m.group(2) else 1
    return f"({n} / {d})" if d != 1 else f"({n})"


@dataclass(frozen=True, slots=True)
class KernelEntry:
    name: str
    kind: Literal["factor", "solve", "diag_inv"]
    step: int
    regs: tuple[str, ...]
    sites: tuple[int, ...]
    guard: tuple[int, ...]
    shape: tuple[int, ...]
    ref_id: str = ""
    witness: str = ""
    substeps: tuple[int, ...] = ()


@dataclass(frozen=True, slots=True)
class ViewEntry:
    name: str
    kind: Literal["eye", "split", "stack", "cast"]
    step: int
    regs: tuple[str, ...]
    slots: tuple[str, ...]
    shapes: tuple[tuple[int, ...], ...]
    spec: str = ""


@dataclass(frozen=True, slots=True)
class ArithStep:
    name: str
    step: int
    kind: Literal["mul", "add", "scale", "trans", "conj"]
    operands: tuple[str, ...]
    shape: tuple[int, ...]
    weight: str | None = None
    guard_step: int | None = None


@dataclass(frozen=True, slots=True)
class PortSpec:
    name: str
    value_reg: str
    tested_reg: str
    finite_site: int
    prior: tuple[int, ...]
    guard: tuple[int, ...]
    status: tuple[int, ...]
    mask: tuple[int, ...]


@dataclass(frozen=True, slots=True)
class SSATrace:
    input_slots: tuple[InputSlot, ...]
    kernels: tuple[KernelEntry, ...]
    views: tuple[ViewEntry, ...]
    steps: tuple[ArithStep, ...]
    ports: tuple[PortSpec, ...]
    extra_sites: tuple[int, ...] = ()


def validate_trace(trace: SSATrace) -> tuple[dict[str, tuple[int, ...]], dict[str, int]]:
    """Validate kernel/view/step tables, distinct sites/witnesses, guards, and causal order."""
    _req(bool(trace.input_slots) and bool(trace.ports), "Trace needs input slots and output ports")
    shapes, rstep, rsites = dict[str, tuple[int, ...]](), dict[str, int](), dict[str, set[int]]()
    for i, sl in enumerate(trace.input_slots):
        _req(sl.index == i, f"Input slots must be 0..n-1, got {sl.index} at {i}")
        shape_type(sl.shape)
        shapes[f"in{i}"], rstep[f"in{i}"], rsites[f"in{i}"] = sl.shape, -1, set()
    seen_s, fmap, wits, seen_p = set[int](), dict[str, KernelEntry](), set[str](), set[str]()
    seen_st, def_s = set[int](), set(trace.extra_sites)

    def claim(site: int, who: str) -> None:
        _req(site >= 0 and site not in seen_s, f"Duplicate status site {site} ({who})")
        seen_s.add(site)

    def def_r(nm: str, sh: tuple[int, ...], sn: int, st: set[int]) -> None:
        _req(_ident(nm, "register") not in shapes, f"Duplicate register {nm!r}")
        shape_type(sh)
        shapes[nm], rstep[nm], rsites[nm] = sh, sn, set(st)

    def rd(nm: str, sn: int, who: str) -> tuple[tuple[int, ...], set[int]]:
        _req(nm in shapes, f"{who} reads undefined register {nm!r}")
        _req(rstep[nm] < sn, f"{who} at step {sn} reads future register {nm!r}")
        return shapes[nm], rsites[nm]

    def chk_g(g: tuple[int, ...], need: set[int], who: str) -> None:
        gs = set(g)
        _req(gs <= def_s, f"{who} guard has unknown/future sites {sorted(gs - def_s)}")
        _req(need <= gs, f"{who} guard missing upstream sites {sorted(need - gs)}")

    for es in trace.extra_sites:
        claim(es, "extra")
    for pt in trace.ports:
        _req(_ident(pt.name, "output port") not in seen_p, f"Duplicate output port {pt.name!r}")
        seen_p.add(pt.name)
        claim(pt.finite_site, pt.name)
    items: list[KernelEntry | ViewEntry | ArithStep] = [*trace.kernels, *trace.views, *trace.steps]
    for it in sorted(items, key=lambda e: e.step):
        sn = it.step
        _req(sn >= 0 and sn not in seen_st, f"Invalid or duplicate step {sn}")
        seen_st.add(sn)
        if isinstance(it, KernelEntry):
            _ident(it.name, f"{it.kind} kernel")
            exp = {"factor": 2, "diag_inv": 1, "solve": 0}[it.kind]
            _req(len(it.sites) == exp and len(it.regs) == 1, f"{it.kind} arity bad")
            for s in it.sites:
                claim(s, it.name)
            sh, up = rd(it.regs[0], sn, f"{it.kind} {it.name!r}")
            if it.kind == "factor":
                ok_f = _ident(it.witness, "factor witness") not in wits and it.name not in fmap
                _req(ok_f, f"Duplicate witness {it.witness!r}")
                _req(sh == it.shape and sh[0] == sh[1], f"Factor {it.name!r} needs square mat")
                wits.add(it.witness)
                fmap[it.name] = it
                chk_g(it.guard, up, f"Factor {it.name!r}")
                def_s.update(it.sites)
            elif it.kind == "solve":
                _req(it.ref_id in fmap and len(it.substeps) == 2, f"Solve {it.name!r} bad ref")
                fk, (ps, ls) = fmap[it.ref_id], it.substeps
                ok = fk.step < ps < ls < sn and fk.shape[0] == it.shape[0] and sh == it.shape
                _req(ok, f"Solve {it.name!r} bad order/shape")
                chk_g(it.guard, up | set(fk.guard) | set(fk.sites), f"Solve {it.name!r}")
                def_r(it.name, it.shape, sn, set(it.guard))
            else:
                _req(sh == (it.shape[0],) and it.shape[0] == it.shape[1], "DiagInv shape bad")
                def_s.update(it.sites)
                chk_g(it.guard, up | set(it.sites), f"DiagInv {it.name!r}")
                def_r(it.name, it.shape, sn, set(it.guard))
        elif isinstance(it, ViewEntry):
            _ident(it.name, f"{it.kind} view")
            rsh = [rd(r, sn, f"{it.kind} {it.name!r}") for r in it.regs]
            up_v = set().union(*(u for _, u in rsh)) if rsh else set()
            if it.kind == "eye":
                _req(not rsh and len(it.slots) == 1, "Eye expects 0 inputs, 1 slot")
            elif it.kind in ("split", "stack"):
                s0, s1 = it.shapes if it.kind == "split" else (rsh[0][0], rsh[1][0])
                tot = rsh[0][0] if it.kind == "split" else it.shapes[0]
                _req(tot == (s0[0] + s1[0], s0[1]) and s0[1] == s1[1], f"{it.kind} mismatch")
            else:
                _req(bool(_VW_RE.fullmatch(it.spec)), f"Invalid cast view {it.spec!r}")
            for sl_n, sh_v in zip(it.slots, it.shapes, strict=True):
                def_r(sl_n, sh_v, sn, up_v)
        else:
            ar = 2 if it.kind in ("mul", "add") else 1
            _req(len(it.operands) == ar, f"Step {it.name!r} expected {ar} operands")
            if it.kind == "scale":
                _weight(it.weight, it.name)
            _req(it.guard_step is None or sn < it.guard_step, f"Step {it.name!r} bad guard_step")
            ups = set().union(*(rd(o, sn, it.name)[1] for o in it.operands))
            def_r(it.name, it.shape, it.guard_step if it.guard_step is not None else sn, ups)
    for pt in trace.ports:
        _req(pt.value_reg in shapes and pt.tested_reg in shapes, f"Port {pt.name!r} undefined reg")
        _req(shapes[pt.value_reg] == shapes[pt.tested_reg], f"Port {pt.name!r} shape mismatch")
    return shapes, rstep
