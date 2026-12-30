"""Compositional relational-SSA verification prototype (Issue #143)."""

from __future__ import annotations

import re
import subprocess
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Literal, NamedTuple, TypeVar, Union

import numpy as np

from ... import checks
from ...errors import Unsupported
from ...ir import Builder, Output, Value
from ...ir import Program as IRProgram
from ...ir.layout import InputLayout, InputSlot
from ...kernels.cost import Poly
from ._block import _factor_tests
from ._kernel import Factors, Graph, _size, _sizes, _static, require, row_slice, row_stack
from ._kronecker import _ROW, _casts, _moved
from ._kronecker import _leaves as _scalar_leaves
from ._registers import Registers, ir_header, real_weight, shape_type
from ._solve_gates import _metrics, _starts_ok, divisor_test, result_gates
from ._tensor import _shape as _ir_shape

_T = TypeVar("_T")
_AXIOMS = ("propext", "Classical.choice", "Quot.sound")
_ID_RE = re.compile(r"^[A-Za-z][A-Za-z0-9_]*$")
_WT_RE = re.compile(r"^\(?(-?[0-9]+)(?:\s*/\s*([1-9][0-9]*))?\)?$")
_VW_RE = re.compile(r"^(?:\.reshape|\.swap\s+[1-9][0-9]*\s+[1-9][0-9]*\s+[1-9][0-9]*)$")
_KW = frozenset(
    "abbrev admit axiom by def do else end false fun if import in inductive lemma let match "
    "namespace native_decide open sorry structure then theorem true where with".split()
)
_REAL = (np.dtype("float32"), np.dtype("float64"))
_AX_OPS = frozenset(
    "matmul mul add neg conj transpose getitem concatenate reshape moveaxis guard constant "
    "zeros eye".split()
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


def _psh(v: Value) -> tuple[int, ...]:
    _req(bool(sh := _ir_shape(v)) and all(c > 0 for c in sh), f"Expected positive shape, got {sh}")
    return sh


InputMatrix = NamedTuple("InputMatrix", [("slot", int), ("rows", int), ("cols", int)])
InputDiag = NamedTuple("InputDiag", [("slot", int), ("size", int)])
KronOp = NamedTuple("KronOp", [("left", InputMatrix), ("right", InputMatrix)])
UpdateOp = NamedTuple(
    "UpdateOp", [("base", "OpNode"), ("left", InputMatrix), ("right", InputMatrix)]
)
BlockOp = NamedTuple(
    "BlockOp", [("a", "OpNode"), ("b", InputMatrix), ("c", InputMatrix), ("d", "OpNode")]
)
BlockDiagOp = NamedTuple("BlockDiagOp", [("a", "OpNode"), ("d", "OpNode")])
OpNode = Union[InputMatrix, InputDiag, UpdateOp, BlockOp, BlockDiagOp, KronOp]
SolveGoal = NamedTuple(
    "SolveGoal", [("operator", OpNode), ("rhs_slot", int), ("rows", int), ("cols", int)]
)


class ActionGoal(NamedTuple):
    operator: KronOp
    operand_slot: int
    in_rows: int
    out_rows: int
    cols: int


SharedSolveGoal = NamedTuple("SharedSolveGoal", [("operator", OpNode), ("rhs_action", ActionGoal)])
Goal = Union[SolveGoal, ActionGoal, SharedSolveGoal]


def op_dim(n: OpNode) -> int:
    if isinstance(n, InputMatrix):
        _req(n.rows == n.cols, "Expected square matrix")
        return n.rows
    if isinstance(n, InputDiag):
        return n.size
    if isinstance(n, UpdateOp):
        return op_dim(n.base)
    _req(isinstance(n, (BlockOp, BlockDiagOp)), "KronOp is not a square solve operator")
    assert isinstance(n, (BlockOp, BlockDiagOp))
    return op_dim(n.a) + op_dim(n.d)


def op_slots(n: OpNode) -> set[int]:
    if isinstance(n, (InputMatrix, InputDiag)):
        return {n.slot}
    if isinstance(n, UpdateOp):
        return op_slots(n.base) | {n.left.slot, n.right.slot}
    if isinstance(n, BlockOp):
        return op_slots(n.a) | {n.b.slot, n.c.slot} | op_slots(n.d)
    if isinstance(n, BlockDiagOp):
        return op_slots(n.a) | op_slots(n.d)
    return {n.left.slot, n.right.slot}


def goal_slots(g: Goal) -> set[int]:
    if isinstance(g, SolveGoal):
        return op_slots(g.operator) | {g.rhs_slot}
    s = {g.operand_slot} if isinstance(g, ActionGoal) else goal_slots(g.rhs_action)
    return op_slots(g.operator) | s


def _gsh(g: Goal) -> tuple[int, int]:
    if isinstance(g, SolveGoal):
        return g.rows, g.cols
    return (g.out_rows, g.cols) if isinstance(g, ActionGoal) else _gsh(g.rhs_action)


def _in_mat(r: int, c: int, slot: int, env: str = "rho σ") -> str:
    return f"toMat ({env} (s := rect {r} {c}) (reg inputs {slot}))"


def render_op_matrix(n: OpNode, env: str = "rho σ") -> str:
    """Render the independent Lean matrix expression of `n` over `inputs`."""
    _r = lambda x: render_op_matrix(x, env)  # noqa: E731
    if isinstance(n, InputMatrix):
        return f"({_in_mat(n.rows, n.cols, n.slot, env)})"
    if isinstance(n, InputDiag):
        e = f"({env} (s := ⟨{n.size}, none⟩) (reg inputs {n.slot})) i 0"
        return f"(Matrix.diagonal (fun i : Fin {n.size} => {e}))"
    if isinstance(n, UpdateOp):
        return f"({_r(n.base)} + {_r(n.left)} * {_r(n.right)})"
    if isinstance(n, BlockOp):
        return f"(Block.blocks {_r(n.a)} {_r(n.b)} {_r(n.c)} {_r(n.d)})"
    if isinstance(n, BlockDiagOp):
        return f"(Block.blocks {_r(n.a)} 0 0 {_r(n.d)})"
    return f"(KroneckerPencil.kron {_r(n.left)} {_r(n.right)})"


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


def _port_leaves(
    graph: Graph, v: Value, cols: tuple[int, ...], sids: dict[Value, int], fin: Value
) -> list[int]:
    if _starts_ok(graph, v, cols):
        return []
    ok_s = _ir_shape(v) in ((), cols) and v.dtype == np.dtype("int32")
    require(ok_s and v.per_column == (bool(v.shape) or v is fin), "status scope")
    if v in sids:
        return [sids[v]]
    ins = graph.defs.get(v)
    if not cols and ins is not None and ins.op == "max":
        (sc,) = graph.read(v, "max", 1)
        require(sc is fin, "a reduction of the final scalar test")
        return _port_leaves(graph, sc, cols, sids, fin)
    lhs, rhs = graph.read(v, "maximum", 2)
    require(bool(v.shape) == bool(lhs.shape or rhs.shape), "column-preserving joins")
    return _port_leaves(graph, lhs, cols, sids, fin) + _port_leaves(graph, rhs, cols, sids, fin)


def encode_program(
    program: IRProgram,
    *,
    input_slots: tuple[InputSlot, ...] | None = None,
    layout: InputLayout | None = None,
) -> SSATrace:
    """Lower a real `structax.ir.Program` into `SSATrace` via shipped `Graph` matchers."""
    ins_p = program.inputs
    _req(bool(ins_p) and bool(program.results), "Program needs inputs and results")
    _req(all(i.outputs for i in program.body), "Leftover zero-output instruction")
    slots = input_slots or tuple(InputSlot(i, _psh(v), v.dtype) for i, v in enumerate(ins_p))
    dt, i32 = slots[0].dtype, np.dtype("int32")
    _req(len(slots) == len(ins_p) and dt in _REAL, "Input slots/dtype mismatch")
    _req(all(s.dtype == dt for s in slots), "Expected one real dtype")
    for i, (v, sl) in enumerate(zip(ins_p, slots, strict=True)):
        _req(_psh(v) == sl.shape and v.dtype == sl.dtype, f"Input {i} mismatch")
    graph, body, ins_s = Graph(program), program.body, set(ins_p)
    sl_ok = all(
        not v.repeats and (v.source is None or i.op == "guard") for v, i in graph.defs.items()
    )
    require(sl_ok, "a straight-line program")
    step_of = {v: -1 for v in ins_p}
    step_of.update({o: i for i, ins in enumerate(body) for o in ins.outputs})
    readers = Counter(x for i in body for x in i.inputs)
    for r in program.results:
        readers.update(r.leaves())

    def anc(root: Value) -> set[Value]:
        seen, stk = set[Value](), [root]
        while stk:
            if (c := stk.pop()) not in seen:
                seen.add(c)
                stk.extend(graph.defs[c].inputs if c in graph.defs else ())
        return seen

    def chk_node(v: Value, is_ax: bool) -> None:
        ins = graph.defs[v]
        st, op = dict(ins.static), ins.op
        if op == "constant":
            _req(isinstance(st.get("dtype"), np.dtype), "Constant missing dtype")
        elif op == "zeros":
            _req(_sizes(st.get("shape")) == _ir_shape(v), "Zeros shape mismatch")
        elif is_ax:
            _req(op in _AX_OPS, f"Unsupported residual op {op!r}")
            if op == "getitem" and st.get("index") != _ROW:
                row_slice(graph, v, ins.inputs[0])
            elif op == "concatenate":
                _req(type(st.get("axis")) is int and st["axis"] == 0, "Residual bad concat axis")
            elif op == "eye":
                _req((n := _size(st.get("n")), n) == _psh(v), "Residual eye shape mismatch")
        elif op in ("max", "min", "sum", "all", "any") and "axis" in st:
            av = st["axis"]
            ok = type(av) is int or (type(av) is tuple and all(type(x) is int for x in av))
            _req(ok, f"Predicate {op} non-int axis")

    def audit_diag(rec: Output, raw_s: Value, cmp_v: Value) -> set[Value]:
        nms = ("backward_error", "residual_norm", "rhs_norm")
        _req(tuple(nm for nm, _ in rec.diagnostics) == nms, "Bad solve diagnostics")
        d_outs = tuple(v for _, v in rec.diagnostics)
        bem = graph.defs.get(d_outs[0])
        _req(bem is not None and bem.op == "backward_error_metrics", "Bad backward_error_metrics")
        assert bem is not None
        _req(bem.outputs == d_outs and len(bem.inputs) in (3, 4), "Bad backward_error_metrics")
        ax, x_arg, b_arg = bem.inputs[:3]
        lo_arg = bem.inputs[3] if len(bem.inputs) == 4 else None
        sol_anc, k_ops, s_dep = anc(raw_s), {"lu", "solve_triangular", "div"}, set[Value]()
        b_clean = not any(graph.defs[u].op in k_ops for u in anc(b_arg) if u in graph.defs)
        b_ok = b_arg is not raw_s and b_arg in sol_anc and b_clean and _psh(b_arg) == _psh(raw_s)
        _req(b_ok and x_arg is (ax if lo_arg is None else raw_s), "Residual must bind solve/RHS")
        _req(ax in graph.defs and ax not in (b_arg, raw_s), "Bad residual reapplication")
        shipped = layout is not None and hasattr(getattr(layout.tree, "operator", None), "operand")
        if shipped:
            assert layout is not None
            _req(_metrics(graph, program, layout, raw_s, b_arg, rec, cmp_v) is ax, "Residual bad")
        else:
            in_m = (ax, raw_s, b_arg, *((lo_arg,) if lo_arg is not None else ()))
            with Builder(in_m, default_dtype=dt) as tr_m:
                m_ref = checks.backward_error_metrics(ax, raw_s, b_arg, lo_arg)
                v_ref = m_ref[0] <= checks.solve_tolerance(int(raw_s.shape[0]), dt)
            graph.match(tr_m, (*zip(m_ref, d_outs, strict=True), (v_ref, cmp_v)))
        for v in sol_anc - ins_s - {raw_s}:
            va = anc(v)
            if b_arg in va or any(graph.defs[u].op in k_ops for u in va if u in graph.defs):
                s_dep.add(v)
        ax_n, stk, saw_raw = set[Value](), [ax], False
        while stk:
            if (cur := stk.pop()) is raw_s:
                saw_raw = True
            elif cur not in ins_s and cur not in ax_n:
                _req(cur not in s_dep and cur in graph.defs, "Residual must read returned solve")
                chk_node(cur, True)
                ax_n.add(cur)
                stk.extend(graph.defs[cur].inputs)
        _req(saw_raw, "Residual reapplication does not read returned solve register")
        lo_n = anc(lo_arg) - ins_s if lo_arg is not None else set[Value]()
        if lo_n and not shipped:
            _req(lo_n.isdisjoint(s_dep | {raw_s}), "Norm lower bound depends on solve")
            for v in lo_n:
                chk_node(v, False)
        return {v for v in ax_n | lo_n | set(d_outs) | {cmp_v} if v in graph.defs} - sol_anc

    prim_recs, kept_recs = list[tuple[Output, Value]](), list[tuple[Output, Value]]()
    for r in program.results:
        _req(isinstance(r, Output) and isinstance(r.value, Value), "Expected Value output")
        assert isinstance(r.value, Value)
        if (ri := graph.defs.get(r.value)) is not None and ri.op == "where":
            _req(not kept_recs, "Primary outputs must precede kept factor records")
            prim_recs.append((r, r.value))
        else:
            kept_recs.append((r, r.value))
    _req(bool(prim_recs), "Program output missing safety mask")
    gates_l = [result_gates(graph, r, _psh(rv), dt) for r, rv in prim_recs]
    diag_vals, res_sites, port_subjs = set[Value](), list[Value](), list[Value]()
    for (rec, rv), gt in zip(prim_recs, gates_l, strict=True):
        subj = gt.subject
        _req(_psh(subj) == _psh(rv), "Output subject shape mismatch")
        if rec.diagnostics:
            _req(bool(subj.guards), "Missing residual check guard")
            raw_s, rs = graph.unguard(subj), subj.guards[-1]
            _req(_psh(raw_s) == _psh(rv), "Unguarded subject shape mismatch")
            (cmp_v,) = graph.read(rs, "check", 1, otherwise=2)
            d_only = audit_diag(rec, raw_s, cmp_v) | {rs}
            res_sites.append(rs)
            diag_vals.update(d_only)
            graph.used.update(d_only)
            subj = raw_s
        port_subjs.append(subj)

    casts = _casts(program, matched=frozenset(diag_vals))
    _req(casts.keys().isdisjoint(ins_p), "Casts cannot alias inputs")
    graph.used.update(cast_steps := _moved(casts))
    sids: dict[Value, int] = {}

    def assign(v: Value) -> int:
        _req(v not in sids, "Duplicate status site binding")
        sids[v] = len(sids) + 1
        return sids[v]

    tris = [i for i in body if i.op == "solve_triangular"]
    p2ps = [i for i in body if i.op == "pivots_to_permutation"]
    st_f = {"lower": True, "orientation": "plain", "unit": True}
    st_b = {"lower": False, "orientation": "plain", "unit": False}
    gds_in, slc = dict[Value, list[Value]](), dict[Value, list[tuple[int, int, int, Value]]]()
    for idx, ins in enumerate(body):
        _req(bool(ins.outputs), "Leftover zero-output instruction")
        ov = ins.outputs[0]
        if ins.op == "guard":
            gds_in.setdefault(ins.inputs[0], []).append(ov)
        elif ov not in diag_vals and ov not in graph.used and ins.op == "getitem":
            if dict(ins.static).get("index") != _ROW:
                slc.setdefault(ins.inputs[0], []).append(
                    (*row_slice(graph, ov, ins.inputs[0]), idx, ov)
                )
    spl: dict[int, tuple[Value, tuple[int, int, int, Value], tuple[int, int, int, Value]]] = {}
    for src, bkt in slc.items():
        _req(len(bkt) == 2, f"Expected paired row slices, got {len(bkt)}")
        (a0, e0, i0, _), (a1, e1, i1, _) = bkt
        n0 = _psh(src)[0]
        _req((a0 == 0 and e0 == a1 and e1 == n0) or (a1 == 0 and e1 == a0 and e0 == n0), "Split")
        spl[min(i0, i1)] = (src, bkt[0], bkt[1])

    vreg: dict[Value, str] = {v: f"in{i}" for i, v in enumerate(program.inputs)}
    zvals, cnt = set[Value](), dict[str, int]()
    kernels, views, steps = list[KernelEntry](), list[ViewEntry](), list[ArithStep]()
    gd_lu: dict[Value, tuple[str, Value, Value, Value]] = {}
    drow: dict[Value, tuple[str, Value]] = {}
    kept_ok: dict[Value, frozenset[Value]] = {}
    umap: dict[str, Literal["scale", "conj", "trans"]] = {
        "neg": "scale",
        "conj": "conj",
        "transpose": "trans",
    }

    def fresh(p: str) -> str:
        cnt[p] = cnt.get(p, 0) + 1
        return f"{p}{cnt[p] - 1}"

    def reg(v: Value) -> str:
        _req(v in vreg, "Instruction reads unencoded register")
        return vreg[v]

    def gtuple(gs: tuple[Value, ...]) -> tuple[int, ...]:
        _req(all(g in sids for g in gs), "Guard references unverified site")
        return tuple(sorted({sids[g] for g in gs}))

    for idx, ins in enumerate(body):
        if all(o in diag_vals for o in ins.outputs):
            continue
        out, op = ins.outputs[0], ins.op
        if out in casts:
            cs, vreg[out] = casts[out], (nm := fresh("cast"))
            ve = ViewEntry(nm, "cast", idx, (reg(cs.source),), (nm,), (_psh(out),), cs.view)
            views.append(ve)
        elif idx in spl:
            src, (a0, e0, _, v0), (a1, e1, _, v1) = spl[idx]
            cw, sp = _psh(src)[1], fresh("split")
            slt, sht = (f"{sp}_u", f"{sp}_l"), ((e0 - a0, cw), (e1 - a1, cw))
            views.append(ViewEntry(sp, "split", idx, (reg(src),), slt, sht, f"{a0},{a1}"))
            vreg[v0], vreg[v1] = slt
        elif op == "lu":
            _req(not ins.static and len(ins.inputs) == 1 and len(ins.outputs) == 2, "Bad lu op")
            (core,), (pk, piv) = ins.inputs, ins.outputs
            sh = _psh(core)
            _req(len(sh) == 2 and sh[0] == sh[1] and core.dtype == dt, "LU needs square real mat")
            maps, gds = [i.outputs[0] for i in p2ps if i.inputs == (piv,)], gds_in.get(pk, [])
            _req(len(maps) == 1 and len(gds) == 1, "One row map and one guarded copy per LU")
            rows, gd = maps[0], gds[0]
            ok_m = graph.read(rows, "pivots_to_permutation", 1) == (piv,)
            ok_p = graph.unguard(gd) is pk and pk.dtype == gd.dtype == dt and _psh(pk) == _psh(gd)
            ok_r = piv.dtype == rows.dtype == i32 and _psh(piv) == _psh(rows) == (sh[0],)
            ok_a = ok_m and ok_p and _psh(pk) == sh and bool(gd.guards) and ok_r
            _req(ok_a and readers[pk] == 2 and readers[piv] == 1, "Bad LU wiring")
            fs, skip_g = gd.guards[-1], set(gd.guards) | set(core.guards) | set(res_sites)
            fws = [i.outputs[0] for i in tris if i.inputs[:1] == (gd,) and _static(i, st_f)]
            bks = [i.outputs[0] for y in fws for i in tris if i.inputs == (gd, y)]
            cp = [s for b in bks for g in gds_in.get(b, ()) for s in g.guards if s not in skip_g]
            fn = fresh("f")
            _req(bool(cp), f"LU factor {fn} missing pivot check site")
            _factor_tests(graph, Factors(core, pk, pk, gd, gd, rows, None), fs, cp[0])
            graph.used.update(ins.outputs)
            s_fs, s_ps = assign(fs), assign(cp[0])
            gd_lu[gd] = (fn, rows, fs, cp[0])
            wi, fg = sum(1 for k in kernels if k.kind == "factor"), gtuple(core.guards)
            ke = KernelEntry(fn, "factor", idx, (reg(core),), (s_fs, s_ps), fg, sh, "", f"wF{wi}")
            kernels.append(ke)
            up = frozenset(s for s in core.guards if s in sids)
            kept_ok[rows], kept_ok[gd] = up, up | {fs}
            if core not in ins_s:
                kept_ok[core] = up
        elif op == "solve_triangular" and dict(ins.static).get("lower"):
            gd, perm = graph.read(out, "solve_triangular", 2, **st_f)
            _req(gd in gd_lu, "solve_triangular must read guarded LU factor")
            fn, f_rows, f_fs, f_ps = gd_lu[gd]
            rhs, r_in = graph.read(perm, "gather", 2)
            _req(r_in is f_rows, "gather must read pivots_to_permutation of the same LU")
            bks = [i.outputs[0] for i in tris if i.inputs == (gd, out)]
            _req(len(bks) == 1, "Expected one upper solve_triangular per lower solve")
            _req(graph.read(bks[0], "solve_triangular", 2, **st_b) == (gd, out), "Bad upper solve")
            sol, rsh, bk = graph.guarded_result(bks[0]), _psh(rhs), bks[0]
            ok_u = readers[perm] == readers[out] == readers[bk] == 1
            ok_s = len(rsh) == 2 and all(v.dtype == dt and _psh(v) == rsh for v in (perm, out, bk))
            _req(ok_u and {f_fs, f_ps} <= set(sol.guards) and ok_s, "Bad LU solve")
            vreg[sol], sg, ps = (nm := fresh("sol")), gtuple(sol.guards), step_of[f_rows]
            ke = KernelEntry(nm, "solve", step_of[sol], (reg(rhs),), (), sg, rsh, fn, "", (ps, idx))
            kernels.append(ke)
        elif op == "div":
            rhs, row = graph.read(out, "div", 2)
            (prot,) = graph.read(row, "getitem", 1, index=_ROW)
            gd = graph.guarded_result(out)
            _req(bool(gd.guards), "Diagonal division missing divisor guard")
            if row not in drow:
                pi = graph.defs.get(prot)
                _req(pi is not None and pi.op == "where", "Expected protected divisor")
                assert pi is not None
                dv, sk = pi.inputs[1], set(rhs.guards) | set(pi.inputs[1].guards) | set(res_sites)
                cands = [s for s in gd.guards if s not in sk]
                _req(bool(cands), "Diagonal division missing divisor guard")
                divisor_test(graph, dv, prot, cands[-1])
                s_ds, dn, sz = assign(cands[-1]), fresh("dinv"), _psh(dv)[0]
                dg = tuple(sorted({*gtuple(dv.guards), s_ds}))
                ke = KernelEntry(dn, "diag_inv", step_of[row], (reg(dv),), (s_ds,), dg, (sz, sz))
                kernels.append(ke)
                drow[row] = (dn, cands[-1])
            dn, ds = drow[row]
            rsh = _psh(rhs)
            ok_d = ds in gd.guards and rhs.dtype == out.dtype == dt and len(rsh) == 2
            _req(ok_d and _psh(row) == (rsh[0], 1), "Bad div")
            vreg[gd] = nm = fresh("s")
            steps.append(ArithStep(nm, idx, "mul", (dn, reg(rhs)), _psh(gd), None, step_of[gd]))
        elif out in cast_steps or out in graph.used:
            continue
        elif op == "eye":
            graph.read(out, "eye", 0, dtype=dt, n=(nr := dict(ins.static).get("n")))
            ns, vreg[out] = _size(nr), (nm := fresh("eye"))
            views.append(ViewEntry(nm, "eye", idx, (), (nm,), ((ns, ns),)))
        elif op == "zeros" and out.dtype == dt:
            graph.read(out, "zeros", 0, dtype=dt, shape=(sr := dict(ins.static).get("shape")))
            _req(_sizes(sr) == _psh(out), "zeros shape mismatch")
            zvals.add(out)
        elif op == "concatenate":
            u, lo = row_stack(graph, out)
            vreg[out] = nm = fresh("stack")
            views.append(ViewEntry(nm, "stack", idx, (reg(u), reg(lo)), (nm,), (_psh(out),)))
        elif op in ("matmul", "add"):
            a, b = graph.read(out, op, 2)
            if op == "add" and (b in zvals or a in zvals):
                keep, drop = (a, b) if b in zvals else (b, a)
                _req(_psh(keep) == _psh(drop) == _psh(out), "Zero-fold shape mismatch")
                vreg[out] = reg(keep)
            else:
                vreg[out] = nm = fresh("s")
                ak: Literal["mul", "add"] = "mul" if op == "matmul" else "add"
                steps.append(ArithStep(nm, idx, ak, (reg(a), reg(b)), _psh(out)))
        elif op == "mul":
            a, b = graph.read(out, "mul", 2)
            cv, xv = (a, b) if (not a.shape and a in graph.defs) else (b, a)
            _req(cv.dtype == dt, "Scalar multiplier dtype mismatch")
            w, vreg[out] = real_weight(graph.literal(cv, cv.dtype), dt), (nm := fresh("s"))
            steps.append(ArithStep(nm, idx, "scale", (reg(xv),), _psh(out), w))
        elif op in umap:
            (a,) = graph.read(out, op, 1)
            _req(op != "transpose" or len(_psh(a)) == 2, "Only 2D transpose supported")
            uw, vreg[out] = ("(-1)" if op == "neg" else None), (nm := fresh("s"))
            steps.append(ArithStep(nm, idx, umap[op], (reg(a),), _psh(out), uw))
        elif op == "guard":
            vreg[out] = reg(graph.unguard(out))

    extra_sids = tuple(assign(rs) for rs in res_sites)
    for gt in gates_l:
        assign(gt.final)
    known_s = frozenset(sids)
    for kr, kv in kept_recs:
        _req(not kr.diagnostics and kv in kept_ok, "Unexpected or duplicate kept factor record")
        _req(_scalar_leaves(graph, kr.status, known_s) == kept_ok.pop(kv), "Kept status mismatch")
    _req(not kept_ok, "Missing kept factor result records")

    ports: list[PortSpec] = []
    for i, (gt, subj) in enumerate(zip(gates_l, port_subjs, strict=True)):
        cols, fin = _ir_shape(gt.reported), gt.final
        vs_4 = ((gt.prior,), gt.guarded.guards, (gt.reported,), (gt.mask,))
        p_t = tuple(
            tuple(sorted({s for v in vs for s in _port_leaves(graph, v, cols, sids, fin)}))
            for vs in vs_4
        )
        ei = graph.defs[graph.defs[graph.defs[graph.defs[fin].inputs[0]].inputs[1]].inputs[1]]
        tv = graph.defs[ei.inputs[0]].inputs[0] if ei.op == "all" else ei.inputs[0]
        tv = subj if (tv is gt.subject and subj is not gt.subject) else tv
        ports.append(PortSpec(f"out{i}", reg(subj), reg(tv), sids[fin], *p_t))
    try:
        graph.close()
    except Unsupported as exc:
        raise Unsupported(f"Unused/leftover instruction: {exc}") from exc
    kernels.sort(key=lambda k: k.step)
    trace = SSATrace(slots, tuple(kernels), tuple(views), tuple(steps), tuple(ports), extra_sids)
    validate_trace(trace)
    return trace


class FactorHint(NamedTuple):
    tag: str
    solve_id: str
    all_cols: bool = False


class DiagHint(NamedTuple):
    tag: str
    inv_id: str
    mul_reg: str
    all_cols: bool = False


class WoodburyHint(NamedTuple):
    tag: str
    eye_id: str
    regs: tuple[str, str, str, str, str, str]
    base_u: SolveHint
    base_b: SolveHint
    core: SolveHint
    all_cols: bool = False
    neg_left_from: str | None = None


class SchurHint(NamedTuple):
    tag: str
    split_id: str
    stack_id: str
    regs: tuple[str, str, str, str, str, str]
    coupling: SolveHint
    forward: SolveHint
    schur: SolveHint
    all_cols: bool = False
    schur_reg: str | None = None
    a_reg: str | None = None


class BlockDiagHint(NamedTuple):
    tag: str
    split_id: str
    stack_id: str
    upper: SolveHint
    lower: SolveHint


KronActionHint = NamedTuple(
    "KronActionHint",
    [("tag", str), ("regs", tuple[str, str, str]), ("casts", tuple[str, str, str])],
)


SolveHint = Union[FactorHint, DiagHint, WoodburyHint, SchurHint, BlockDiagHint]
OutputHint = Union[SolveHint, KronActionHint]
OutputBundle = NamedTuple(
    "OutputBundle", [("goal", Goal), ("port_name", str), ("derivation", OutputHint)]
)


def emit_certificate(trace: SSATrace, outputs: tuple[OutputBundle, ...]) -> str:
    """Emit a self-contained Lean 4 certificate from independent query, audited trace, and hints."""
    shapes, rstep = validate_trace(trace)
    _req(len(outputs) == len(trace.ports), "Output bundles must match trace output ports")
    header = ir_header(trace.input_slots, "IR.Relational", "IR.Relational")
    dt: np.dtype[np.float64] = np.dtype(np.float64)
    extras = [p for vw in trace.views for p in zip(vw.slots, vw.shapes, strict=True)]
    extras.extend((k.name, k.shape) for k in trace.kernels if k.kind != "factor")
    eidx, kmap = {nm: i for i, (nm, _) in enumerate(extras)}, {k.name: k for k in trace.kernels}
    vmap, amap = {v.name: v for v in trace.views}, {a.name: a for a in trace.steps}
    in_s = [(f"in{s.index}", s.shape) for s in trace.input_slots]
    env = {nm: Value(tuple(Poly.constant(d) for d in sh), dt) for nm, sh in (*extras, *in_s)}
    regs = Registers(list(env.values()), "startScope")
    for st in trace.steps:
        val = Value(tuple(Poly.constant(d) for d in st.shape), dt)
        ops = " ".join(regs.ref(env[o]) for o in st.operands)
        w = _weight(st.weight, st.name) if st.kind == "scale" else ""
        regs.bind(val, f".scale {w} {ops}" if st.kind == "scale" else f".{st.kind} {ops}")
        env[st.name] = val
    ex_sh = ", ".join(shape_type(sh) for _, sh in extras)
    s0 = f"def extraScope : List Shape := [{ex_sh}]\n"
    prog_src = s0 + "def startScope : List Shape := extraScope ++ inputs\n"
    prog_src += regs.region("program", "finished", typed=True)
    used, tags, defs = set[str](), set[str](), list[str]()
    wits, eyes, fac_defs, diag_owner = (dict[str, str]() for _ in range(4))
    casts, kerns = list[tuple[str, str]](), list[tuple[str, str]]()
    sc, pr = "startScope finished", "program.run σ"
    _s = lambda st: "[" + ", ".join(f"⟨{s}⟩" for s in st) + "]"  # noqa: E731
    _c = lambda ex: f"(by decide +kernel : {ex} = true)"  # noqa: E731
    ddef = lambda nm, ty, b: defs.append(f"def {nm} : {ty} := ⟨{b}⟩")  # noqa: E731

    def sref(nm: str) -> str:
        _req(nm in eidx, f"Expected start-scope slot, got {nm!r}")
        return f"(reg startScope {eidx[nm]})"

    def fref(nm: str) -> str:
        _req(nm in env, f"Undefined register {nm!r}")
        return regs.ref(env[nm], "finished")

    def rhs_rw(pid: str, ref: str, rg: str) -> list[str]:
        if rg not in eidx:
            return []
        eq = f"toMat ({pr} {ref}) = toMat (σ {sref(rg)})"
        return [f"  have {pid}_rhs : {eq} := rfl\n  rw [{pid}_rhs] at {pid}"]

    def utag(t: str) -> str:
        _req(_ident(t, "derivation tag") not in tags, f"Duplicate derivation tag {t!r}")
        tags.add(t)
        return t

    def get(tbl: dict[str, _T], key: str, kind: str) -> _T:
        _req(key in tbl and getattr(tbl[key], "kind") == kind, f"Unknown {kind} {key!r}")
        return tbl[key]

    def mark(*names: str) -> None:
        for nm in names:
            if nm in amap and nm not in used:
                used.add(nm)
                mark(*amap[nm].operands)

    def ensure_fac(fk: KernelEntry) -> str:
        if fk.name not in fac_defs:
            a = f"{fref(fk.regs[0])}, {fk.step}, ⟨{fk.sites[0]}⟩, ⟨{fk.sites[1]}⟩, {_s(fk.guard)}"
            ddef(fd := f"fk_{fk.name}", f"FactorStep finished {fk.shape[0]}", a)
            fac_defs[fk.name] = fd
        return fac_defs[fk.name]

    def info(d: OutputHint) -> tuple[str, set[int], list[str]]:
        if isinstance(d, FactorHint):
            sk = get(kmap, d.solve_id, "solve")
            fk = get(kmap, sk.ref_id, "factor")
            od = [f"fk_{fk.name}", f"u_{d.tag}"]
            return sk.name, set(sk.guard) | set(fk.guard) | set(fk.sites), od
        if isinstance(d, DiagHint):
            dk = get(kmap, d.inv_id, "diag_inv")
            return d.mul_reg, set(dk.guard) | set(dk.sites), [f"d_{d.tag}"]
        if isinstance(d, WoodburyHint):
            (_, cu, du), (_, cb, _), (_, cc, _) = info(d.base_u), info(d.base_b), info(d.core)
            return d.regs[5], cu | cb | cc, (du if d.neg_left_from else [f"w_{d.tag}", *du])
        if isinstance(d, SchurHint):
            (_, ck, _), (_, cf, _), (_, cs, ds) = info(d.coupling), info(d.forward), info(d.schur)
            od = [f"sc_{d.tag}", *([] if d.schur_reg else ds)]
            return get(vmap, d.stack_id, "stack").slots[0], ck | cf | cs, od
        if isinstance(d, BlockDiagHint):
            (_, cu, du), (_, cl, dl) = info(d.upper), info(d.lower)
            return get(vmap, d.stack_id, "stack").slots[0], cu | cl, [f"bd_{d.tag}", *du, *dl]
        return get(vmap, d.casts[2], "cast").slots[0], set(), [f"kr_{d.tag}"]

    def split_stack(sp_id: str, st_id: str, tag: str, dn: str):
        sp, st = get(vmap, sp_id, "split"), get(vmap, st_id, "stack")
        used.update((sp.name, st.name))
        mark(*sp.regs, *st.regs)
        f0, f1 = (int(x) for x in sp.spec.split(",")) if "," in sp.spec else (0, sp.shapes[0][0])
        a = f"{fref(sp.regs[0])}, {sref(sp.slots[0])}, {sref(sp.slots[1])}, {f0}, {f1}, {sp.step}"
        st_s = f"⟨{fref(st.regs[0])}, {fref(st.regs[1])}, {sref(st.slots[0])}, {st.step}⟩"
        hs, hst = f"hSplit_{tag}", f"hStack_{tag}"
        casts.append((hs, f"{dn}.rhsSplit.Holds σ ({pr})"))
        casts.append((hst, f"{dn}.outStack.Holds σ ({pr})"))
        return sp, st, f"⟨{a}⟩", st_s, hs, hst

    def eq_lem(nm: str, sh: str, rg: str, ex: str, eq: str, evs: list[tuple[str, str]], sp: str):
        he = f"holds_eq (M := machine) (s := {sh}) (r := {rg}) (e := {ex}) holds"
        pf = "congrFun (congrFun (program.eval_expand σ)"
        ev = [f"    have hE{i} := {pf} ({s0})) {r0}" for i, (s0, r0) in enumerate(evs)]
        hs = ", ".join(f"hE{i}" for i in range(len(evs)))
        h1 = f"  have {nm} : {eq} := by\n    have h := {he} (by decide +kernel)"
        return [h1, *ev, f"    simpa [{sp}, {hs}] using h"]

    def emit_s(d: SolveHint, cone: str, j_e: str) -> tuple[list[str], str, str]:
        tag, pid = utag(d.tag), f"hSol_{d.tag}"
        if isinstance(d, FactorHint):
            sk = get(kmap, d.solve_id, "solve")
            fk = get(kmap, sk.ref_id, "factor")
            used.update((fk.name, sk.name))
            mark(fk.regs[0], sk.regs[0])
            fd, ud, (r, c), (ps, ls) = ensure_fac(fk), f"u_{tag}", sk.shape, sk.substeps
            uf = f"{sref(sk.name)}, {fref(sk.regs[0])}, {ps}, {ls}, {sk.step}, {_s(sk.guard)}"
            ddef(ud, f"SolveStep {sc} {r} {c}", uf)
            w = fk.witness
            wits.setdefault(w, f"Factorization {r} ℝ")
            bd = f"{w}.Substitutes ⟨y, toMat (σ {ud}.slot)⟩ (toMat ({pr} {ud}.rhs))"
            sub = f"∀ c, ∃ y, {bd} c" if d.all_cols else f"∃ y, {bd} {j_e}"
            g = f"(∀ s ∈ {fd}.sites, obs s = 0) → (∀ s ∈ {ud}.guard, obs s = 0)"
            kerns.append((f"hKern_{tag}", f"{g} → {w}.Factors (toMat ({pr} {fd}.matrix)) ∧ {sub}"))
            thm = "factors_solves_all" if d.all_cols else "factors_solves"
            eq = f"toMat ({pr} (s := rect {r} {c}) {fref(sk.name)}) = toMat (σ {ud}.slot)"
            l1 = f"  have {pid} := {thm} {_c(f'{ud}.check {fd} {cone}')} hCone {w} hKern_{tag}"
            l2 = f"  have {pid}_slot : {eq} := rfl\n  rw [← {pid}_slot] at {pid}"
            return [l1, l2, *rhs_rw(pid, f"{ud}.rhs", sk.regs[0])], pid, f"{ud}.step"
        if isinstance(d, DiagHint):
            dk = get(kmap, d.inv_id, "diag_inv")
            _req(d.mul_reg in amap, f"Unknown diag mul step {d.mul_reg!r}")
            st = amap[d.mul_reg]
            ok = st.kind == "mul" and st.operands[0] == dk.name and st.guard_step is not None
            _req(ok, "DiagHint mul_reg mismatch or missing divisor guard")
            assert st.guard_step is not None
            rhs_r, cols, sz = st.operands[1], st.shape[1], dk.shape[0]
            used.add(dk.name)
            mark(d.mul_reg, dk.regs[0])
            dd, own = f"d_{tag}", diag_owner.get(dk.name)
            se = f"{own}.divisorSite" if own else f"⟨{dk.sites[0]}⟩"
            diag_owner.setdefault(dk.name, dd)
            da = f"{fref(dk.regs[0])}, {sref(dk.name)}, {fref(rhs_r)}, {fref(d.mul_reg)}"
            db = f"{dk.step}, {st.step}, {st.guard_step}, {se}, {_s(dk.guard)}"
            ddef(dd, f"DiagStep {sc} {sz} {cols}", f"{da}, {db}")
            g = f"obs {dd}.divisorSite = 0 → (∀ s ∈ {dd}.guard, obs s = 0)"
            ex = f"∃ w : Reciprocal {sz} ℝ, toMat (σ {dd}.inverse) = w.matrix ∧"
            kerns.append((f"hDiag_{tag}", f"{g} → {ex} w.Contracts fun i => {pr} {dd}.divisor i 0"))
            thm, tl = ("diag_solves_all", "") if d.all_cols else ("diag_solves", f" {j_e}")
            ck = _c(f"{dd}.check machine {cone}")
            l1 = f"  have {pid} := {thm} (M := machine) holds {ck} hCone hDiag_{tag}{tl}"
            return [l1, *rhs_rw(pid, f"{dd}.rhs", rhs_r)], pid, f"{dd}.guardStep"
        if isinstance(d, WoodburyHint):
            eye = get(vmap, d.eye_id, "eye")
            used.add(eye.name)
            l_r, r_r, rhs_r, core_r, proj_r, ans_r = d.regs
            bu, bb, cs = info(d.base_u)[0], info(d.base_b)[0], info(d.core)[0]
            mark(*d.regs)
            n, r, m = *shapes[l_r], shapes[rhs_r][1]
            s_bu, s_bb, s_c, s_a = (rstep[x] for x in (bu, bb, cs, ans_r))
            _req(s_bu < s_c and s_bb < s_c and s_c < s_a, f"Woodbury {tag!r} violates step order")
            lu, pu, su_e = emit_s(d.base_u, cone, j_e)
            lb, pb, sb_e = emit_s(d.base_b, cone, j_e)
            lc, pc, sc_e = emit_s(d.core, cone, j_e)
            wd, eye_h = f"w_{tag}", f"hEye_{eye.name}"
            w_rs = (l_r, r_r, rhs_r, bu, bb, core_r, proj_r, cs, ans_r)
            wf = ", ".join([sref(eye.slots[0]), *map(fref, w_rs), su_e, sb_e, sc_e, str(s_a)])
            ddef(wd, f"WoodburyRule {sc} {n} {r} {m}", wf)
            eyes.setdefault(eye_h, f"toMat (σ {sref(eye.slots[0])}) = (1 : Mat {r} {r} ℝ)")
            thm = "woodbury_solves_all" if d.all_cols else "woodbury_solves"
            ck = _c(f"{wd}.check machine")
            hv = f"  have {pid} := {thm} (M := machine) holds {ck} {eye_h} {pu} {pb} {pc}"
            ln = [*lu, *lb, *lc, hv]
            if d.neg_left_from is not None:
                mark(d.neg_left_from)
                src, sh = fref(d.neg_left_from), f"rect {n} {r}"
                eq = f"toMat ({pr} {wd}.left) = -toMat ({pr} (s := {sh}) {src})"
                ex = f".scale (-1) (program.expand (s := {sh}) {src})"
                sp = "toMat, Expr.eval, Rat.cast_neg, Rat.cast_one, neg_one_smul"
                ln.extend(eq_lem(f"{pid}_neg", sh, f"{wd}.left", ex, eq, [(sh, src)], sp))
                ln.append(f"  rw [{pid}_neg, Matrix.neg_mul, ← sub_eq_add_neg] at {pid}")
            return ln, pid, f"{wd}.answerStep"
        if isinstance(d, SchurHint):
            sd = f"sc_{tag}"
            lk, pk, _ = emit_s(d.coupling, cone, j_e)
            lw, pw, sw_e = emit_s(d.forward, cone, j_e)
            l_sc, p_sc, ss_e = emit_s(d.schur, cone, j_e)
            sp_v, st_v, sp_s, st_s, hs, hst = split_stack(d.split_id, d.stack_id, tag, sd)
            p, q, m = sp_v.shapes[0][0], sp_v.shapes[1][0], sp_v.shapes[0][1]
            b_r, c_r, d_r, srhs_r, back_r, piv_r = d.regs
            kr, w_r, or_ = info(d.coupling)[0], info(d.forward)[0], info(d.schur)[0]
            mark(*d.regs)
            s1, s2, s3 = rstep[w_r], rstep[or_], rstep[back_r]
            _req(sp_v.step < s1 < s2 < s3 < st_v.step, f"Schur {tag!r} violates step ordering")
            r1 = ", ".join(map(fref, (b_r, c_r, d_r)))
            r2 = ", ".join(map(fref, (kr, w_r, srhs_r, or_, back_r, piv_r)))
            sf = f"{r1}, {sp_s}, {r2}, {st_s}, {fref(st_v.slots[0])}, {sw_e}, {ss_e}, {s3}"
            ddef(sd, f"SchurRule {sc} {p} {q} {m}", sf)
            ln = [*lk, *lw, *l_sc]
            if d.schur_reg is not None and d.a_reg is not None:
                mark(d.schur_reg, d.a_reg)
                ra, sr, sh = fref(d.a_reg), fref(d.schur_reg), f"rect {p} {p}"
                pa = f"toMat ({pr} (s := {sh}) {ra})"
                pbc = f"toMat ({pr} {sd}.b) * toMat ({pr} {sd}.coupling)"
                eb = f"(.mul (program.expand {sd}.b) (program.expand {sd}.coupling))"
                ex = f".add (program.expand (s := {sh}) {ra}) (.scale (-1) {eb})"
                eq = f"toMat ({pr} (s := {sh}) {sr}) = {pa} - {pbc}"
                evs = [(sh, ra), (f"rect {p} {q}", f"{sd}.b"), (f"rect {q} {p}", f"{sd}.coupling")]
                sp2 = "toMat, Expr.eval, Rat.cast_neg, Rat.cast_one, neg_one_smul, ← sub_eq_add_neg"
                ck, tl = ("SolvesAll", "") if d.all_cols else ("Solves", " _")
                ln.extend(eq_lem(f"hSEq_{tag}", sh, sr, ex, eq, evs, sp2))
                c_s = f"  change {ck} (toMat ({pr} (s := {sh}) {sr})) _ _{tl} at {p_sc}"
                ln.append(f"{c_s}\n  rw [hSEq_{tag}] at {p_sc}")
            thm = "schur_solves_all" if d.all_cols else "schur_solves"
            bd = "back_direct (M := machine) holds (by decide +kernel)"
            bk, ck = (
                (f"(fun c => {bd} c)" if d.all_cols else f"({bd} {j_e})"),
                _c(f"{sd}.check machine"),
            )
            hv = f"  have {pid} := {thm} (M := machine) holds {ck} {hs} {hst} {pk} {pw} {p_sc} {bk}"
            return [*ln, hv], pid, f"{sd}.outStack.step"
        (u_r, l_r), bd = (info(d.upper)[0], info(d.lower)[0]), f"bd_{tag}"
        (lu, pu, su_e), (ll, pl, sl_e) = emit_s(d.upper, cone, j_e), emit_s(d.lower, cone, j_e)
        sp_v, st_v, sp_s, st_s, hs, hst = split_stack(d.split_id, d.stack_id, tag, bd)
        ok_o = sp_v.step < rstep[u_r] < st_v.step and sp_v.step < rstep[l_r] < st_v.step
        _req(ok_o, f"BlockDiag {tag!r} order")
        dims = f"{sp_v.shapes[0][0]} {sp_v.shapes[1][0]} {sp_v.shapes[0][1]}"
        bf = f"{sp_s}, {fref(u_r)}, {fref(l_r)}, {st_s}, {fref(st_v.slots[0])}, {su_e}, {sl_e}"
        ddef(bd, f"BlockDiagRule {sc} {dims}", bf)
        ck = _c(f"{bd}.check machine")
        hv = f"  have {pid} := block_diag_solves (M := machine) holds {ck} {hs} {hst} {pu} {pl}"
        return [*lu, *ll, hv], pid, f"{bd}.outStack.step"

    proofs, concls, kron_ids = list[str](), list[str](), dict[int, tuple[str, str]]()
    for i, (bundle, pt) in enumerate(zip(outputs, trace.ports, strict=True)):
        _req(bundle.port_name == pt.name, f"Bundle {i} port {bundle.port_name!r} != {pt.name!r}")
        d_reg, cset, odefs = info(bundle.derivation)
        _req(pt.value_reg == d_reg, f"Port {pt.name!r} value {pt.value_reg!r} != {d_reg!r}")
        _req(pt.tested_reg == pt.value_reg, f"Port {pt.name!r} tested {pt.tested_reg!r} != value")
        _req(shapes[pt.value_reg] == _gsh(bundle.goal), f"Port {pt.name!r} shape mismatch")
        cone = tuple(sorted(cset | (set(trace.extra_sites) & set(pt.prior))))
        full = set(cone) | {pt.finite_site}
        _req(set(pt.prior) == set(cone), f"Port {pt.name!r} prior {pt.prior} != cone {cone}")
        for lb, act in (("guard", pt.guard), ("status", pt.status), ("mask", pt.mask)):
            _req(set(act) == full, f"Port {pt.name!r} {lb} {act} != {sorted(full)}")
        sh, pn, cn = shape_type(shapes[pt.value_reg]), f"port_{i}", f"cone_{i}"
        st_l = ", ".join(_s(x) for x in (pt.prior, pt.guard, pt.status, pt.mask))
        pf_b = f"{fref(pt.value_reg)}, {fref(pt.tested_reg)}, ⟨{st_l}, ⟨{pt.finite_site}⟩⟩"
        ddef(pn, f"OutputPort finished {sh}", pf_b)
        defs.append(f"def {cn} : List Site := {_s(cone)}")
        goal = bundle.goal
        rw_in = ", ".join(f"hIn{idx}" for idx in sorted(goal_slots(goal)))
        unfold = ", ".join(["toMat", *odefs])
        val_e, ok_g = f"toMat ({pr} {pn}.value)", f"coneCode {pn}.gate.status obs = 0"
        if isinstance(bundle.derivation, KronActionHint):
            _req(isinstance(goal, ActionGoal), "KronActionHint requires ActionGoal")
            assert isinstance(goal, ActionGoal)
            d_k, tag = bundle.derivation, utag(bundle.derivation.tag)
            c1, c2, c3 = (get(vmap, x, "cast") for x in d_k.casts)
            _req(c1.step < c2.step < c3.step, f"Kron {tag!r} violates cast step ordering")
            used.update((c1.name, c2.name, c3.name))
            l_r, r_r, op_r = d_k.regs
            mark(*d_k.regs, c1.regs[0], c2.regs[0], c3.regs[0])
            m, p, n, q, r = *shapes[l_r], *shapes[r_r], shapes[op_r][1]
            kd, kid = f"kr_{tag}", f"hKron_{tag}"
            cs = ", ".join(
                f"⟨{fref(c.regs[0])}, {sref(c.slots[0])}, {c.spec}⟩" for c in (c1, c2, c3)
            )
            ka = f"{fref(l_r)}, {fref(r_r)}, {fref(op_r)}, {cs}"
            kb = f"{fref(c3.slots[0])}, {c1.step}, {c2.step}, {c3.step}"
            ddef(kd, f"KronRule {sc} {m} {n} {p} {q} {r}", f"{ka}, {kb}")
            hs_k = (f"hStart_{tag}", f"hTurn_{tag}", f"hFlat_{tag}")
            for h, fl in zip(hs_k, ("start", "turn", "flat"), strict=True):
                casts.append((h, f"{kd}.{fl}.Holds machine σ"))
            kron_ids[i] = (kid, kd)
            hk_a = f"kron_action_holds (M := machine) holds {_c(f'{kd}.check machine')}"
            proofs.append(f"  have {kid} := {hk_a} {hs_k[0]} {hs_k[1]} {hs_k[2]}")
            op_m = render_op_matrix(goal.operator)
            rhs_e = _in_mat(goal.in_rows, goal.cols, goal.operand_slot)
            concl = f"{pn}.Agrees {cn} obs ∧ ({ok_g} → {val_e} = ({op_m} * {rhs_e}))"
            b1 = f"    have hk := {kid}; simp only [{unfold}, {rw_in}] at hk"
            body, ok_v = [f"{b1}; dsimp only [toMat, {pn}]; exact hk"], "_"
        else:
            s_lines, pid, _ = emit_s(bundle.derivation, cn, "j")
            if isinstance(goal, SolveGoal):
                rhs_m, sh_lines = f"({_in_mat(goal.rows, goal.cols, goal.rhs_slot)})", []
            else:
                assert isinstance(goal, SharedSolveGoal)
                ra = goal.rhs_action
                ra_r = _in_mat(ra.in_rows, ra.cols, ra.operand_slot)
                rhs_m = f"({render_op_matrix(ra.operator)} * {ra_r})"
                sk = next(iter(kron_ids.values()), None)
                _req(sk is not None, "SharedSolveGoal requires an earlier KronActionHint output")
                assert sk is not None
                sh1 = f"    have hSh_{i} := {sk[0]}; simp only [toMat, {sk[1]}] at hSh_{i}"
                sh_lines = [f"{sh1}; rw [hSh_{i}] at {pid}"]
            eq_s = f"{render_op_matrix(goal.operator)} * col ({val_e}) j = col {rhs_m} j"
            concl = f"{pn}.Agrees {cn} obs ∧ ({ok_g} → {eq_s})"
            t1 = f"    rw [Solves] at {pid}; simp only [{unfold}] at {pid}"
            t2 = f"    simp only [{rw_in}] at {pid}; dsimp only [toMat, {pn}]; exact {pid}"
            ind = [f"  {ln}" for x in s_lines for ln in x.splitlines()]
            hc = f"    have hCone := (hPort_{i}.2 hOk).2.1"
            body, ok_v = [hc, *ind, t1, *sh_lines, t2], "hOk"
        sc_a = f"(p := program) (σ := σ) (env := {pr}) (port := {pn})"
        h_p = f"  have hPort_{i} := success_cone {sc_a} holds {_c(f'{pn}.check {cn}')} obs"
        o_l = f"{h_p}\n  have hOut_{i} : {concl} := by\n    refine ⟨hPort_{i}.1, fun {ok_v} => ?_⟩"
        proofs.append("\n".join([o_l, *body]))
        concls.append(f"({concl})")

    all_n = {k.name for k in trace.kernels} | {v.name for v in trace.views}
    leftover = sorted((all_n | {a.name for a in trace.steps}) - used)
    _req(not leftover, f"Unused/leftover trace entries not certified: {leftover}")
    p_s = ", ".join(f"port_{i}.gate.finite" for i in range(len(outputs)))
    e_s = ", ".join(f"⟨{s}⟩" for s in trace.extra_sites)
    sparts = [*(f"{x}.sites" for x in (*fac_defs.values(), *diag_owner.values()))]
    sparts.append("[" + ", ".join(x for x in (e_s, p_s) if x) + "]")
    s_g = [b.goal for b in outputs if isinstance(b.goal, (SolveGoal, SharedSolveGoal))]
    col_dims = {g.cols if isinstance(g, SolveGoal) else g.rhs_action.cols for g in s_g}
    _req(len(col_dims) <= 1, "Solve outputs in one certificate must share column width")
    params = ["(σ : Env (Val ℝ) startScope)", "(obs : Site → ℕ)"]
    params += [f"(j : Fin {next(iter(col_dims))})"] if col_dims else []
    params.extend(f"({k} : {v})" for k, v in (*wits.items(), *eyes.items(), *casts, *kerns))
    in_lines = []
    for i in sorted(set().union(*(goal_slots(b.goal) for b in outputs))):
        st_i = shape_type(shapes[f"in{i}"])
        lhs_i = f"{pr} (s := {st_i}) {fref(f'in{i}')}"
        in_lines.append(f"  have hIn{i} : {lhs_i} = rho σ (s := {st_i}) (reg inputs {i}) := rfl")
    concl_t = " ∧\n    ".join(["allSites.Nodup", *concls])
    ftup = ", ".join(["(by decide +kernel)", *(f"hOut_{i}" for i in range(len(outputs)))])
    r_sig = "(σ : Env (Val ℝ) startScope) {s : Shape} (r : Ref inputs s)"
    rho_d = f"noncomputable def rho {r_sig} : Val ℝ s := σ (skip extraScope r)"
    h_h = f"  have holds : Program.Holds program σ ({pr}) :=\n"
    h_h += f"    (Relational.Program.holds_iff program σ ({pr})).mpr rfl\n"
    thm = f"{rho_d}\n\ntheorem certified\n    " + "\n    ".join(params)
    thm += f" :\n    {concl_t} := by\n{h_h}" + "\n".join([*in_lines, *proofs, f"  exact ⟨{ftup}⟩"])
    ax_s = ", ".join(f"``{ax}" for ax in _AXIOMS)
    audit = (
        "open Lean\nrun_cmd do\n  for decl in #[``certified] do\n"
        '    unless (← getEnv).find? decl matches some (.thmInfo _) do throwError "bad {decl}"\n'
        f"    for ax in ← collectAxioms decl do\n      unless #[{ax_s}].contains ax do\n"
        '        throwError "unexpected dependency {ax}"\n'
        'run_cmd IO.println s!"certified with Lean {Lean.versionString}"'
    )
    hdr = [header, "open Structax.IR.KroneckerPencil (Machine Cast View skip)", prog_src]
    mid = ["def machine : Machine startScope finished := ⟨program⟩", *defs]
    asd = f"def allSites : List Site := {' ++ '.join(sparts)}"
    return "\n\n".join([*hdr, *mid, asd, thm, audit]) + "\n"


VerificationResult = NamedTuple(
    "VerificationResult", [("ok", bool), ("returncode", int), ("stdout", str), ("stderr", str)]
)


def verify_certificate(
    source: str, lean_root: str | Path, *, timeout: float = 240.0
) -> VerificationResult:
    """Compile and axiom-audit `source` with `lake env lean -DwarningAsError=true`."""
    with TemporaryDirectory() as directory:
        (path := Path(directory) / "PrototypeCert.lean").write_text(source, encoding="utf-8")
        cmd = ["lake", "env", "lean", "-DwarningAsError=true", str(path)]
        res = subprocess.run(
            cmd, cwd=Path(lean_root).resolve(), text=True, capture_output=True, timeout=timeout
        )
    ok = res.returncode == 0 and not res.stderr and "certified with Lean" in res.stdout
    ok = ok and "ready with Lean" in res.stdout
    return VerificationResult(ok, res.returncode, res.stdout, res.stderr)
