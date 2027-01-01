"""Query expressions over original input slots and compositional proof hints."""

from __future__ import annotations

from typing import NamedTuple, Union

from ...errors import Unsupported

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
        if n.rows != n.cols:
            raise Unsupported("Expected square matrix")
        return n.rows
    if isinstance(n, InputDiag):
        return n.size
    if isinstance(n, UpdateOp):
        return op_dim(n.base)
    if not isinstance(n, (BlockOp, BlockDiagOp)):
        raise Unsupported("KronOp is not a square solve operator")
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
