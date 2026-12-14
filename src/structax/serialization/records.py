"""Closed set of non-provider records in the executable plan format."""

from .. import limits, methods, queries, result
from ..fields import PyTreeLayout, ShapeOnlyArray
from ..ir import layout, program
from ..kernels import cost
from ..operators.positive_scalars import PositiveScalar
from ..planner import (
    assemble,
    autotune,
    contraction,
    fusion,
    goals,
    internal_queries,
    preconditioners,
    structure,
)
from ..rules import core, forms

PLAN_TYPES = (
    PyTreeLayout,
    ShapeOnlyArray,
    PositiveScalar,
    layout.InputLayout,
    layout.InputSlot,
    layout.Operand,
    program.Instruction,
    program.Output,
    program.Program,
    program.Region,
    program.Value,
    cost.Cost,
    cost.Poly,
    cost.Work,
    *cost.PLAN_TYPES,
    limits.ExecutionCost,
    limits.HardwareProfile,
    limits.Limits,
    result.Diagnostics,
    result.Result,
    result.Status,
    assemble.Assembled,
    autotune.CandidateTiming,
    autotune.StageTelemetry,
    autotune.TuningResult,
    contraction.ContractionTree,
    fusion.ColumnAgreement,
    goals.Answer,
    goals.Candidate,
    goals.CandidateCost,
    goals.Form,
    goals.GoalGraph,
    goals.Refusal,
    internal_queries.JointQuery,
    internal_queries.ResidualAction,
    internal_queries.RightHandSideEntries,
    internal_queries.ShiftedSolveBatch,
    preconditioners.PreconditionerChoice,
    structure.Batch,
    core.RewriteStep,
    forms.Factorization,
    forms.FormRequest,
    *methods.PLAN_TYPES,
    *queries.PLAN_TYPES,
)
