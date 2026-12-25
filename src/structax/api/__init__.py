"""The objects behind `stx.compute`: plans, compiled plans, costs and recordings.

Most programs need only `stx.compute` and `stx.results`. Reach for this namespace to
keep a `Plan` and run it on new arrays, to `compile` it once for a fixed backend, to
price plans with a `CostModel`, or to find repeated factorizations with
`stx.api.record_plans`. `Plan.diagram()` and `ComputeFunction.diagram()` draw a plan.
"""

from ..backends import register_kinds as _register_kinds
from ..ir import Diagram
from ..kernels.cost import Cost
from ..limits import CostModel, HardwareProfile
from ..planner.structure import Batch
from ..queries import Query
from ..result import worst_status
from ..rules import Provider as Provider
from ..structure_suggestion import StructureSuggestion, suggest_structure
from ._types import QueryTree, ResultTree
from .calibrate import calibrate_hardware as calibrate_hardware
from .domain_functions import DomainFunction
from .entry import (
    ComputeFunction,
    Tuning,
)
from .entry import batch as batch
from .entry import compute as compute
from .entry import cost as cost
from .entry import default_rules as default_rules
from .entry import explain as explain
from .entry import plan as plan
from .entry import results as results
from .entry import to_dense as to_dense
from .factoring import QueryFactory, SupportsFactorQuery
from .factoring import factor as factor
from .plans import CompiledPlan, Plan, clear_plan_caches
from .recording import (
    DuplicateFactorization,
    PlanRecording,
    RecordedCall,
)
from .recording import record_plans as record_plans

__all__ = [
    "Query",
    "record_plans",
    "suggest_structure",
    "calibrate_hardware",
    "default_rules",
    "Tuning",
    "Plan",
    "Diagram",
    "ComputeFunction",
    "DomainFunction",
    "CompiledPlan",
    "Batch",
    "clear_plan_caches",
    "QueryFactory",
    "SupportsFactorQuery",
    "QueryTree",
    "ResultTree",
    "Cost",
    "CostModel",
    "HardwareProfile",
    "PlanRecording",
    "RecordedCall",
    "DuplicateFactorization",
    "StructureSuggestion",
    "worst_status",
]

_register_kinds(Batch)
