"""Public entry points and compiled execution plans."""

from ..ir import Diagram
from ..kernels.cost import Cost
from ..limits import CostModel, HardwareProfile
from ..planner.structure import Batch
from ..result import worst_status
from ..structure_suggestion import StructureSuggestion
from ._types import QueryTree, ResultTree
from .calibrate import calibrate_hardware as calibrate_hardware
from .domain_functions import DomainFunction
from .entry import (
    ComputeFunction,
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
