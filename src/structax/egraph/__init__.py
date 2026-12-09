"""Typed equality saturation and resource-bounded DAG planning.

Lift storage-backed maps with add_network, add query roots, then call
saturate(graph, rewrites) and extract(graph, roots, limits). A plan records the selected
representations in dependency order. Structured maps and tensor states can stay
factored; a contract query requests their explicit array. Planning never runs
a factorization or evaluates an input array.
"""

from .contraction import ContractionTree, contraction_paths, optimize_contraction
from .execution import compile_network_program, execute, make_runner
from .extraction import ExtractedPlan, extract
from .graph import (
    DirectSumNode,
    EClass,
    EGraph,
    ENode,
    Factorization,
    FactorizationNode,
    FunctionNode,
    InverseNode,
    LeafKind,
    LeafNode,
    NetworkNode,
    Op,
    OperationNode,
    QueryKind,
    QueryNode,
    SumNode,
    add_network,
)
from .operator_egraph import OperatorClass, OperatorEGraph, saturate_operators
from .properties import EClassFacts, merge_facts
from .saturation import Saturation, saturate

__all__ = [
    "LeafNode",
    "EClassFacts",
    "ContractionTree",
    "DirectSumNode",
    "EClass",
    "EGraph",
    "ENode",
    "ExtractedPlan",
    "Op",
    "OperatorClass",
    "OperatorEGraph",
    "QueryKind",
    "Factorization",
    "LeafKind",
    "OperationNode",
    "FactorizationNode",
    "FunctionNode",
    "NetworkNode",
    "InverseNode",
    "QueryNode",
    "Saturation",
    "SumNode",
    "add_network",
    "make_runner",
    "contraction_paths",
    "execute",
    "compile_network_program",
    "extract",
    "merge_facts",
    "optimize_contraction",
    "saturate",
    "saturate_operators",
]
