"""Typed equality saturation and resource-bounded DAG planning.

Lift storage-backed maps with add_hypergraph, add query roots, then call
saturate(graph) and extract(graph, roots, limits). A plan records the selected
representations in dependency order. Structured maps and tensor states can stay
factored; a contract query requests their explicit array. Planning never runs
a factorization or evaluates an input array.
"""

from .contraction import ContractionTree, contraction_paths, optimize_contraction
from .execute import compile_plan, execute
from .extract import ExtractedPlan, extract
from .graph import (
    AtomNode,
    DirectSumNode,
    EClass,
    EGraph,
    ENode,
    FactoredNode,
    FunctionNode,
    HypergraphNode,
    InverseNode,
    QueryNode,
    SumNode,
    add_hypergraph,
)
from .properties import ClassFacts, merge
from .rewrites import DEFAULT_RULES, Saturation, saturate

__all__ = [
    "DEFAULT_RULES",
    "AtomNode",
    "ClassFacts",
    "ContractionTree",
    "DirectSumNode",
    "EClass",
    "EGraph",
    "ENode",
    "ExtractedPlan",
    "FactoredNode",
    "FunctionNode",
    "HypergraphNode",
    "InverseNode",
    "QueryNode",
    "Saturation",
    "SumNode",
    "add_hypergraph",
    "compile_plan",
    "contraction_paths",
    "execute",
    "extract",
    "merge",
    "optimize_contraction",
    "saturate",
]
