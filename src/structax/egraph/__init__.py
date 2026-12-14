"""Operator equivalence classes and resource-bounded tensor contraction paths."""

from .contraction import ContractionTree, contraction_paths, optimize_contraction


def __getattr__(name):
    """Tensor contractions do not need the operator saturation rules."""
    if name in ("EGraph", "OperatorClass", "OperatorEGraph", "saturate_operators"):
        from . import operator_egraph

        return getattr(operator_egraph, name)
    raise AttributeError(name)


__all__ = [
    "ContractionTree",
    "EGraph",
    "OperatorClass",
    "OperatorEGraph",
    "contraction_paths",
    "optimize_contraction",
    "saturate_operators",
]
