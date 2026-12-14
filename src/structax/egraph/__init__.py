"""Operator equivalence classes and saturation."""


def __getattr__(name):
    """Tensor contractions do not need the operator saturation rules."""
    if name in ("EGraph", "OperatorClass", "OperatorEGraph", "saturate_operators"):
        from . import operator_egraph

        return getattr(operator_egraph, name)
    raise AttributeError(name)


__all__ = [
    "EGraph",
    "OperatorClass",
    "OperatorEGraph",
    "saturate_operators",
]
