"""Connect existing PyTrees to PyTorch without building its kernel table."""

import sys
from functools import cache

from .pytree import Literal, Registration

registered: set[type] = set()


def imported():
    module = sys.modules.get("torch")
    return module is not None and not getattr(module.__spec__, "_initializing", False)


@cache
def _register_literal(register_pytree_node):
    register_pytree_node(Literal, lambda literal: ([], literal), lambda _, literal: literal)


def register(kind, data, static):
    if kind in registered:
        return
    from torch.utils._pytree import TreeSpec, register_pytree_node, tree_flatten

    _register_literal(register_pytree_node)
    registration = Registration(kind, data, static, tree_flatten, TreeSpec)
    register_pytree_node(
        kind,
        registration.flatten,
        lambda children, context: registration.unflatten(context, children),
    )
    registered.add(kind)
