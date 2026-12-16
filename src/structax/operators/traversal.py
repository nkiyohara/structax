"""Operator heads, child positions and evidence derived from field roles."""

from collections.abc import Mapping
from dataclasses import dataclass, replace
from typing import Any

from ..fields import PyTreeNode, dataclass_fields, is_structure, literal_key, map_container


@dataclass(frozen=True, slots=True)
class NormBounds:
    """Independent endpoints of an induced 2-norm enclosure. None denotes missing evidence.

    `Structax.ErrorBounds.Stability.norm_op` identifies this norm with that of the
    Euclidean operator. The lower endpoint says nothing about the inverse: a singular
    matrix can have a large norm (`Structax.ErrorBounds.Stability.norm_lower_alone`). A
    lower bound on the smallest singular value is also a lower endpoint
    (`Structax.ErrorBounds.Stability.stable_le_norm`).
    """

    lower: Any = None
    upper: Any = None


def _map_fields(node, visit):
    changes = {}
    for f in dataclass_fields(type(node)):
        if not f.metadata.get("static"):
            before = getattr(node, f.name)
            after = visit(before)
            if before is not after:
                changes[f.name] = after
    return replace(node, **changes) if changes else node


def _head(node, visit):
    return type(node), tuple(
        literal_key(value) if f.metadata.get("static") else visit(value)
        for f in dataclass_fields(type(node))
        for value in (getattr(node, f.name),)
    )


@dataclass(frozen=True)
class ActionCost:
    """One vector action, in FLOPs and entries. Stored matrices allow direct contraction."""

    flops: int
    stored_entries: int
    read_entries: int
    matrix_available: bool = False

    def __post_init__(self):
        if min(self.flops, self.stored_entries, self.read_entries) < 0:
            raise ValueError("Action costs must be nonnegative")


class Traversal:
    """By default every direct operator occurrence is an operand, in field order."""

    def operands(self):
        result = []

        def scan(value):
            if isinstance(value, Traversal):
                result.append(value)
            elif isinstance(value, PyTreeNode):
                for f in dataclass_fields(type(value)):
                    if not f.metadata.get("static"):
                        scan(getattr(value, f.name))
            elif isinstance(value, (tuple, list, Mapping)):
                for part in value.values() if isinstance(value, Mapping) else value:
                    scan(part)

        for f in dataclass_fields(type(self)):
            if not f.metadata.get("static"):
                scan(getattr(self, f.name))
        return tuple(result)

    def with_operands(self, operands):
        """Substitute exactly one operator for each direct child."""
        replacements = iter(operands)
        sentinel = object()

        def visit(value):
            if isinstance(value, Traversal):
                other = next(replacements, sentinel)
                if other is sentinel:
                    raise ValueError("Too few operands")
                if not isinstance(other, Traversal):
                    raise TypeError("Expected an operator operand")
                return other
            if isinstance(value, PyTreeNode):
                return _map_fields(value, visit)
            if isinstance(value, (tuple, list, Mapping)):
                items = tuple(value.values()) if isinstance(value, Mapping) else value
                parts = tuple(map(visit, items))
                if any(a is not b for a, b in zip(items, parts, strict=True)):
                    changes = iter(parts)
                    return map_container(value, lambda _, child: next(changes))
            return value

        result = _map_fields(self, visit)
        if next(replacements, sentinel) is not sentinel:
            raise ValueError("Too many operands")
        return result

    def structure_key(self):
        """Hashable head. Child identities and numerical array values are excluded."""

        def visit(value):
            if isinstance(value, Traversal):
                return Traversal
            if isinstance(value, PyTreeNode):
                return _head(value, visit)
            if isinstance(value, Mapping):
                return type(value), tuple((literal_key(k), visit(v)) for k, v in value.items())
            if isinstance(value, (tuple, list)):
                return type(value), tuple(map(visit, value))
            if not is_structure(value) and hasattr(value, "shape"):
                return tuple(map(int, value.shape)), value.dtype
            return literal_key(value)

        return _head(self, visit)

    def own_storage(self):
        """Direct array occurrences, excluding child storage."""
        arrays = []

        def visit(value):
            if isinstance(value, Traversal):
                return
            if isinstance(value, PyTreeNode):
                for f in dataclass_fields(type(value)):
                    if not f.metadata.get("static"):
                        visit(getattr(value, f.name))
            elif isinstance(value, (tuple, list, Mapping)):
                for part in value.values() if isinstance(value, Mapping) else value:
                    visit(part)
            elif not is_structure(value):
                arrays.append(value)

        for f in dataclass_fields(type(self)):
            if not f.metadata.get("static"):
                visit(getattr(self, f.name))
        return tuple(arrays)
