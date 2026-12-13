"""One field and storage contract for native PyTree registries."""

from dataclasses import dataclass, field
from typing import Callable

from ..fields import (
    PyTreeLayout,
    is_structure,
    literal_key,
    map_container,
    rebuild_node,
    shared_leaves,
)


@dataclass(frozen=True)
class Literal:
    """A static field, with type-sensitive equality even inside a mixed container."""

    value: object = field(compare=False)
    key: object = field(init=False)

    def __post_init__(self):
        object.__setattr__(self, "key", literal_key(self.value))


def _map(value, path, visit):
    if type(value) in (tuple, list, dict) or (
        isinstance(value, tuple) and hasattr(type(value), "_fields")
    ):
        result = map_container(value, lambda key, v: _map(v, (*path, key), visit))
        # A transform may put the same container in several array slots.
        source, target = (
            (value.values(), result.values()) if type(value) is dict else (value, result)
        )
        if all(x is y for x, y in zip(source, target, strict=True)):
            return value
        return result
    return visit(path, value)


@dataclass(frozen=True, eq=False, slots=True)
class _Slot:
    """A unique leaf for each occurrence, including aliases of one input."""

    source: int


@dataclass(frozen=True)
class Registration:
    kind: type
    data: tuple[str, ...]
    static: tuple[str, ...]
    flatten_tree: Callable
    tree_type: type

    @property
    def shared(self):
        return getattr(self.kind, "_preserve_sharing", False)

    def _slots(self, values, layout):
        if layout is None:
            leaves, tree = self.flatten_tree(values, is_leaf=lambda x: x is None)
            return leaves, tree, None
        tree, indices = layout.tree, layout.sharing
        if not isinstance(tree, self.tree_type):
            # Translate the original slots, even if several now hold None or
            # identical axis numbers. Native registries can order dicts differently.
            markers = [_Slot(index) for index in indices]
            order, tree = self.flatten_tree(tree.unflatten(markers))
            if (
                len(order) != len(markers)
                or not all(isinstance(x, _Slot) for x in order)
                or set(order) != set(markers)
            ):
                raise ValueError("PyTree registries disagree on a shared field's storage slots")
            renumber: dict[int, int] = {}
            indices = tuple(renumber.setdefault(x.source, len(renumber)) for x in order)
        return tree.flatten_up_to(values), tree, indices

    def flatten(self, node):
        layout = node.tree_layout

        def encode(path, value):
            if is_structure(value) and (layout is None or path in layout.literals):
                return Literal(value)
            return value

        children = tuple(_map(getattr(node, name), (name,), encode) for name in self.data)
        metadata = tuple(Literal(getattr(node, name)) for name in self.static)
        if self.shared:
            leaves, tree, indices = self._slots(children, layout)
            children, indices = shared_leaves(leaves, indices)
            return children, (metadata, tree, indices)
        return children, metadata

    def unflatten(self, metadata, children):
        tree = indices = None
        if self.shared:
            metadata, tree, indices = metadata
            leaves = tuple(children)
            children = tree.unflatten([leaves[i] for i in indices])
        literals = set()

        def decode(path, value):
            if isinstance(value, Literal):
                literals.add(path)
                return value.value
            return value

        values = [
            (name, literal.value) for name, literal in zip(self.static, metadata, strict=True)
        ]
        for name, child in zip(self.data, children, strict=True):
            values.append((name, _map(child, (name,), decode)))
        return rebuild_node(self.kind, values, PyTreeLayout(frozenset(literals), tree, indices))
