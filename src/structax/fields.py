"""Marking dataclass fields as structure or as values."""

from collections.abc import Mapping
from copy import copy
from dataclasses import Field, dataclass, field, fields
from functools import cached_property
from struct import pack
from types import MappingProxyType
from typing import Any, Literal, NamedTuple

import numpy as np

_fields_by_type: dict[type, tuple[Field, ...]] = {}


def dataclass_fields(cls):
    """The immutable field descriptors of a dataclass, shared by traversals."""
    if cls not in _fields_by_type:
        _fields_by_type[cls] = fields(cls)
    return _fields_by_type[cls]


# Required fields can pass this directly to dataclasses.field so type checkers
# keep the positional constructor signature even before other required fields.
STATIC_METADATA = MappingProxyType({"static": True})


def static(**options: Any) -> Any:
    """A dataclass field that belongs to the structure, not to the values."""
    return field(metadata=STATIC_METADATA, **options)


def key_field(**options: Any) -> Any:
    """A dataclass field that holds a random key: its value is recorded as a key, whatever
    its dtype."""
    return field(metadata={"key": True}, **options)


def is_structure(value) -> bool:
    """Whether a value found in a field that is not marked static is structure all the same:
    None, a string, a function or a Python number. Arrays and operators are data."""
    return (
        value is None
        or isinstance(value, str)
        or (callable(value) and not isinstance(value, PyTreeNode))
        or type(value) in (bool, int, float, complex)
    )


def literal_one(value) -> bool:
    """Whether a value is the Python number one, written as a literal. An array is never
    a literal, whatever it holds."""
    return type(value) in (int, float, complex) and value == 1


def literal_key(value):
    """A type-sensitive key for static values, including signed zeros and NaNs."""
    if type(value) in (float, complex):
        return type(value), pack(">dd", value.real, value.imag)
    if isinstance(value, (np.floating, np.complexfloating)):
        return type(value), value.tobytes()
    if isinstance(value, (tuple, list)):
        return type(value), tuple(map(literal_key, value))
    if isinstance(value, Mapping):
        return type(value), tuple((literal_key(k), literal_key(v)) for k, v in value.items())
    if isinstance(value, (set, frozenset)):
        return type(value), frozenset(map(literal_key, value))
    return type(value), value


class LiteralFields:
    """Value equality for immutable descriptors with numeric or nested static fields."""

    @cached_property
    def _comparison_key(self):
        return tuple(
            literal_key(getattr(self, f.name)) for f in dataclass_fields(type(self)) if f.compare
        )

    def __eq__(self, other):
        if type(self) is not type(other):
            return NotImplemented
        return self._comparison_key == other._comparison_key

    @cached_property
    def _comparison_hash(self):
        return hash((type(self), self._comparison_key))

    def __hash__(self):
        return self._comparison_hash


class PyTreeNode:
    """A dataclass whose fields the traversal walks: operators, queries, methods and
    answers. Every other value is a leaf."""


def coordinate_field(extent, **options: Any) -> Any:
    """An integer array whose entries index a statically sized axis."""
    return field(metadata={"coordinate": extent}, **options)


def status_metadata(extent):
    return {"coordinate": extent, "status": True}


def status_field(extent, **options: Any) -> Any:
    """A discrete status leaf with a fixed range of codes."""
    return field(metadata=status_metadata(extent), **options)


@dataclass(frozen=True, slots=True)
class PyTreeLayout:
    """How a backend reconstructed a node's dynamic fields.

    JAX identifies literals by field name and path. Torch uses leaf positions.
    The tree definition preserves the original slots when a transform puts a
    container in a leaf. Sharing maps repeated leaves to the same child.
    """

    literals: frozenset[Any]
    tree: Any = None
    sharing: Any = None


class RetainedLayout(NamedTuple):
    """Carry another backend's layout without changing this backend's tree identity."""

    layout: PyTreeLayout | None

    def __eq__(self, other):
        return isinstance(other, RetainedLayout)

    def __ne__(self, other):
        return not self == other

    def __hash__(self):
        return hash(RetainedLayout)


def pytree_layout_of(node: Any, backend: Literal["jax", "torch"]) -> PyTreeLayout | None:
    """The layout this backend last stored on the node, if any."""
    return getattr(node, "_pytree_layouts", {}).get(backend)


def attach_pytree_layout(node: Any, backend: Literal["jax", "torch"], layout: PyTreeLayout) -> None:
    """Replace the layout mapping so shallow copies keep their own layout history."""
    # A transform may add or remove leading axes while reconstructing a node.
    if restore := getattr(type(node), "_restore_axes", None):
        restore(node)
    layouts = getattr(node, "_pytree_layouts", {})
    object.__setattr__(node, "_pytree_layouts", {**layouts, backend: layout})


def copy_structure(node):
    """Shallow copy for field edits, forgetting the source PyTree's literal and alias paths."""
    result = copy(node)
    result.__dict__.pop("_pytree_layouts", None)
    return result


def map_container(tree, visit):
    """Map (key, child) pairs, preserving sequences and returning a dict for mappings."""
    if isinstance(tree, Mapping):
        return {key: visit(key, child) for key, child in tree.items()}
    children = (visit(i, child) for i, child in enumerate(tree))
    if isinstance(tree, tuple) and hasattr(type(tree), "_fields"):
        return type(tree)(*children)
    return type(tree)(children)


def map_nodes(tree, update):
    """`tree` with `update` applied to every structured node, outermost first, and the
    node's fields then mapped in turn. Static fields are left as they are."""
    if isinstance(tree, PyTreeNode):
        node = update(tree)
        # A MappedDirectSum carries whole storage arrays in a logical single-block node.
        # Walking that storage must not rerun single-block constructor checks.
        result = copy_structure(node)
        for f in dataclass_fields(type(node)):
            if not f.metadata.get("static"):
                object.__setattr__(result, f.name, map_nodes(getattr(node, f.name), update))
        return result
    if isinstance(tree, (tuple, list, Mapping)):
        return map_container(tree, lambda _, child: map_nodes(child, update))
    return tree


def map_leaves(tree, function, *, key_function=None, coordinate_function=None):
    """Replace storage leaves without rebuilding the logical expressions they describe."""

    def walk(node, path):
        if isinstance(node, PyTreeNode):
            changes = {}
            for item in dataclass_fields(type(node)):
                if not item.metadata.get("static"):
                    child = getattr(node, item.name)
                    child_path = f"{path}.{item.name}"
                    extent = item.metadata.get("coordinate")
                    if extent and coordinate_function is not None:
                        value = coordinate_function(child_path, child, extent(node))
                    elif (
                        item.metadata.get("key") and key_function is not None and child is not None
                    ):
                        value = key_function(child_path, child)
                    else:
                        value = walk(child, child_path)
                    if value is not child:
                        changes[item.name] = value
            if changes:
                node = copy_structure(node)
                for name, value in changes.items():
                    object.__setattr__(node, name, value)
            return node
        if isinstance(node, (tuple, list, Mapping)):
            return map_container(node, lambda key, child: walk(child, f"{path}[{key!r}]"))
        return node if is_structure(node) else function(path, node)

    return walk(tree, "")


def array_leaves(tree) -> tuple[Any, ...]:
    """The arrays in a tree of dataclasses, tuples, lists and dicts, in field order:
    the values of fields not marked static that are not structure."""
    found = {}

    def collect(path, value):
        found[id(value)] = value
        return value

    map_leaves(tree, collect)
    return tuple(found.values())


def shared_leaves(leaves, indices=None):
    """Pack repeated array references once; an unpacked tree keeps its original sharing."""
    if indices is not None and len(indices) == len(leaves):
        # Transforms can use the same placeholder for several distinct input slots.
        # Preserve those slots only while every saved alias still refers to one leaf.
        distinct = {}
        if all(distinct.setdefault(i, v) is v for i, v in zip(indices, leaves, strict=True)):
            return tuple(distinct.values()), indices
    distinct = {id(value): value for value in leaves}
    positions = {identity: i for i, identity in enumerate(distinct)}
    return tuple(distinct.values()), tuple(positions[id(v)] for v in leaves)


@dataclass(frozen=True, eq=False)
class ShapeOnlyArray:
    """A structural input slice: shape and dtype, with no numerical values."""

    shape: tuple[int, ...]
    dtype: Any

    @property
    def ndim(self):
        return len(self.shape)

    def __bool__(self):
        raise TypeError("shape-only inputs have no numerical values")

    def __eq__(self, other):
        raise TypeError("shape-only inputs have no numerical values")

    def __ne__(self, other):
        raise TypeError("shape-only inputs have no numerical values")
