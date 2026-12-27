"""Marking dataclass fields as structure or as values."""

from collections import defaultdict
from collections.abc import Mapping
from dataclasses import Field, dataclass, field, fields
from fractions import Fraction
from functools import cached_property
from math import copysign
from struct import pack, unpack
from types import MappingProxyType
from typing import Any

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
    if type(value) not in (int, float, complex):
        return False
    return value.real == 1 and literal_zero(value.imag)


def magnitude_bits(number) -> int:
    """The bits of a Python number in double precision, without the sign. They order numbers
    by size. Where a thread flushes subnormal numbers, only the bits tell these from zero."""
    return int.from_bytes(pack(">d", number), "big") & ((1 << 63) - 1)


def literal_zero(value) -> bool:
    """Whether a value is a Python zero, written as a literal."""
    if type(value) in (float, complex):
        return not (magnitude_bits(value.real) or magnitude_bits(value.imag))
    return type(value) is int and value == 0


def is_subnormal(value) -> bool:
    """Whether a part of a Python number is subnormal in double precision."""
    if type(value) not in (float, complex):
        return False
    return any(0 < magnitude_bits(part) < 1 << 52 for part in (value.real, value.imag))


def exact_fraction(number) -> Fraction:
    """The exact value of a finite Python number, also where a thread flushes subnormal ones."""
    if is_subnormal(number):
        return Fraction(int(copysign(1, number)) * magnitude_bits(number), 1 << 1074)
    return Fraction(number)


def exact_float(value: Fraction) -> float | None:
    """The float that equals a fraction, or `None`, also where a thread flushes subnormal
    results."""
    units = abs(value) * (1 << 1074)
    if units.denominator == 1 and units < 1 << 52:
        bits = (value < 0) << 63 | int(units)
        return unpack(">d", bits.to_bytes(8, "big"))[0]
    try:
        number = float(value)
    except OverflowError:
        return None
    return number if exact_fraction(number) == value else None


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

    # Registration supplies this slot only on reconstruction. It is not a
    # dataclass field, a user argument or part of the numerical storage.
    __slots__ = ("_tree_layout",)
    _tree_layout: "PyTreeLayout"

    @property
    def tree_layout(self) -> "PyTreeLayout | None":
        return getattr(self, "_tree_layout", None)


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
    """Literal field paths and the original slots of a sharing-preserving node."""

    literals: frozenset[tuple]
    tree: Any = None
    sharing: tuple[int, ...] | None = None


def rebuild_node(kind, values, layout: PyTreeLayout):
    """Construct a transformed record once, including the roles of its status axes."""
    node = object.__new__(kind)
    for name, value in values:
        object.__setattr__(node, name, value)
    object.__setattr__(node, "_tree_layout", layout)
    if restore := getattr(kind, "_restore_axes", None):
        restore(node)
    return node


def copy_structure(node):
    """Copy declared fields for editing. Recompute literal and alias paths on demand."""
    result = object.__new__(type(node))
    for item in dataclass_fields(type(node)):
        object.__setattr__(result, item.name, getattr(node, item.name))
    return result


def map_container(tree, visit):
    """Map (key, child) pairs, preserving the original container and iteration order."""
    kind = type(tree)
    if isinstance(tree, Mapping):
        values = {key: visit(key, child) for key, child in tree.items()}
        if kind is dict:
            return values
        if isinstance(tree, defaultdict):
            return kind(tree.default_factory, values)
        # MappingProxyType needs a mapping, not an iterable of pairs.
        for source in (values, values.items()):
            try:
                result = kind(source)
            except (TypeError, ValueError):
                continue
            if list(result) == list(values):
                return result
        raise TypeError(f"Cannot reconstruct {kind.__name__} with the original mapping keys")
    children = (visit(i, child) for i, child in enumerate(tree))
    if isinstance(tree, tuple) and hasattr(kind, "_fields"):
        return kind(*children)
    return kind(children)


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
        distinct: dict[int, Any] = {}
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
