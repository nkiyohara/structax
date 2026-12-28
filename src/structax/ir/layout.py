"""Static storage slots and their bindings to concrete or symbolic arrays."""

from dataclasses import dataclass
from functools import cached_property
from typing import Any

import numpy as np

from ..backends import backend_key, canonical_dtype, is_shape_spec, require_values
from ..errors import Unsupported
from ..fields import (
    PyTreeNode,
    array_leaves,
    dataclass_fields,
    is_structure,
    literal_key,
    map_leaves,
)
from ..kernels import Poly
from ..methods import Method
from ..operators import Operator
from ..operators.helpers import coordinate_input
from ..queries import Query
from .program import Value


@dataclass(frozen=True)
class InputSlot:
    """A reference to one input array, with its shape and dtype. `repeats` carries, for the argument
    of a sub-query, the counts of the regions it is computed in."""

    index: int
    shape: tuple[int, ...]
    dtype: Any
    repeats: tuple[int | Poly, ...] = ()


@dataclass(frozen=True)
class InputLayout:
    """The static form of a pytree of queries: the tree with slots in place of arrays,
    and the name of the backend the arrays belong to."""

    tree: Any
    backend: str

    @cached_property
    def coordinate_extents(self):
        """Largest indexed dimension of each coordinate slot, or None for a shared numeric slot."""
        extents = {}
        numeric = set()

        def entry(_, value):
            if isinstance(value, InputSlot):
                numeric.add(value.index)
            return value

        def coordinate(_, value, extent):
            extents[value.index] = max(extents.get(value.index, 0), int(extent))
            return value

        map_leaves(self.tree, entry, coordinate_function=coordinate)
        return {i: None if i in numeric else n for i, n in extents.items()}

    @cached_property
    def _tree_key(self):
        return layout_key(self.tree)

    @cached_property
    def _hash(self):
        return hash((self.backend, self._tree_key))

    def __hash__(self):
        return self._hash

    def __eq__(self, other):
        if self is other:
            return True
        if not isinstance(other, InputLayout):
            return NotImplemented
        if self._hash != other._hash:
            return False
        return self.backend == other.backend and self._tree_key == other._tree_key


@dataclass(frozen=True, eq=False)
class Operand:
    """A structural layout bound to storage or SSA values by identity."""

    structure: InputLayout
    values: tuple[Any, ...]

    @cached_property
    def _key(self):
        return self.structure, tuple(map(id, self.values))

    @cached_property
    def _hash(self):
        return hash(self._key)

    def __eq__(self, other):
        if not isinstance(other, Operand):
            return NotImplemented
        return self is other or self._hash == other._hash and self._key == other._key

    def __hash__(self):
        return self._hash

    def read(self):
        return bind_inputs(self.structure, self.values)


def _slot(index, value, key):
    shape = tuple(None if d is None else int(d) for d in value.shape)
    return InputSlot(index, shape, canonical_dtype(value, key=key))


def _is_array(value):
    return hasattr(value, "shape") and hasattr(value, "dtype")


def separate_storage(tree, *, backend=None):
    """Bind each distinct array or key to a shape- and dtype-checked program input."""
    arrays = []
    slots_by_identity = {}

    def encode(path, value, *, key=False):
        if isinstance(value, InputSlot):
            return value
        if key or _is_array(value):
            identity = (id(value), key)
            if identity not in slots_by_identity:
                slots_by_identity[identity] = _slot(len(arrays), value, key)
                arrays.append(value)
            return slots_by_identity[identity]
        return value

    tree = map_leaves(
        tree,
        encode,
        key_function=lambda path, value: encode(path, value, key=True),
    )
    if backend is None:
        if any(
            not is_shape_spec(array)
            and not any(
                hasattr(array, protocol)
                for protocol in ("__array__", "__dlpack__", "__jax_array__")
            )
            for array in arrays
        ):
            raise Unsupported(
                "Cannot infer the backend of a non-array leaf; pass backend= to separate_inputs()."
            )
        backend = backend_key(*arrays)
    return InputLayout(tree, backend), tuple(arrays)


def bind_inputs(layout: InputLayout, values: tuple[Any, ...]) -> Any:
    """The inverse of `split`. The values may be arrays or the symbolic values of a
    program being built."""
    return map_leaves(
        layout.tree, lambda _, part: values[part.index] if isinstance(part, InputSlot) else part
    )


def bind_tree_occurrences(template, actual) -> dict[Value, Any]:
    """Map each SSA value of `template` to the value at the same place in `actual`.

    Two trees of one structure may share storage differently, so pair every place where a
    value occurs instead of the distinct values of each tree. Several formal values may
    map to one actual value. A repeated formal value must meet the same one each time."""

    mismatch = (
        f"The form {type(actual).__name__} differs from the structure of its "
        f"template {type(template).__name__}"
    )
    formals: list[tuple[str, Value, InputSlot]] = []
    bound: dict[Value, Any] = {}

    def record(path, formal, *, key=False):
        if not key and not _is_array(formal):
            return formal
        slot = _slot(len(formals), formal, key)
        formals.append((path, formal, slot))
        return slot

    def bind(path, value, *, key=False):
        if not key and not _is_array(value):
            return value
        occurrence = next(pending, None)
        if occurrence is None or occurrence[0] != path:
            raise ValueError(f"{mismatch} at {path or '.'}")
        _, formal, slot = occurrence
        actual_slot = _slot(slot.index, value, key)
        if actual_slot != slot:
            raise ValueError(
                f"{mismatch} at {path or '.'}: expected shape {slot.shape} and dtype {slot.dtype}, "
                f"got shape {actual_slot.shape} and dtype {actual_slot.dtype}"
            )
        if bound.setdefault(formal, value) is not value:
            raise ValueError(f"A repeated value of the template has two bindings at {path or '.'}")
        return slot

    expected = map_leaves(template, record, key_function=lambda p, v: record(p, v, key=True))
    pending = iter(formals)
    given = map_leaves(actual, bind, key_function=lambda p, v: bind(p, v, key=True))
    # The remaining structure includes static properties and storage orientations.
    if next(pending, None) is not None or layout_key(expected) != layout_key(given):
        raise ValueError(mismatch)
    return bound


# Earlier callers used this spelling for form bindings.
bind_occurrences = bind_tree_occurrences


def strong_arrays(arrays, backend, structure):
    """Bind each input once, preserving coordinate bounds across backend integer widths."""

    require_values(arrays)

    def bind(i, array):
        if isinstance(array, np.ndarray) and array.dtype.kind in "iu":
            dtype = canonical_dtype(array)
            if dtype != array.dtype and i in structure.coordinate_extents:
                n = structure.coordinate_extents[i]
                if n is not None:
                    return coordinate_input(array, n)
                bounds = np.iinfo(dtype)
                if np.any(array > bounds.max) or np.any(array < bounds.min):
                    raise ValueError(
                        f"Input used as coordinates and values exceeds {dtype}; "
                        "enable jax_enable_x64"
                    )
        if getattr(array, "weak_type", False):
            return backend.kernels["astype"](array, dtype=canonical_dtype(array))
        return array

    return tuple(bind(i, array) for i, array in enumerate(arrays))


def layout_key(tree):
    if is_structure(tree):
        return literal_key(tree)
    # Identity-based nodes acquire structural keys. Stored factor records already
    # implement value equality, including integer and polynomial dimensions.
    if isinstance(tree, (Operator, Query, Method)) or (
        isinstance(tree, PyTreeNode) and type(tree).__eq__ is object.__eq__
    ):
        return type(tree), tuple(
            (literal_key if f.metadata.get("static") else layout_key)(getattr(tree, f.name))
            for f in dataclass_fields(type(tree))
        )
    if isinstance(tree, (tuple, list)):
        return type(tree), tuple(map(layout_key, tree))
    if isinstance(tree, dict):
        return dict, tuple((layout_key(key), layout_key(part)) for key, part in tree.items())
    return tree


def input_slots(layout: InputLayout) -> tuple[InputSlot, ...]:
    """The input slots of a layout, in slot order."""
    found = {slot.index: slot for slot in array_leaves(layout.tree) if isinstance(slot, InputSlot)}
    return tuple(found[index] for index in sorted(found))
