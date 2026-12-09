"""InputLayout and values.

Queries split into a hashable structure, which holds everything static, and the tuple
of arrays they refer to. Two leaves that hold the same array object share a slot, which
is how the planner knows that the `A` in `kron(A, B)` and the `A` in `kron(A, D)` are
one matrix. The structure includes the backend, so a plan is never reused across
backends.
"""

from collections.abc import Mapping
from dataclasses import dataclass, replace
from functools import cached_property
from operator import index as integer_index
from types import CellType, FunctionType, ModuleType
from typing import Any

import numpy as np

from ..algebra import TensorNode, Wire
from ..backends import backend_of, canonical_dtype
from ..errors import Unsupported
from ..fields import (
    ShapeOnlyArray,
    Structured,
    array_leaves,
    copy_structure,
    dataclass_fields,
    is_structure,
    literal_key,
    map_container,
    map_leaves,
    static,
)
from ..kernels import Poly
from ..methods import Method
from ..operators import Inverse, Operator
from ..operators.helpers import coordinate_input
from ..queries import Query

Array = Any


@dataclass(frozen=True)
class _Factory(Structured):
    """A Python factory with its captured array storage exposed to slot binding.

    Rebuild only the captured cells and globals; ordinary Python state (for example
    a list recording factory calls) retains its original identity.
    """

    function: Any = static()
    bindings: tuple

    @property
    def __name__(self):
        return self.function.__name__

    def __call__(self, *args, **kwargs):
        fn = self.function
        namespace = fn.__globals__
        cells = list(fn.__closure__ or ())
        defaults, keywords = fn.__defaults__, fn.__kwdefaults__
        for kind, key, value in self.bindings:
            if kind == "cell":
                cells[key] = CellType(value)
            elif kind == "global":
                if namespace is fn.__globals__:
                    namespace = dict(namespace)
                namespace[key] = value
            elif kind == "defaults":
                defaults = value
            else:
                keywords = value
        bound = FunctionType(fn.__code__, namespace, fn.__name__, defaults, tuple(cells) or None)
        bound.__kwdefaults__ = keywords
        return bound(*args, **kwargs)


def _capture_factory(node):
    if not isinstance(node, Method):
        return node
    fn = getattr(node, "preconditioner", None)
    if not isinstance(fn, FunctionType):
        return node
    bindings = []

    def capture(kind, key, value):
        if any(
            not isinstance(a, ModuleType) and hasattr(a, "shape") and hasattr(a, "dtype")
            for a in array_leaves(value)
        ):
            bindings.append((kind, key, value))

    for index, cell in enumerate(fn.__closure__ or ()):
        try:
            value = cell.cell_contents
        except ValueError:
            continue
        capture("cell", index, value)
    for name in dict.fromkeys(fn.__code__.co_names):
        if name in fn.__globals__:
            capture("global", name, fn.__globals__[name])
    capture("defaults", None, fn.__defaults__)
    capture("keywords", None, fn.__kwdefaults__)
    return replace(node, preconditioner=_Factory(fn, tuple(bindings))) if bindings else node


def _capture_methods(tree):
    if isinstance(tree, (Query, Method)):
        node = _capture_factory(tree)
        changes = {}
        for field in dataclass_fields(type(node)):
            if not field.metadata.get("static"):
                old = getattr(node, field.name)
                new = _capture_methods(old)
                if new is not old:
                    changes[field.name] = new
        if changes:
            node = copy_structure(node)
            for name, value in changes.items():
                object.__setattr__(node, name, value)
        return node
    if isinstance(tree, (tuple, list, Mapping)):
        return map_container(tree, lambda _, part: _capture_methods(part))
    return tree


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
        return _key(self.tree)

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
class Batch(Structured):
    """Independent queries with explicit leading axes and one scalar structure.

    Construct with ``stx.batch``. Batch extents and input broadcasting belong to
    execution, never to the structural cache key. This is not a linear operator.
    """

    layout: InputLayout = static()
    arrays: tuple
    shape: tuple[int, ...] = static()
    ndims: tuple[int, ...] = static()


def batch_queries(function, arrays, ndims):
    """Bind a structural factory using shape-only slices, without reading values."""
    if isinstance(ndims, tuple):
        dimensions = ndims
    else:
        dimensions = (ndims,) * len(arrays)
    if not arrays or len(dimensions) != len(arrays):
        raise ValueError("batch needs arrays and one ndims entry per array")
    counts, shapes, proxies, bindings, shared = [], [], [], {}, {}
    for array, count in zip(arrays, dimensions, strict=True):
        if isinstance(count, (bool, np.bool_)):
            raise TypeError("ndims must contain nonnegative integers")
        count = integer_index(count)
        if not hasattr(array, "shape") or not hasattr(array, "dtype"):
            raise TypeError("batch inputs must be arrays")
        if not 0 <= count <= len(array.shape):
            raise ValueError("ndims must be between zero and the input rank")
        shapes.append(tuple(array.shape[:count]))
        counts.append(count)
        proxy = shared.setdefault(
            (id(array), count), ShapeOnlyArray(tuple(array.shape[count:]), canonical_dtype(array))
        )
        proxies.append(proxy)
        bindings[id(proxy)] = array, count
    if not any(counts):
        raise ValueError("batch needs at least one leading batch axis")
    shape = np.broadcast_shapes(*shapes)
    queries = function(*proxies)

    def validate(tree):
        if isinstance(tree, Query):
            return
        if isinstance(tree, (tuple, list, Mapping)):
            for child in tree.values() if isinstance(tree, Mapping) else tree:
                validate(child)
            return
        raise TypeError("batch function must return a query or a tree of queries")

    validate(queries)
    structure, leaves = separate_inputs(queries, backend=backend_of(*arrays).name)
    if not leaves:
        raise ValueError("batch function must use at least one array")
    bound = tuple(bindings.get(id(leaf), (leaf, 0)) for leaf in leaves)
    # Captured arrays are shared inputs, and still participate in backend validation.
    backend_of(*(array for array, _ in bound), *arrays)
    return Batch(structure, tuple(a for a, _ in bound), shape, tuple(n for _, n in bound))


def separate_inputs(
    queries: Any, *, backend: str | None = None
) -> tuple[InputLayout, tuple[Array, ...]]:
    """The structure of a pytree of queries, and its arrays in slot order. Containers
    are tuples, lists and dicts. Pass `backend` to split something whose leaves are
    not arrays, such as an operator inside a program being built."""
    if isinstance(queries, Batch):
        if backend_of(*queries.arrays).name != queries.layout.backend:
            raise ValueError("The batch arrays differ from its bound backend")
        if len(queries.arrays) != len(queries.ndims):
            raise ValueError("The batch input count differs from its binding")
        for array, ndim, slot in zip(
            queries.arrays, queries.ndims, input_slots(queries.layout), strict=True
        ):
            if (
                tuple(array.shape[ndim:]) != slot.shape
                or canonical_dtype(array.dtype, key=slot.dtype == "key") != slot.dtype
            ):
                raise ValueError("The batch array shape or dtype differs from its binding")
            if np.broadcast_shapes(tuple(array.shape[:ndim]), queries.shape) != queries.shape:
                raise ValueError("The batch leading shape differs from its binding")
        return queries.layout, queries.arrays
    arrays = []
    slots_by_identity = {}

    def encode(path, value, *, key=False):
        if isinstance(value, InputSlot):
            return value
        if key or hasattr(value, "shape") and hasattr(value, "dtype"):
            identity = (id(value), key)
            if identity not in slots_by_identity:
                dtype = canonical_dtype(value, key=key)
                slots_by_identity[identity] = InputSlot(len(arrays), tuple(value.shape), dtype)
                arrays.append(value)
            return slots_by_identity[identity]
        return value

    tree = map_leaves(
        _capture_methods(queries),
        encode,
        key_function=lambda path, value: encode(path, value, key=True),
    )
    if backend is None:
        if any(
            not any(
                hasattr(array, protocol)
                for protocol in ("__array__", "__dlpack__", "__jax_array__")
            )
            for array in arrays
        ):
            raise Unsupported(
                "Cannot infer the backend of a non-array leaf; pass backend= to separate_inputs()."
            )
        backend = backend_of(*arrays).name
    return InputLayout(tree, backend), tuple(arrays)


def bind_inputs(layout: InputLayout, values: tuple[Any, ...]) -> Any:
    """The inverse of `split`. The values may be arrays or the symbolic values of a
    program being built."""
    return map_leaves(
        layout.tree, lambda _, part: values[part.index] if isinstance(part, InputSlot) else part
    )


def strong_arrays(arrays, backend, structure):
    """Bind each input once, preserving coordinate bounds across backend integer widths."""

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


def separated_slots(expected: InputLayout, actual: InputLayout) -> tuple[str, str] | None:
    """The paths of two places that share one array in `expected` but hold different
    arrays in `actual`, as when `jax.jit` traces each occurrence of a passed array on
    its own; None when the structures differ otherwise or not at all."""
    if expected.backend != actual.backend:
        return None
    expected_at = {}
    signatures = {}
    first = {}
    separated = None

    def record(path, slot):
        if isinstance(slot, InputSlot):
            expected_at[path] = slot
        return slot

    def align(path, slot):
        nonlocal separated
        if not isinstance(slot, InputSlot) or path not in expected_at:
            return slot
        original = expected_at[path]
        index = signatures.setdefault(slot.index, original.index)
        previous, where = first.setdefault(original.index, (slot.index, path))
        if previous != slot.index and separated is None:
            separated = (where, path)
        return replace(slot, index=index)

    map_leaves(expected.tree, record)
    aligned = map_leaves(actual.tree, align)
    return separated if InputLayout(aligned, actual.backend) == expected else None


def input_path(layout: InputLayout, operator: Any) -> str:
    """Where an operator sits in the queries, written as the user would:
    `K.terms[0].factors[1]`."""
    key = _key(operator)

    def walk(tree, name):
        if isinstance(tree, Query):
            root = tree.operator
            if isinstance(root, Inverse):
                root = root.operand
            yield from walk(root, "K")
            if tree.method is not None:
                yield from walk(tree.method, "method")
        elif isinstance(tree, (Operator, Method)):
            if _key(tree) == key:
                yield name
            for item in dataclass_fields(type(tree)):
                if not item.metadata.get("static"):
                    yield from walk(getattr(tree, item.name), f"{name}.{item.name}")
        elif isinstance(tree, (tuple, list)):
            for index, part in enumerate(tree):
                yield from walk(part, f"{name}[{index}]")
        elif isinstance(tree, dict):
            for label, part in tree.items():
                yield from walk(part, f"{name}[{label!r}]")

    try:
        return next(walk(layout.tree, "K"))
    except StopIteration:
        raise ValueError("operator does not occur in the layout") from None


def _key(tree):
    if is_structure(tree):
        return literal_key(tree)
    if isinstance(tree, (Operator, Query, Method, _Factory, TensorNode, Wire)):
        return type(tree), tuple(
            (literal_key if f.metadata.get("static") else _key)(getattr(tree, f.name))
            for f in dataclass_fields(type(tree))
        )
    if isinstance(tree, (tuple, list)):
        return type(tree), tuple(map(_key, tree))
    if isinstance(tree, dict):
        return dict, tuple((_key(key), _key(part)) for key, part in tree.items())
    return tree


def input_slots(layout: InputLayout) -> tuple[InputSlot, ...]:
    """The input slots of a layout, in slot order."""
    found = {slot.index: slot for slot in array_leaves(layout.tree) if isinstance(slot, InputSlot)}
    return tuple(found[index] for index in sorted(found))
