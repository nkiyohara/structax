"""InputLayout and values.

Queries split into a hashable structure, which holds everything static, and the tuple
of arrays they refer to. Two leaves that hold the same array object share a slot, which
is how the planner knows that the `A` in `kron(A, B)` and the `A` in `kron(A, D)` are
one matrix. The structure includes the backend, so a plan is never reused across
backends.
"""

from collections.abc import Mapping
from dataclasses import dataclass, replace
from operator import index as integer_index
from types import CellType, FunctionType, ModuleType
from typing import Any
from weakref import WeakKeyDictionary

import numpy as np

from ..algebra import TensorNetwork
from ..backends import backend_key, backend_of, canonical_dtype
from ..fields import (
    PyTreeNode,
    ShapeOnlyArray,
    array_leaves,
    copy_structure,
    dataclass_fields,
    map_container,
    map_leaves,
    static,
)
from ..ir.layout import InputLayout as InputLayout
from ..ir.layout import InputSlot as InputSlot
from ..ir.layout import bind_inputs as bind_inputs
from ..ir.layout import input_slots, layout_key, separate_storage
from ..ir.layout import strong_arrays as strong_arrays
from ..methods import Method
from ..operators import Operator
from ..queries import Query, TensorEntries, query_name

Array = Any


@dataclass(frozen=True, eq=False)
class _Factory(PyTreeNode):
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
        return _rebind(self.function, self.bindings)(*args, **kwargs)


def _rebind(fn, bindings):
    namespace = fn.__globals__
    cells = list(fn.__closure__ or ())
    defaults, keywords = fn.__defaults__, fn.__kwdefaults__
    for kind, key, value in bindings:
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
    return bound


def bind_factory(function, bindings):
    """Bind explicit inputs to the captured variables of a Python query factory."""
    return _Factory(function, tuple(bindings))


_templates = WeakKeyDictionary()


def _static_template(fn, bindings):
    # Repeated binding of one builder must preserve its structural identity.
    # Keeping the original function here would keep its captured tracers alive.
    slots = tuple((kind, key) for kind, key, _ in bindings)
    templates = _templates.setdefault(fn, {})
    if slots not in templates:
        template = _rebind(fn, [(kind, key, None) for kind, key in slots])
        namespace = {
            k: template.__globals__[k]
            for k in (*fn.__code__.co_names, "__builtins__")
            if k in template.__globals__
        }
        static_fn = FunctionType(
            fn.__code__, namespace, fn.__name__, template.__defaults__, template.__closure__
        )
        static_fn.__kwdefaults__ = template.__kwdefaults__
        templates[slots] = static_fn
    return templates[slots]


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
    if not bindings:
        return node
    return replace(node, preconditioner=bind_factory(_static_template(fn, bindings), bindings))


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


def require_query(tree):
    """Return a query, interpreting a bare tensor network as a contraction."""
    if isinstance(tree, TensorNetwork):
        return TensorEntries(operator=tree)
    if not isinstance(tree, Query):
        array = not isinstance(tree, Operator) and hasattr(tree, "shape") and hasattr(tree, "dtype")
        given = "an array" if array else type(tree).__name__
        raise TypeError(
            f"Expected a query, got {given}. Pass K @ b, stx.solve(K, b), or stx.logdet(K) "
            "to stx.compute or stx.plan."
        )
    return tree


def query_leaves(tree):
    """The queries of a container in traversal order."""
    if isinstance(tree, Mapping):
        for child in tree.values():
            yield from query_leaves(child)
    elif isinstance(tree, (tuple, list)):
        for child in tree:
            yield from query_leaves(child)
    else:
        yield require_query(tree)


@dataclass(frozen=True, eq=False)
class Batch(PyTreeNode):
    """Independent queries with explicit leading axes and one scalar structure.

    Construct with ``stx.batch``. Batch extents and input broadcasting belong to
    execution, never to the structural cache key. This is not a linear operator.
    """

    layout: InputLayout = static()
    arrays: tuple
    shape: tuple[int, ...] = static()
    ndims: tuple[int, ...] = static()

    def __repr__(self):
        labels = []
        for q in query_leaves(self.layout.tree):
            name = query_name(type(q))
            if name == "apply" and q.operator.inverse_source is not None:
                name = "solve"
            labels.append(f"{name}(…)")
        query = labels[0] if len(labels) == 1 else "(" + ", ".join(labels) + ")"
        return f"Batch(shape={self.shape}, ndims={self.ndims}, query={query})"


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
        if isinstance(tree, (Query, TensorNetwork)):
            return
        if isinstance(tree, (tuple, list, Mapping)):
            for child in tree.values() if isinstance(tree, Mapping) else tree:
                validate(child)
            return
        raise TypeError("batch function must return a query or a tree of queries")

    validate(queries)
    structure, leaves = separate_inputs(queries, backend=backend_key(*arrays))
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
        if backend_key(*queries.arrays) != queries.layout.backend:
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
    return separate_storage(_capture_methods(queries), backend=backend)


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
    key = layout_key(operator)

    def walk(tree, name):
        if isinstance(tree, Query):
            root = tree.operator
            if getattr(root, "inverse_source", None) is not None:
                root = root.operand
            yield from walk(root, "K")
            if tree.method is not None:
                yield from walk(tree.method, "method")
        elif isinstance(tree, (Operator, Method)):
            if layout_key(tree) == key:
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


def torch_input_binding(layout):
    """Prepare the static PyTree matcher used when Dynamo traces a prebuilt plan."""
    from torch import Tensor
    from torch.utils._pytree import tree_flatten

    from ..backends.torch import numpy_dtype

    slots, tree = tree_flatten(layout.tree)
    count = len(input_slots(layout))

    def bind(queries):
        arrays = [None] * count
        for slot, value in zip(slots, tree.flatten_up_to(queries), strict=True):
            if not isinstance(value, Tensor) or tuple(value.shape) != slot.shape:
                raise ValueError("The query structure differs from this plan")
            dtype = numpy_dtype(value.dtype)
            if not (dtype.kind in "iu" if slot.dtype == "key" else dtype == slot.dtype):
                raise ValueError("The query dtype differs from this plan")
            previous = arrays[slot.index]
            if previous is not None and previous is not value:
                raise ValueError("This plan shares an input array at two query paths")
            arrays[slot.index] = value
        return tuple(arrays)

    return bind
