"""PyTorch graph boundaries for structural planning and numerical execution.

AOT traces the tensor operations of a query builder under `nonstrict_trace`.
Before that boundary, Dynamo reads the arguments, receiver and captures so
it can guard their structure and track the tensors as graph inputs. The
builder must be pure. Its code, classes and helper definitions stay fixed.

A record contributes only its type and the structure of its fields to the graph
description. Never save an argument or a trace on the decorated function.
"""

from contextvars import ContextVar, Token
from copy import copy
from dataclasses import dataclass, fields, is_dataclass
from enum import Enum
from inspect import isroutine
from types import FunctionType, MethodType, ModuleType, SimpleNamespace
from typing import Any, Generic, TypeVar

import numpy as np
from torch import SymBool, SymFloat, SymInt, Tensor
from torch.compiler import assume_constant_result, is_compiling, nonstrict_trace
from torch.fx.experimental.symbolic_shapes import guard_scalar
from torch.fx.node import base_types
from torch.nn import Module
from torch.utils._pytree import register_pytree_node, tree_flatten

from ..fields import PyTreeNode
from .capture import ComputeBoundary
from .captures import global_names, in_library

# What Dynamo can pass into a traced call, alone or as the leaves of a PyTree.
_LEAVES = (*base_types, type(None))
# What PyTorch keeps of a module, which Dynamo passes with the module.
_MODULE_STATE = frozenset(vars(Module())) - {"training", "_modules"}


@dataclass
class _Trial:
    """Dynamo's trial run of a builder, and the error that run raised.

    Dynamo reports any exception of a nonstrict call as an unsupported output
    type. The trial run keeps the error instead, and `_raise_failure` raises it
    where Dynamo reports an exception by its message.
    """

    token: Token | None = None
    error: Exception | None = None


_trial: ContextVar[_Trial | None] = ContextVar("structax_torch_trial", default=None)


@assume_constant_result
def _begin_trial():
    trial = _Trial()
    trial.token = _trial.set(trial)
    return True


def _graphable(value):
    return all(isinstance(leaf, _LEAVES) for leaf in tree_flatten(value)[0])


def _get(fn, kind, key):
    if kind == "cell":
        return fn.__closure__[key].cell_contents
    if kind == "global":
        return fn.__globals__[key]
    return fn.__defaults__[key] if kind == "default" else fn.__kwdefaults__[key]


def _read(fn, layout):
    """Read captured values in Dynamo so it guards replacements and tracks tensors."""
    slots, helpers = layout
    return (
        {(kind, key): _hand(_get(fn, kind, key)) for kind, key in slots},
        {(kind, key): _read(_get(fn, kind, key), inner) for kind, key, inner in helpers},
    )


def _bind(fn, state, bind_factory):
    """Bind the supplied values into the function and its local helpers."""
    handed, nested = state
    defaults: list[object] = list(fn.__defaults__ or ())
    keywords: dict[str, object] = dict(fn.__kwdefaults__ or {})
    bindings = []
    for (kind, key), item in handed.items():
        value = _received(item)
        if kind == "default":
            defaults[key] = value
        elif kind == "keyword":
            keywords[key] = value
        else:
            bindings.append((kind, key, value))
    for (kind, key), inner in nested.items():
        bindings.append((kind, key, _bind(_get(fn, kind, key), inner, bind_factory)))
    if fn.__defaults__:
        bindings.append(("defaults", None, tuple(defaults)))
    if fn.__kwdefaults__:
        bindings.append(("keywords", None, keywords))
    return bind_factory(fn, bindings) if bindings else fn


def _captures(fn, seen=()):
    found: list[tuple[str, str | int, Any]] = []
    for index, cell in enumerate(fn.__closure__ or ()):
        try:
            found.append(("cell", index, cell.cell_contents))
        except ValueError:  # Assigned after the function was defined.
            continue
    scope = fn.__globals__
    found.extend(("global", name, scope[name]) for name in sorted(global_names(fn.__code__, scope)))
    found.extend(("default", i, value) for i, value in enumerate(fn.__defaults__ or ()))
    found.extend(("keyword", name, value) for name, value in (fn.__kwdefaults__ or {}).items())
    slots, helpers = [], []
    for kind, key, value in found:
        if isinstance(value, FunctionType):
            if not in_library(value) and value not in seen and kind in ("cell", "global"):
                helpers.append((kind, key, _captures(value, (*seen, fn))))
        elif not (isinstance(value, (ModuleType, type)) or isroutine(value)):
            slots.append((kind, key))
    return tuple(slots), tuple(helpers)


@assume_constant_result
def _capture_layout(computed, select_backend):
    """Discover only the names a builder reads. All argument values stay in Dynamo."""
    select_backend("torch")
    return _captures(computed.build_queries)


@nonstrict_trace
def _evaluate(computed, args, kwargs, state, bound):
    try:
        build = _bind(computed.build_queries, state, computed.bind_factory)
        positional = tuple(_received(value) for value in args)
        if bound:
            # Match the eager public signature. A bound receiver is never argument zero.
            build = MethodType(build, positional[0])
            positional = positional[1:]
        keywords = {name: _received(value) for name, value in kwargs.items()}
        return computed.execute(build, positional, keywords)
    except Exception as error:
        trial = _trial.get()
        if trial is None or not is_compiling():
            raise
        trial.error = error
        return None


@assume_constant_result
def _raise_failure():
    trial = _trial.get()
    if trial is None or trial.token is None:
        raise RuntimeError("No active Torch capture")
    _trial.reset(trial.token)
    if trial.error is not None:
        raise trial.error
    return True


_Context = TypeVar("_Context")


@dataclass(frozen=True)
class _Record(Generic[_Context]):
    """Static context and the graph inputs needed to reconstruct one instance."""

    kind: _Context
    attributes: dict[str, Any] | tuple[Any, ...] | None
    module: Module | None = None


# A boundary contributes only its three functions. Captured data crosses
# separately via _read. An invocation never mutates the policy of a builder.
register_pytree_node(
    ComputeBoundary,
    lambda b: ([], (b.build_queries, b.bind_factory, b.execute)),
    lambda _, context: ComputeBoundary(*context),
)
register_pytree_node(
    _Record,
    lambda record: ([record.attributes, record.module], record.kind),
    lambda children, kind: _Record(kind, *children),
)


@assume_constant_result
def _attributes(kind):
    if is_dataclass(kind):
        return tuple(field.name for field in fields(kind))
    if kind is SimpleNamespace or (
        not in_library(kind)
        and any("__dict__" in vars(base) for base in kind.__mro__)
        and not any(base.__dict__.get("__slots__") for base in kind.__mro__)
    ):
        return ()
    raise TypeError(
        f"Cannot capture {kind.__qualname__} in a compiled query builder. "
        "Pass tensors, a dataclass or a registered PyTree."
    )


@assume_constant_result
def _cyclic_input():
    raise ValueError("Cyclic inputs cannot be captured in a compiled query builder")


def contains_shared(value):
    """Check both recovery trees before ordinary status inspection starts."""
    if getattr(type(value), "_preserve_sharing", False):
        return True
    if isinstance(value, dict):
        return any(contains_shared(x) for x in value.values())
    if isinstance(value, (tuple, list)):
        return any(contains_shared(x) for x in value)
    if is_dataclass(value):
        return any(
            contains_shared(getattr(value, f.name))
            for f in fields(value)
            if not f.metadata.get("static")
        )
    return False


def _split_shared(value, nodes, arrays):
    """Collect the sharing-preserving nodes of a tree and the tensors beside them."""
    if isinstance(value, Tensor):
        arrays.append(value)
    elif getattr(type(value), "_preserve_sharing", False):
        nodes.append(value)
    elif isinstance(value, dict):
        for x in value.values():
            _split_shared(x, nodes, arrays)
    elif isinstance(value, (tuple, list)):
        for x in value:
            _split_shared(x, nodes, arrays)
    elif is_dataclass(value):
        for f in fields(value):
            if not f.metadata.get("static"):
                _split_shared(getattr(value, f.name), nodes, arrays)


def _hand(value, path=()):
    """Expose fields to Dynamo without keeping the source object as a constant."""
    if isinstance(value, np.dtype):
        return _Record(np.dtype, (value.str,))
    if isinstance(value, (Enum, type)):
        return _Record(value, None)
    if isinstance(value, _LEAVES):
        return value
    if type(value) is tuple:
        return tuple(_hand(item, path) for item in value)
    if any(value is seen for seen in path):
        _cyclic_input()
    nested = (*path, value)
    if type(value) is list:
        return [_hand(item, nested) for item in value]
    if type(value) is dict:
        return {name: _hand(item, nested) for name, item in value.items()}
    if isinstance(value, Module):
        attributes = {
            name: _hand(item, nested)
            for name, item in vars(value).items()
            if name not in _MODULE_STATE
        }
        return _Record(type(value), attributes, value)
    if type(value) is frozenset or (isinstance(value, tuple) and hasattr(type(value), "_fields")):
        return _Record(type(value), tuple(_hand(child, nested) for child in value))
    # The native registry keeps static fields in tree metadata. FX cannot
    # represent arbitrary dataclasses there, so expose our record fields here.
    if not isinstance(value, PyTreeNode) and _graphable(value):
        return value
    names = _attributes(type(value))
    # A dataclass can declare slots and also set attributes in __post_init__.
    attributes = {
        name: _hand(getattr(value, name), nested) for name in names if hasattr(value, name)
    }
    if not isinstance(value, PyTreeNode) and hasattr(value, "__dict__"):
        for name, child in vars(value).items():
            if name not in attributes:
                attributes[name] = _hand(child, nested)
    return _Record(type(value), attributes)


def _received(item, *, structural=False):
    # Dynamo can generalize a changed numeric literal to a symbolic scalar.
    # Structural numbers are part of the plan key. Guard their actual value.
    if structural and isinstance(item, (SymBool, SymFloat, SymInt)):
        return guard_scalar(item)
    if type(item) is tuple:
        return tuple(_received(v, structural=structural) for v in item)
    if type(item) is list:
        return [_received(v, structural=structural) for v in item]
    if type(item) is dict:
        return {name: _received(v, structural=structural) for name, v in item.items()}
    if not isinstance(item, _Record):
        return item
    if item.attributes is None or isinstance(item.kind, Enum):
        return item.kind
    if isinstance(item.attributes, tuple):
        if item.kind is np.dtype:
            return np.dtype(item.attributes[0])
        values = tuple(_received(x, structural=structural) for x in item.attributes)
        return item.kind(*values) if issubclass(item.kind, tuple) else item.kind(values)
    node: Any
    if item.module is not None:
        node = copy(item.module)
    elif item.kind is SimpleNamespace:
        node = SimpleNamespace()
    else:
        node = object.__new__(item.kind)
    structural = structural or isinstance(node, PyTreeNode)
    for name, value in item.attributes.items():
        object.__setattr__(node, name, _received(value, structural=structural))
    return node


def compiled_compute(computed, receiver, args, kwargs, select_backend):
    """Run a compute function where Dynamo is tracing."""
    layout = _capture_layout(computed, select_backend)
    if receiver is not None:
        args = (receiver, *args)
    args, kwargs = _hand(args), _hand(kwargs)
    state = _read(computed.build_queries, layout)
    _begin_trial()
    try:
        return _evaluate(computed, args, kwargs, state, receiver is not None)
    finally:
        _raise_failure()


@assume_constant_result
def _setup(select_backend):
    select_backend("torch")
    return True


@dataclass(frozen=True)
class _Slot:
    index: int


def _slot(array, arrays):
    """The position of an output, with one position for all of its aliases."""
    for i, seen in enumerate(arrays):
        if seen is array:
            return _Slot(i)
    arrays.append(array)
    return _Slot(len(arrays) - 1)


def _layout(value, arrays=None):
    # Dynamo rebuilds nonstrict outputs without a Python source. It cannot
    # rebuild the native registry's Literal records or nested TreeSpecs there.
    # Reduce the template to classes, field names, literals and slot indices.
    if arrays is not None and isinstance(value, (PyTreeNode, Tensor)):
        # Use the native storage map for each handle, including those nested
        # in an application dataclass that has no PyTree registration.
        leaves, spec = tree_flatten(value)
        return _layout(spec.unflatten([_slot(leaf, arrays) for leaf in leaves]))
    if isinstance(value, np.dtype):
        return np.dtype, value.str
    if isinstance(value, _Slot):
        return _Slot, value.index
    if isinstance(value, (tuple, list, frozenset)):
        return type(value), tuple(_layout(x, arrays) for x in value)
    if type(value) is dict:
        return dict, tuple((key, _layout(v, arrays)) for key, v in value.items())
    if not is_dataclass(value):
        return None, value
    return type(value), tuple(
        (f.name, _layout(getattr(value, f.name), arrays)) for f in fields(value)
    )


def _restore(layout, arrays):
    kind, value = layout
    if kind is np.dtype:
        return np.dtype(value)
    if kind is _Slot:
        return arrays[value]
    if kind in (tuple, list, frozenset):
        return kind(_restore(x, arrays) for x in value)
    if kind is dict:
        return {key: _restore(item, arrays) for key, item in value}
    if kind is None:
        return value
    if issubclass(kind, tuple):
        return kind(*(_restore(x, arrays) for x in value))
    node = object.__new__(kind)
    for name, item in value:
        object.__setattr__(node, name, _restore(item, arrays))
    return node


@nonstrict_trace
def _handle(call):
    try:
        function, policy = call.kind
        assert isinstance(call.attributes, tuple)
        # Limits participate in plan keys even though they aren't PyTreeNodes.
        positional = tuple(_received(value, structural=True) for value in call.attributes)
        result = function(*positional, *policy)
        arrays: list[Tensor] = []
        layout = _layout(result, arrays)
        return _Record(layout, tuple(arrays))
    except Exception as error:
        trial = _trial.get()
        if trial is None or not is_compiling():
            raise
        trial.error = error
        return None


def compiled_handle(function, args, policy, select_backend):
    """Capture factor construction or recovery and expose its fields to later builders."""
    _setup(select_backend)
    call = _Record((function, policy), tuple(_hand(value) for value in args))
    _begin_trial()
    try:
        result = _handle(call)
    finally:
        _raise_failure()
    assert result is not None  # _raise_failure has propagated any trial exception.
    return _restore(result.kind, result.attributes)


def compiled_nodes(function, tree, select_backend):
    """Transform a tree that holds shared handles beside other records.

    Only the handles and the tensors cross the boundary, in one call that keeps
    their aliases. Dynamo rebuilds the other records, whose static fields can hold
    rules and nested tree definitions that no graph output can represent.
    """
    nodes: list[Any] = []
    arrays: list[Tensor] = []
    _split_shared(tree, nodes, arrays)
    parts = (tuple(nodes), tuple(arrays))
    handled: Any = compiled_handle(function, (parts,), (), select_backend)
    known = [
        pair for old, new in zip(parts, handled, strict=True) for pair in zip(old, new, strict=True)
    ]
    return function(tree, *known)
