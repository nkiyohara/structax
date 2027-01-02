"""The PyTorch backend.

The same plans run on torch tensors: a backend is a table of routines for the kernels,
and nothing above `structax.backends` names one. `implicit` is a
`torch.autograd.Function` whose derivatives call the plan's pullback and tangent
programs, as in JAX. Preplanned tensor execution can be captured by
`torch.compile`. Randomness comes from a key that the user passes, as with JAX.

Import this module only when torch is installed; `backends.backend_of` does so when it
meets a tensor.
"""

import os
from collections.abc import Callable
from contextvars import ContextVar, Token
from dataclasses import dataclass, field, is_dataclass
from enum import Enum
from functools import partial, wraps
from math import isnan
from operator import index as integer_index
from threading import RLock
from types import (
    BuiltinFunctionType,
    BuiltinMethodType,
    FunctionType,
    MethodType,
    ModuleType,
    SimpleNamespace,
)
from typing import Any, TypeGuard
from warnings import warn

import array_api_compat.torch as xp
import numpy as np
import torch
import torch._functorch.eager_transforms as _transforms
from torch.autograd import forward_ad
from torch.fx.experimental.symbolic_shapes import guard_scalar
from torch.utils._device import DeviceContext
from torch.utils._pytree import (
    TreeSpec,
    register_constant,
    tree_flatten,
    tree_map,
    tree_unflatten,
)

from ..errors import Unsupported
from ..fields import PyTreeNode, dataclass_fields
from ..limits import Limits
from . import torch_capture as _torch_capture  # noqa: F401
from . import torch_lapack, torch_registration
from .array_api import ArrayAPIBackend
from .base import (
    Backend,
    any_subnormal,
    array_namespace,
    complex_parts,
    component_abs,
    fft_normalization,
    is_zero,
    sum_squares,
    working_dtype,
)
from .guarded_accuracy import (
    torch_call_in_compiled_vmap,
    torch_in_compiled_vmap,
)
from .krylov import Krylov
from .lapack import sylvester_triangular
from .registration import initialize_kernels
from .sketches import leave_one_out
from .small_product import (
    SMALL_PRODUCT_EAGER_CUDA_MIN_BATCH,
    SMALL_PRODUCT_GPU_MIN_BATCH,
    batch_size_for,
    fused_sum_matmul,
    small_product_max_abs,
    small_product_shape,
)
from .structured import Recurrences
from .table import HOST_PENCILS, Capability, array_capability
from .torch_capture import (
    _LEAVES,
    _attributes,
    _cyclic_input,
    _graphable,
    _Slot,
    _slot,
)
from .torch_closures import (
    _capture_checks as _capture_checks,
)
from .torch_closures import (
    _capture_owners as _capture_owners,
)
from .torch_closures import (
    checked_call,
    defer_refusal,
    raise_refusal,
    run_differentiated,
)
from .torch_closures import (
    static_check as static_check,
)
from .torch_loops import (
    conditional,
    conjugate_gradient,
    mapped,
    scan,
    set_at,
    while_loop,
    with_selection,
)
from .torch_scaling import accuracy, frexp, in_dynamo_vmap, ldexp, numpy_dtype, reads_parts


@torch.compiler.assume_constant_result
def fullgraph():
    # Only the root translator knows the caller's fullgraph policy. Inlined
    # frames can forbid graph breaks even when the outer call permits them.
    from torch._dynamo.symbolic_convert import InstructionTranslator

    return InstructionTranslator.current_tx().output.root_tx.one_graph


_torch_box = SimpleNamespace()


@torch.compiler.assume_constant_result
def setup_backend(initialize) -> bool:
    """Initialize the PyTorch backend and capture PyTree registrations outside Dynamo."""
    initialize()
    return True


class _NaN:
    """Marker for float('nan') returned across nonstrict_trace."""


_TORCH_TO_NUMPY: dict[torch.dtype, np.dtype] = {
    torch.bool: np.dtype(np.bool_),
    torch.int8: np.dtype(np.int8),
    torch.int16: np.dtype(np.int16),
    torch.int32: np.dtype(np.int32),
    torch.int64: np.dtype(np.int64),
    torch.uint8: np.dtype(np.uint8),
    torch.float16: np.dtype(np.float16),
    torch.float32: np.dtype(np.float32),
    torch.float64: np.dtype(np.float64),
    torch.complex64: np.dtype(np.complex64),
    torch.complex128: np.dtype(np.complex128),
}
_NUMPY_TO_TORCH: dict[np.dtype, torch.dtype] = {v: k for k, v in _TORCH_TO_NUMPY.items()}


def fast_numpy_dtype(dtype: torch.dtype) -> np.dtype:
    mapped = _TORCH_TO_NUMPY.get(dtype)
    if mapped is not None:
        return mapped
    return numpy_dtype(dtype)


@torch.compiler.assume_constant_result
def _domain_field_partition(kind):
    data: list[str] = []
    static: list[str] = []
    for item in dataclass_fields(kind):
        (static if item.metadata.get("static") else data).append(item.name)
    return tuple(data), tuple(static)


@torch.compiler.assume_constant_result
def _domain_dataclass_fields(kind):
    if not is_dataclass(kind):
        return None
    names = tuple(item.name for item in dataclass_fields(kind))
    if "rules" in names and "kernels" in names and "providers" in names:
        return False
    return names


_REC_TAG = "__structax_domain_record__"
_OPAQUE_RESET_SENTINEL = "__structax_opaque_epoch__"
_PERMANENT_OPAQUE_TYPES = (
    type,
    Enum,
    ModuleType,
    FunctionType,
    MethodType,
    BuiltinFunctionType,
    BuiltinMethodType,
)


@dataclass(eq=False, slots=True)
class _OpaqueTable:
    """The slots pinned for one lifetime, by object identity and by equality key."""

    ids: dict[int, str] = field(default_factory=dict)
    equal: dict[tuple[type, Any], str] = field(default_factory=dict)
    slots: list[str] = field(default_factory=list)


_opaque_box = SimpleNamespace()
_opaque_permanent = _OpaqueTable()
_opaque_instances = _OpaqueTable()
_opaque_counter = 0
_OPAQUE_ATTEMPTS = 8
# Guards every lookup, allocation and pruning of the tables above. It is reentrant
# because hashing, comparing or finalizing a user's value can pin another one.
_opaque_lock = RLock()


def _prune_opaque_on_dynamo_reset() -> None:
    """Drop instance slots once `torch._dynamo.reset()` has discarded compiled graphs.

    That reset is the explicit way to release opaque slots. Call it only while no
    compiled frame that uses them is running. A running frame looks up static values
    such as `Limits` by slot name and fails if another pin has pruned them.

    The reset empties Dynamo's `warn_once_cache`, so a missing sentinel means a reset
    happened since the last pin. If PyTorch stops providing that set, resets go
    unnoticed and every slot stays alive.

    Types, modules, enum members and callables keep their slots. Graphs from
    `aot_compile` and frames already running outlive a reset and look up the methods
    and closures they return by slot name.
    """
    global _opaque_instances
    from torch._dynamo import utils as dynamo_utils

    seen = getattr(dynamo_utils, "warn_once_cache", None)
    if not isinstance(seen, set) or _OPAQUE_RESET_SENTINEL in seen:
        return
    seen.add(_OPAQUE_RESET_SENTINEL)
    # Replace the whole table first. Removing single entries would hash user values,
    # and a hash that raises would leave the remaining slots untracked. Finalizers that
    # run below may pin again, into the new table.
    stale, _opaque_instances = _opaque_instances, _OpaqueTable()
    for slot in stale.slots:
        vars(_opaque_box).pop(slot, None)


def _opaque_key(value: Any) -> Any:
    """Build a NaN-safe hashable key for immutable static objects, or raise TypeError."""
    if value is None or type(value) in (bool, int, str, bytes):
        return (type(value), value)
    if type(value) is float:
        return (float, _NaN if isnan(value) else value)
    if isinstance(value, (Enum, type)):
        return (type(value), value)
    if type(value) is tuple:
        return (tuple, tuple(_opaque_key(x) for x in value))
    if type(value) is frozenset:
        return (frozenset, frozenset(_opaque_key(x) for x in value))
    if is_dataclass(value):
        kind = type(value)
        if _domain_dataclass_fields(kind) is False:
            raise TypeError("unhashable opaque dataclass")
        return (
            kind,
            tuple(
                (f.name, _opaque_key(getattr(value, f.name)))
                for f in dataclass_fields(kind)
                if hasattr(value, f.name)
            ),
        )
    hash(value)
    return (type(value), value)


def _pin_opaque_raw(value: Any) -> str:
    global _opaque_counter
    with _opaque_lock:
        _prune_opaque_on_dynamo_reset()
        permanent = isinstance(value, _PERMANENT_OPAQUE_TYPES)
        obj_id = id(value)
        # Hashing and comparing run user code, which can reset Dynamo and pin again.
        # That replaces the instance table, so start over with the current one. Nothing
        # is published until both steps have finished on the same table.
        for _ in range(_OPAQUE_ATTEMPTS):
            table = _opaque_permanent if permanent else _opaque_instances
            slot = table.ids.get(obj_id)
            if slot is not None and getattr(_opaque_box, slot, None) is value:
                return slot
            eq_key: tuple[type, Any] | None = None
            try:
                candidate = (type(value), _opaque_key(value))
                slot = table.equal.get(candidate)
                eq_key = candidate
            except TypeError:
                slot = None
            if not permanent and table is not _opaque_instances:
                continue
            if slot is not None and hasattr(_opaque_box, slot):
                return slot
            slot = f"{'p' if permanent else 'o'}{_opaque_counter}"
            _opaque_counter += 1
            if eq_key is not None:
                slot = table.equal.setdefault(eq_key, slot)
                if not permanent and table is not _opaque_instances:
                    continue
                if hasattr(_opaque_box, slot):
                    return slot  # User code pinned an equal value during the store.
            table.slots.append(slot)
            table.ids[obj_id] = slot
            setattr(_opaque_box, slot, value)
            return slot
    raise RuntimeError(
        f"Hashing or comparing a static {type(value).__name__} value keeps calling "
        "torch._dynamo.reset()"
    )


@torch.compiler.assume_constant_result
def _pin_opaque_const(value) -> str:
    return _pin_opaque_raw(value)


def _pin_opaque(value) -> str:
    # Strip ConstantSource from the returned string so Torch 2.16 tree_flatten
    # does not attempt ConstantSource.make_guard(TYPE_MATCH) on PyTree leaves.
    return f"{_pin_opaque_const(value)}"


def _hand_static(value, path=(), inputs=None):
    if isinstance(value, _LEAVES):
        return value
    if isinstance(value, complex):
        return (_REC_TAG, "complex", (value.real, value.imag))
    if isinstance(value, np.dtype):
        return (_REC_TAG, "dtype", value.str)
    if isinstance(value, _PERMANENT_OPAQUE_TYPES):
        return (_REC_TAG, "opaque", _pin_opaque(value))
    if isinstance(value, tuple):
        if hasattr(value, "_fields"):
            nested = (*path, value)
            return (
                _REC_TAG,
                "namedtuple",
                (
                    _pin_opaque(value.__class__),
                    tuple(_hand_static(item, nested, inputs) for item in value),
                ),
            )
        return tuple(_hand_static(item, path, inputs) for item in value)
    if isinstance(value, list):
        nested = (*path, value)
        return [_hand_static(item, nested, inputs) for item in value]
    if isinstance(value, dict):
        nested = (*path, value)
        return {k: _hand_static(v, nested, inputs) for k, v in value.items()}
    if isinstance(value, frozenset):
        nested = (*path, value)
        return (_REC_TAG, "frozenset", tuple(_hand_static(item, nested, inputs) for item in value))
    if isinstance(value, PyTreeNode):
        return _hand_domain(value, path, inputs)
    kind = value.__class__
    names = _domain_dataclass_fields(kind)
    if names is not None and names is not False:
        nested = (*path, value)
        return (
            _REC_TAG,
            "node",
            (
                _pin_opaque(kind),
                {name: _hand_static(getattr(value, name), nested, inputs) for name in names},
            ),
        )
    return (_REC_TAG, "opaque", _pin_opaque(value))


def _hand_domain(value, path=(), inputs=None):
    if isinstance(value, _LEAVES):
        return value
    if isinstance(value, complex):
        return (_REC_TAG, "complex", (value.real, value.imag))
    if isinstance(value, np.dtype):
        return (_REC_TAG, "dtype", value.str)
    if isinstance(value, _PERMANENT_OPAQUE_TYPES):
        return (_REC_TAG, "opaque", _pin_opaque(value))
    if isinstance(value, tuple) and not hasattr(value, "_fields"):
        return tuple(_hand_domain(item, path, inputs) for item in value)
    if any(value is seen for seen in path):
        _cyclic_input()
    nested = (*path, value)
    if isinstance(value, list):
        return [_hand_domain(item, nested, inputs) for item in value]
    if isinstance(value, dict):
        return {name: _hand_domain(item, nested, inputs) for name, item in value.items()}
    if isinstance(value, Limits):
        return _hand_static(value, path, inputs)
    if isinstance(value, PyTreeNode):
        kind = value.__class__
        data_names, static_names = _domain_field_partition(kind)
        attributes = {
            name: _hand_domain(getattr(value, name), nested, inputs) for name in data_names
        }
        for name in static_names:
            attributes[name] = _hand_static(getattr(value, name), nested, inputs)
        if inputs is not None:
            input_id: int | None = len(inputs)
            inputs.append(value)
            return (_REC_TAG, "node", (_pin_opaque(kind), attributes, input_id))
        return (_REC_TAG, "node", (_pin_opaque(kind), attributes))
    if isinstance(value, frozenset):
        return (
            _REC_TAG,
            "frozenset",
            tuple(_hand_domain(child, nested, inputs) for child in value),
        )
    if isinstance(value, tuple) and hasattr(value, "_fields"):
        return (
            _REC_TAG,
            "namedtuple",
            (
                _pin_opaque(value.__class__),
                tuple(_hand_domain(child, nested, inputs) for child in value),
            ),
        )
    if _graphable(value):
        return value
    kind = value.__class__
    names = _domain_dataclass_fields(kind)
    if names is False:
        return (_REC_TAG, "opaque", _pin_opaque(value))
    if names is not None:
        attributes = {name: _hand_domain(getattr(value, name), nested, inputs) for name in names}
        return (_REC_TAG, "node", (_pin_opaque(kind), attributes))
    names = _attributes(kind)
    attributes = {
        name: _hand_domain(getattr(value, name), nested, inputs)
        for name in names
        if hasattr(value, name)
    }
    if hasattr(value, "__dict__"):
        for name, child in vars(value).items():
            if name not in attributes:
                attributes[name] = _hand_domain(child, nested, inputs)
    return (_REC_TAG, "node", (_pin_opaque(kind), attributes))


def _is_frozen_node(value: Any) -> TypeGuard[PyTreeNode]:
    params = getattr(type(value), "__dataclass_params__", None)
    return isinstance(value, PyTreeNode) and bool(params and params.frozen)


def _node_field_signature(node: PyTreeNode) -> tuple[type, tuple[tuple[str, int], ...]]:
    kind = type(node)
    return (
        kind,
        tuple(
            (f.name, id(getattr(node, f.name)))
            for f in dataclass_fields(kind)
            if hasattr(node, f.name)
        ),
    )


def _received_domain(
    item,
    *,
    structural=False,
    input_ids: dict[int, int] | None = None,
    input_sigs: dict[tuple[type, tuple[tuple[str, int], ...]], int] | None = None,
):
    if structural and isinstance(item, (torch.SymBool, torch.SymFloat, torch.SymInt)):
        return guard_scalar(item)
    if type(item) is tuple:
        if len(item) == 3 and item[0] == _REC_TAG:
            tag, payload = item[1], item[2]
            if tag == "opaque":
                return getattr(_opaque_box, payload)
            if tag == "dtype":
                return np.dtype(payload)
            if tag == "complex":
                return complex(
                    _received_domain(
                        payload[0],
                        structural=structural,
                        input_ids=input_ids,
                        input_sigs=input_sigs,
                    ),
                    _received_domain(
                        payload[1],
                        structural=structural,
                        input_ids=input_ids,
                        input_sigs=input_sigs,
                    ),
                )
            if tag == "frozenset":
                return frozenset(
                    _received_domain(
                        x, structural=structural, input_ids=input_ids, input_sigs=input_sigs
                    )
                    for x in payload
                )
            if tag == "namedtuple":
                cls = getattr(_opaque_box, payload[0])
                return cls(
                    *(
                        _received_domain(
                            x, structural=structural, input_ids=input_ids, input_sigs=input_sigs
                        )
                        for x in payload[1]
                    )
                )
            cls = getattr(_opaque_box, payload[0])
            node: Any = object.__new__(cls)
            structural = structural or isinstance(node, (PyTreeNode, Limits))
            for name, value in payload[1].items():
                object.__setattr__(
                    node,
                    name,
                    _received_domain(
                        value, structural=structural, input_ids=input_ids, input_sigs=input_sigs
                    ),
                )
            if len(payload) == 3 and payload[2] is not None and _is_frozen_node(node):
                if input_ids is not None:
                    input_ids[id(node)] = payload[2]
                if input_sigs is not None:
                    input_sigs.setdefault(_node_field_signature(node), payload[2])
            return node
        return tuple(
            _received_domain(v, structural=structural, input_ids=input_ids, input_sigs=input_sigs)
            for v in item
        )
    if type(item) is list:
        return [
            _received_domain(v, structural=structural, input_ids=input_ids, input_sigs=input_sigs)
            for v in item
        ]
    if type(item) is dict:
        return {
            name: _received_domain(
                v, structural=structural, input_ids=input_ids, input_sigs=input_sigs
            )
            for name, v in item.items()
        }
    return item


@dataclass
class _DomainTrial:
    token: Token | None = None
    error: Exception | None = None
    layout: tuple[str, Any] | None = None


_domain_trial: ContextVar[_DomainTrial | None] = ContextVar(
    "structax_torch_domain_trial", default=None
)


@torch.compiler.assume_constant_result
def _begin_domain_trial():
    trial = _DomainTrial()
    trial.token = _domain_trial.set(trial)
    return True


@torch.compiler.assume_constant_result
def _finish_domain_trial():
    trial = _domain_trial.get()
    if trial is None or trial.token is None:
        raise RuntimeError("No active Torch domain capture")
    _domain_trial.reset(trial.token)
    if trial.error is not None:
        raise trial.error
    return trial.layout


def _active_compiled_jvp() -> bool:
    """True when a compiled FX graph entered C++ JVP/dual mode without updating Python mirrors."""
    if forward_ad._current_level >= 0:
        return False
    interp = torch._C._functorch.peek_interpreter_stack()
    return interp is not None and interp.key() == torch._C._functorch.TransformType.Jvp


def _has_tensor_leaf(value: Any) -> bool:
    if isinstance(value, (torch.Tensor, _Slot)):
        return True
    if type(value) in (tuple, list, frozenset) or isinstance(value, tuple):
        return any(_has_tensor_leaf(x) for x in value)
    if type(value) is dict:
        return any(_has_tensor_leaf(v) for v in value.values())
    if is_dataclass(value):
        kind = type(value)
        if _domain_dataclass_fields(kind) is False:
            return False
        return any(
            _has_tensor_leaf(getattr(value, f.name))
            for f in dataclass_fields(kind)
            if hasattr(value, f.name)
        )
    return False


def _layout_domain(
    value: Any,
    arrays: list[torch.Tensor] | None,
    input_ids: dict[int, int] | None = None,
    input_sigs: dict[tuple[type, tuple[tuple[str, int], ...]], int] | None = None,
) -> tuple[str, Any]:
    if isinstance(value, torch.Tensor):
        assert arrays is not None
        return "slot", _slot(value, arrays).index
    if isinstance(value, _Slot):
        return "slot", value.index
    if isinstance(value, PyTreeNode):
        if input_ids is not None:
            matched = input_ids.get(id(value))
            if matched is None and input_sigs is not None and _is_frozen_node(value):
                matched = input_sigs.get(_node_field_signature(value))
            if matched is not None:
                return "input", matched
        if not _has_tensor_leaf(value):
            return "opaque", _pin_opaque_raw(value)
        if arrays is not None and getattr(type(value), "_preserve_sharing", False):
            leaves, spec = tree_flatten(value)
            return _layout_domain(
                spec.unflatten([_slot(leaf, arrays) for leaf in leaves]),
                None,
                input_ids,
                input_sigs,
            )
        kind = type(value)
        return "node", (
            _pin_opaque_raw(kind),
            tuple(
                (f.name, _layout_domain(getattr(value, f.name), arrays, input_ids, input_sigs))
                for f in dataclass_fields(kind)
                if hasattr(value, f.name)
            ),
        )
    if isinstance(value, np.dtype):
        return "dtype", value.str
    if value is None:
        return "none", None
    if type(value) is bool:
        return "bool", value
    if type(value) is int:
        return "int", value
    if type(value) is float:
        return ("nan", None) if isnan(value) else ("float", value)
    if type(value) is str:
        return "str", value
    if type(value) is bytes:
        return "bytes", value
    if isinstance(value, _PERMANENT_OPAQUE_TYPES):
        return "opaque", _pin_opaque_raw(value)
    if type(value) is complex:
        return "complex", (
            _layout_domain(value.real, arrays, input_ids, input_sigs),
            _layout_domain(value.imag, arrays, input_ids, input_sigs),
        )
    if type(value) is tuple:
        return "tuple", tuple(_layout_domain(x, arrays, input_ids, input_sigs) for x in value)
    if type(value) is list:
        return "list", tuple(_layout_domain(x, arrays, input_ids, input_sigs) for x in value)
    if type(value) is frozenset:
        return "frozenset", tuple(_layout_domain(x, arrays, input_ids, input_sigs) for x in value)
    if isinstance(value, tuple):
        return "namedtuple", (
            _pin_opaque_raw(type(value)),
            tuple(_layout_domain(x, arrays, input_ids, input_sigs) for x in value),
        )
    if type(value) is dict:
        return "dict", tuple(
            (
                _layout_domain(key, arrays, input_ids, input_sigs),
                _layout_domain(v, arrays, input_ids, input_sigs),
            )
            for key, v in value.items()
        )
    if not is_dataclass(value):
        return "opaque", _pin_opaque_raw(value)
    if not _has_tensor_leaf(value):
        return "opaque", _pin_opaque_raw(value)
    dc_kind: type[Any] = type(value)
    if _domain_dataclass_fields(dc_kind) is False:
        return "opaque", _pin_opaque_raw(value)
    return "node", (
        _pin_opaque_raw(dc_kind),
        tuple(
            (f.name, _layout_domain(getattr(value, f.name), arrays, input_ids, input_sigs))
            for f in dataclass_fields(dc_kind)
            if hasattr(value, f.name)
        ),
    )


def _restore_domain(
    layout: tuple[str, Any],
    arrays: tuple[torch.Tensor, ...],
    inputs: tuple[Any, ...] | list[Any] = (),
) -> Any:
    kind: str
    value: Any
    kind, value = layout
    if kind == "slot":
        return arrays[value]
    if kind == "input":
        return inputs[value]
    if kind == "opaque":
        return getattr(_opaque_box, value)
    if kind == "nan":
        return float("nan")
    if kind == "dtype":
        return np.dtype(value)
    if kind == "complex":
        return complex(
            _restore_domain(value[0], arrays, inputs),
            _restore_domain(value[1], arrays, inputs),
        )
    if kind == "none":
        return None
    if kind == "bool":
        return True if value else False
    if kind == "int":
        return value + 0
    if kind == "float":
        return value * 1.0
    if kind == "str":
        return f"{value}"
    if kind == "bytes":
        return bytes(value)
    if kind == "tuple":
        return tuple(_restore_domain(x, arrays, inputs) for x in value)
    if kind == "list":
        return [_restore_domain(x, arrays, inputs) for x in value]
    if kind == "frozenset":
        return frozenset(_restore_domain(x, arrays, inputs) for x in value)
    if kind == "dict":
        return {
            _restore_domain(key, arrays, inputs): _restore_domain(item, arrays, inputs)
            for key, item in value
        }
    if kind == "namedtuple":
        slot, items = value
        cls = getattr(_opaque_box, slot)
        return cls(*(_restore_domain(x, arrays, inputs) for x in items))
    slot, fields = value
    cls = getattr(_opaque_box, slot)
    # Restore child nodes before allocating the parent so Dynamo's
    # side_effects.codegen_save_tempvars emits inner frozen dataclasses first.
    restored = tuple((name, _restore_domain(item, arrays, inputs)) for name, item in fields)
    node = object.__new__(cls)
    for name, item in restored:
        object.__setattr__(node, name, item)
    return node


@torch.compiler.nonstrict_trace
def _run_domain_nonstrict(fn_slot, raw_args, raw_kwargs):
    synced = _active_compiled_jvp()
    prev_level = forward_ad._current_level
    prev_nesting = _transforms.JVP_NESTING
    if synced:
        forward_ad._current_level = 0
        _transforms.JVP_NESTING = max(prev_nesting, 1)
    try:
        try:
            function = getattr(_opaque_box, fn_slot)
            input_ids: dict[int, int] = {}
            input_sigs: dict[tuple[type, tuple[tuple[str, int], ...]], int] = {}
            positional = tuple(
                _received_domain(value, structural=True, input_ids=input_ids, input_sigs=input_sigs)
                for value in raw_args
            )
            keywords = {
                name: _received_domain(
                    value, structural=True, input_ids=input_ids, input_sigs=input_sigs
                )
                for name, value in raw_kwargs.items()
            }
            result = function(*positional, **keywords)
            arrays: list[torch.Tensor] = []
            layout = _layout_domain(result, arrays, input_ids, input_sigs)
            trial = _domain_trial.get()
            if trial is not None:
                trial.layout = layout
            return tuple(arrays)
        except Exception as error:
            trial = _domain_trial.get()
            if trial is None or not torch.compiler.is_compiling():
                if synced and not torch.compiler.is_compiling():
                    # An eager-backend FX graph has no try/finally around its emitted
                    # _enter_dual_level/_jvp_increment_nesting nodes. Unwind them so an
                    # exception here cannot corrupt subsequent plain torch.func.jvp calls.
                    from torch._functorch import predispatch as _predispatch

                    try:
                        _predispatch._exit_dual_level(level=0)
                    except RuntimeError:
                        pass
                    try:
                        _predispatch._jvp_decrement_nesting()
                    except RuntimeError:
                        pass
                raise
            trial.error = error
            return ()
    finally:
        if synced:
            forward_ad._current_level = prev_level
            _transforms.JVP_NESTING = prev_nesting


def compiled_domain(function, args, kwargs, select_backend):
    """Capture a domain call in one graph while exposing its tensor arguments to Dynamo."""
    setup_backend(select_backend)
    fn_slot = _pin_opaque(function)
    inputs: list[Any] = []
    raw_args = tuple(_hand_domain(value, inputs=inputs) for value in args)
    raw_kwargs = {name: _hand_domain(value, inputs=inputs) for name, value in kwargs.items()}
    _begin_domain_trial()
    try:
        arrays = _run_domain_nonstrict(fn_slot, raw_args, raw_kwargs)
    finally:
        layout = _finish_domain_trial()
    assert layout is not None  # _finish_domain_trial has propagated any trial exception.
    return _restore_domain(layout, arrays, inputs)


def static_union(existing, additions):
    # Dynamo 2.15 cannot reconstruct a fresh frozenset in a resumed frame.
    # In a full graph the operator is consumed before any such break.
    if torch.compiler.is_dynamo_compiling() and not fullgraph():
        return outside_compiler(frozenset.union, (existing, additions), {})
    return existing.union(additions)


@torch.compiler.disable
def outside_compiler(function, args, kwargs):
    """Run a computation as ordinary Python where Dynamo is tracing its caller."""
    return function(*args, **kwargs)


@torch.compiler.disable
def plan_outside_dynamo(make_runner, *args):
    return make_runner(*args)


def bind_tensors(layout, count):
    """Prepare the static PyTree matcher used when Dynamo traces a prebuilt plan."""
    slots, tree = tree_flatten(layout)

    def bind(queries):
        arrays = [None] * count
        for slot, value in zip(slots, tree.flatten_up_to(queries), strict=True):
            if not isinstance(value, torch.Tensor) or tuple(value.shape) != slot.shape:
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


class _PlanCall:
    """The static numerical program, separate from its tensor arguments."""

    __slots__ = ("_function",)

    def __init__(self, function: Callable):
        self._function = function

    def __eq__(self, other: object) -> bool:
        return isinstance(other, _PlanCall) and self._function is other._function

    def __hash__(self) -> int:
        return hash(self._function)

    def __call__(self, *arrays):
        result = _trace_plan(self, arrays)
        raise_refusal()
        return result


register_constant(_PlanCall)


@torch.compiler.nonstrict_trace
def _trace_plan(plan, arrays):
    return defer_refusal(plan._function, *arrays)


def _dtype(dtype):
    if isinstance(dtype, torch.dtype):
        return dtype
    if isinstance(dtype, np.dtype):
        mapped = _NUMPY_TO_TORCH.get(dtype)
        if mapped is not None:
            return mapped
        return getattr(torch, dtype.name)
    resolved = np.dtype(dtype)
    mapped = _NUMPY_TO_TORCH.get(resolved)
    return mapped if mapped is not None else getattr(torch, resolved.name)


@torch.compiler.assume_constant_result
def _working_dtype(types, default):
    dtype = working_dtype(*(numpy_dtype(t) if isinstance(t, torch.dtype) else t for t in types))
    if isinstance(dtype, str):
        return (
            default
            if dtype == "real"
            else _dtype(np.promote_types(numpy_dtype(default), np.complex64))
        )
    return _dtype(dtype)


def _bits(x):
    # The imaginary part of a conjugate is a view with a pending sign.
    return x.resolve_neg().view({2: torch.int16, 4: torch.int32, 8: torch.int64}[x.dtype.itemsize])


def _floating(function, *, positions=None):
    @wraps(function)
    def run(*args, **options):
        if positions is None:
            n = len(args)
            if n == 1:
                a0 = args[0]
                if isinstance(a0, torch.Tensor) and (a0.is_floating_point() or a0.is_complex()):
                    return function(*args, **options)
            elif n == 2:
                a0, a1 = args
                if (
                    isinstance(a0, torch.Tensor)
                    and isinstance(a1, torch.Tensor)
                    and a0.dtype == a1.dtype
                    and (a0.is_floating_point() or a0.is_complex())
                ):
                    return function(*args, **options)
        elif positions == (0,):
            a0 = args[0]
            if isinstance(a0, torch.Tensor) and (a0.is_floating_point() or a0.is_complex()):
                return function(*args, **options)
        cast = range(len(args)) if positions is None else positions
        types = tuple(args[i].dtype if isinstance(args[i], torch.Tensor) else args[i] for i in cast)
        dtype = _working_dtype(types, torch.get_default_dtype())
        like = next((args[i] for i in cast if isinstance(args[i], torch.Tensor)), None)
        converted = list(args)
        for i in cast:
            if not isinstance(args[i], torch.Tensor) or args[i].dtype != dtype:
                converted[i] = torch.as_tensor(
                    args[i], dtype=dtype, device=getattr(like, "device", None)
                )
        return function(*converted, **options)

    return run


@torch.compiler.assume_constant_result
def _common_dtype(a, b):
    types = fast_numpy_dtype(a), fast_numpy_dtype(b)
    return _dtype(
        working_dtype(*types) if any(t.kind in "fc" for t in types) else np.result_type(*types)
    )


def _promote(a, b):
    if a.dtype == b.dtype:
        return a, b
    dtype = _common_dtype(a.dtype, b.dtype)
    return a.to(dtype), b.to(dtype)


def _torch_small_matmul_safe(a, b, k):
    """True when every component of ``a`` and ``b`` is finite and within the no-overflow bound."""
    real_dt = torch.float32 if a.dtype in (torch.float32, torch.complex64) else torch.float64
    hi = small_product_max_abs(numpy_dtype(real_dt), k, is_complex=a.is_complex())
    a_d, b_d = a.detach(), b.detach()
    if a_d.is_complex():
        a_ok = (
            torch.isfinite(a_d.real)
            & torch.isfinite(a_d.imag)
            & (a_d.real.abs() <= hi)
            & (a_d.imag.abs() <= hi)
        )
        b_ok = (
            torch.isfinite(b_d.real)
            & torch.isfinite(b_d.imag)
            & (b_d.real.abs() <= hi)
            & (b_d.imag.abs() <= hi)
        )
    else:
        a_ok = torch.isfinite(a_d) & (a_d.abs() <= hi)
        b_ok = torch.isfinite(b_d) & (b_d.abs() <= hi)
    return torch.all(a_ok) & torch.all(b_ok)


def _matmul(a, b):
    a, b = _promote(a, b)
    if a.dtype in (torch.float32, torch.float64, torch.complex64, torch.complex128):
        eligible, _, k, _, sq_l, sq_r = small_product_shape(a.shape, b.shape)
        if eligible:
            if torch.compiler.is_compiling():
                if (
                    a.is_cuda
                    and torch.compiler.is_dynamo_compiling()
                    and not torch_in_compiled_vmap()
                    and not in_dynamo_vmap()
                    and batch_size_for(a.shape, b.shape) >= SMALL_PRODUCT_GPU_MIN_BATCH
                    and not (torch.is_grad_enabled() and (a.requires_grad or b.requires_grad))
                ):
                    safe = _torch_small_matmul_safe(a, b, k)
                    return torch.cond(
                        safe,
                        lambda x, y: fused_sum_matmul(
                            x, y, sum_axis=torch.sum, squeeze_left=sq_l, squeeze_right=sq_r
                        ).clone(),
                        lambda x, y: (x @ y).clone(),
                        (a, b),
                    )
            else:
                # Forward AD crashes when slicing or unsqueezing a lazy complex conjugate view.
                lazy_conj = a.is_complex() and (a.is_conj() or b.is_conj())
                plain_tensors = type(a) is torch.Tensor and type(b) is torch.Tensor
                if (
                    plain_tensors
                    and not lazy_conj
                    and not torch.jit.is_tracing()
                    and not mapped((a, b))
                    and a.is_cuda
                    and a.dtype in (torch.complex64, torch.complex128)
                    and batch_size_for(a.shape, b.shape) >= SMALL_PRODUCT_EAGER_CUDA_MIN_BATCH
                    and bool(_torch_small_matmul_safe(a, b, k))
                ):
                    return fused_sum_matmul(
                        a, b, sum_axis=torch.sum, squeeze_left=sq_l, squeeze_right=sq_r
                    )
    if a.ndim == b.ndim == 3 and a.shape[0] == b.shape[0]:
        # A shared batch axis needs no flattening or broadcasting. Using bmm
        # directly also preserves forward AD on lazy complex adjoint views.
        return torch.bmm(a, b)
    if a.ndim == 2 and b.ndim == 3 and not b.is_cuda and _shares_narrow_columns(a.shape, b.shape):
        return _shared_matmul(a, b)
    return a @ b


# A smaller product takes less time than the extra calls that rearrange its operand.
_SHARED_PRODUCT_MIN_OPS = 8192


def _shares_narrow_columns(a_shape, b_shape):
    """Whether one matrix meets a batch whose entries have fewer columns than rows.

    PyTorch expands `a` and runs one product per entry of the batch. With few columns BLAS
    has to pack all of `a` again for little work. Wide entries are already efficient.
    """
    batch, rows, columns = b_shape
    work = batch * a_shape[0] * rows * columns
    return batch > 1 and columns < rows and work >= _SHARED_PRODUCT_MIN_OPS


def _shared_matmul(a, b):
    """`a @ b[i]` for every i as a single product with the columns of all entries."""
    # Forward AD crashes when reshaping a lazy complex conjugate view.
    a, b = a.resolve_conj(), b.resolve_conj()
    batch, rows, columns = b.shape
    if columns == 1:
        # A batch of vectors is stored as the rows of one matrix, which needs no copy.
        return (b.reshape(batch, rows) @ a.mT).unsqueeze(-1)
    packed = b.movedim(1, 0).reshape(rows, batch * columns)
    return (a @ packed).reshape(a.shape[0], batch, columns).movedim(0, 1)


def _operand(value, other):
    """A Python float takes the dtype it meets. The default dtype would round it to float32."""
    inexact = type(value) is float and (other.is_floating_point() or other.is_complex())
    return torch.as_tensor(value, dtype=other.dtype if inexact else None, device=other.device)


def _binary(operation):
    def call(a, b):
        if not isinstance(a, torch.Tensor):
            a = _operand(a, b)
        if not isinstance(b, torch.Tensor):
            b = _operand(b, a)
        return operation(a, b)

    return call


def _ordered(operation, a, b):
    if not (a.is_complex() or b.is_complex()):
        return operation(a, b)
    a, b = _promote(a, b)
    return torch.where(a.real == b.real, operation(a.imag, b.imag), operation(a.real, b.real))


def _maximum(a, b):
    if a.is_complex() or b.is_complex():
        return torch.where(_ordered(torch.ge, a, b), a, b)
    return torch.maximum(a, b)


def _pad(x, *, before=0, after=0):
    widths = (integer_index(before), integer_index(after))
    if x.ndim == 0 or min(widths) < 0:
        raise ValueError("pad needs an array with a leading axis and nonnegative widths")
    return torch.nn.functional.pad(x, (0, 0) * (x.ndim - 1) + widths)


def _triangular(a, b, *, lower, unit=False, orientation="plain"):
    a, b = _promote(a, b)
    if orientation in ("conjugate", "adjoint"):
        a = a.conj()
    if orientation in ("transpose", "adjoint"):
        a, lower = a.mT, not lower
    vector = b.ndim == 1
    out = torch.linalg.solve_triangular(
        a, b[:, None] if vector else b, upper=not lower, unitriangular=unit
    )
    return out[:, 0] if vector else out


def _cholesky(a):
    factor, info = torch.linalg.cholesky_ex(a)
    return torch.where(info[..., None, None] == 0, factor, float("nan"))


def _eigh(a):
    # LAPACK raises on a nonfinite matrix. Factor the identity in its place and
    # mark the result, so each matrix of a batch fails on its own.
    finite = torch.isfinite(torch.tril(a)).all(dim=(-2, -1))
    eye = torch.eye(a.shape[-1], dtype=a.dtype, device=a.device)
    values, vectors = torch.linalg.eigh(torch.where(finite[..., None, None], a, eye))
    return (
        torch.where(finite[..., None], values, torch.nan),
        torch.where(finite[..., None, None], vectors, torch.nan),
    )


def _svd(a):
    # LAPACK raises on nonfinite input. Preserve the failure in the factors so
    # the rule can report its status on this backend as well.
    finite = torch.all(torch.isfinite(a))
    parts = torch.linalg.svd(torch.where(finite, a, 0), full_matrices=False)
    return tuple(torch.where(finite, x, float("nan")) for x in parts)


def _scipy_linalg(*arrays):
    if (
        torch.compiler.is_compiling()
        or torch.jit.is_tracing()
        or torch._C._are_functorch_transforms_active()
        or not all(torch_lapack._eager_cpu(x) for x in arrays)
    ):
        raise Unsupported("Schur, Hessenberg and Sylvester kernels require eager CPU PyTorch")
    if any(x.dtype not in torch_lapack._DTYPES for x in arrays):
        raise Unsupported("Schur, Hessenberg and Sylvester kernels require float32 or higher")
    try:
        from scipy import linalg
    except ImportError as exc:
        raise Unsupported("Schur, Hessenberg and Sylvester kernels require SciPy") from exc
    return linalg


def _similarity(a, *, schur):
    linalg = _scipy_linalg(a)
    array = a.numpy(force=True)
    if np.isfinite(array).all():
        try:
            if schur:
                core, basis = linalg.schur(array, check_finite=False)
            else:
                core, basis = linalg.hessenberg(array, calc_q=True, check_finite=False)
            if np.isfinite(core).all() and np.isfinite(basis).all():
                return (
                    torch.from_numpy(core),
                    torch.from_numpy(basis),
                    a.new_zeros((), dtype=torch.int32),
                )
        except np.linalg.LinAlgError:
            pass
    invalid = torch.full_like(a, float("nan"))
    return invalid, invalid, a.new_full((), 2, dtype=torch.int32)


def _sylvester_triangular(left, right, rhs, *, left_triangular=False, factor_roundoff=0.0):
    linalg = _scipy_linalg(left, right, rhs)
    if not rhs.numel():
        return rhs, rhs.new_zeros(rhs.shape[2:], dtype=torch.int32)
    solution, status = sylvester_triangular(
        linalg,
        left.numpy(force=True),
        right.numpy(force=True),
        rhs.numpy(force=True),
        left_triangular=left_triangular,
        factor_roundoff=factor_roundoff,
        order="C",
    )
    return torch.from_numpy(solution), torch.from_numpy(status)


def _lu(a):
    factors, steps, _ = torch.linalg.lu_factor_ex(a)
    return factors, steps - 1


def _pivots_to_permutation(pivots):
    """Convert zero-based LU swaps in O(n log n) work and O(n) storage.

    LU pivots satisfy p[i] >= i: their nontrivial edges form a forest. At
    swap i, its parent's value is the tail of i's previous sibling, or the
    parent itself for the first child. Find siblings by a stable sort, and
    tails by doubling along each node's last-child chain. All batch axes
    participate in tensor operations; there is no sequential swap loop.
    """
    n = pivots.shape[-1]
    if n == 0:
        return pivots.clone()
    parents = pivots.long()
    positions = torch.arange(n, device=pivots.device).expand(pivots.shape)
    order = torch.argsort(parents, dim=-1, stable=True)
    sorted_parents = parents.gather(-1, order)
    previous = torch.cat((order[..., :1], order[..., :-1]), dim=-1)
    same_parent = torch.cat(
        (
            torch.zeros_like(order[..., :1], dtype=torch.bool),
            sorted_parents[..., 1:] == sorted_parents[..., :-1],
        ),
        dim=-1,
    )
    sibling = torch.full_like(order, -1).scatter(-1, order, torch.where(same_parent, previous, -1))
    child = torch.full_like(parents, -1).scatter_reduce(
        -1,
        parents,
        torch.where(parents != positions, positions, -1),
        reduce="amax",
        include_self=True,
    )
    tail = torch.where(child >= 0, child, positions)
    distance = 1
    while distance < n:
        tail = tail.gather(-1, tail)
        distance *= 2
    return torch.where(sibling >= 0, tail.gather(-1, sibling.clamp_min(0)), parents).to(
        pivots.dtype
    )


def _inverse_permutation(p):
    positions = torch.arange(p.shape[-1], dtype=torch.int64, device=p.device).expand(p.shape)
    # Repeated indices leave gaps. Their checked action still gathers from these positions.
    return torch.zeros_like(positions).scatter(-1, p.long(), positions).to(p.dtype)


def _scatter_add(x, indices, *, n):
    return x.new_zeros((int(n), *x.shape[1:])).index_add(0, indices.long(), x)


def _gather(x, indices):
    indices = indices.long()
    return x[indices] if indices.ndim else x[indices[None]][0]


def _full(value, like=None, *, shape, dtype):
    return torch.full(
        tuple(int(dim) for dim in shape),
        value,
        dtype=_dtype(dtype),
        device=getattr(like, "device", None),
    )


def _permutation_sign(indices):
    """Cycle parity in O(log n) tensor steps and O(n) storage."""
    n = indices.shape[-1]
    positions = torch.arange(n, device=indices.device).expand(indices.shape)
    successor = indices.long()
    minimum = positions
    distance = 1
    while distance < n:
        minimum = torch.minimum(minimum, minimum.gather(-1, successor))
        successor = successor.gather(-1, successor)
        distance *= 2
    cycles = (minimum == positions).sum(dim=-1)
    return (1 - 2 * ((n - cycles) % 2)).to(torch.int32)


def _getitem(x, *, index):
    parts = [
        slice(*(None if i is None else integer_index(i) for i in item[1:]))
        if isinstance(item, tuple)
        else item
        if item is None or item is Ellipsis
        else integer_index(item)
        for item in index
    ]
    if Ellipsis in parts:
        axis = parts.index(Ellipsis)
        count = x.ndim - sum(part is not None and part is not Ellipsis for part in parts)
        parts[axis : axis + 1] = [slice(None)] * count
    axis = 0
    for i, part in enumerate(parts):
        if part is None:
            continue
        if isinstance(part, slice) and part.step is not None and part.step < 0:
            n = x.shape[axis]
            start, stop, step = part.indices(n)
            x = x.flip((axis,))
            parts[i] = slice(n - 1 - start, n - 1 - stop, -step)
        axis += 1
    return x[tuple(parts)]


def _prod(x, *, axis=None):
    if axis is None:
        return torch.prod(x, dtype=x.dtype)
    axes = (axis,) if isinstance(axis, int) else axis
    for dim in sorted((i % x.ndim for i in axes), reverse=True):
        x = torch.prod(x, dim=dim, dtype=x.dtype)
    return x


def _check(holds, *, otherwise):
    return (~holds).to(torch.int32) * otherwise


def _typed_output(result, shape, dtype):
    if (
        not isinstance(result, torch.Tensor)
        or result.shape != tuple(shape)
        or result.dtype != _dtype(dtype)
    ):
        raise ValueError(f"Linear action must return a tensor of shape {shape} and dtype {dtype}")
    return result


def result_spec(result):
    if not isinstance(result, torch.Tensor):
        raise TypeError("Expected the function to return one array")
    return tuple(result.shape), numpy_dtype(result.dtype)


def _call(x, *inputs, function, shape, dtype):
    return _typed_output(checked_call(function, function, x, *inputs), shape, dtype)


def _call_if(predicate, x, *inputs, function, shape, dtype):
    def zeros():
        tensors = tuple(v for v in (x, *inputs, predicate) if isinstance(v, torch.Tensor))
        device = tensors[0].device if tensors else None
        zero = torch.zeros((), dtype=_dtype(dtype), device=device)
        if torch.is_grad_enabled() and (zero.is_floating_point() or zero.is_complex()):
            # An empty sum supplies a zero cotangent without reading an inactive
            # element, including when it is infinite or NaN.
            for value in tensors:
                if value.requires_grad:
                    zero = zero + value.unsqueeze(0)[:0].real.sum(dtype=zero.dtype)
        return zero.expand(tuple(shape))

    return conditional(
        predicate, lambda: _call(x, *inputs, function=function, shape=shape, dtype=dtype), zeros
    )


def _call_adjoint(y, *inputs, function, like, adjoint=None):
    shape, dtype = like

    def transpose(y, *inputs):
        zero = y.new_zeros(tuple(map(int, shape)), dtype=_dtype(dtype))
        _, pullback = torch.func.vjp(lambda x: function(x, *inputs), zero)
        return pullback(y)[0]

    if adjoint is None:
        result = checked_call(function, transpose, y, *inputs)
    else:
        result = checked_call(adjoint, adjoint, y, *inputs)
    return _typed_output(result, shape, dtype)


def _fft(a, *, axis=0, inverse=False, exact=False):
    a, norm, scale = fft_normalization(a, axis, inverse, exact)
    transform = torch.fft.ifft if inverse else torch.fft.fft
    result = transform(a, dim=axis, norm=norm)
    return result if scale is None else result * scale


def _dst(a, *, axis=0):
    x = a.movedim(axis, 0)
    zero = torch.zeros_like(x[:1])
    extended = torch.cat((zero, x, zero, -x.flip((0,))))
    result = 1j * _fft(extended)[1 : x.shape[0] + 1]
    return (result if x.is_complex() else result.real).movedim(0, axis)


def _generator(key):
    return torch.Generator(device=key.device).manual_seed(int(key))


@torch.library.custom_op("structax::seeded_random", mutates_args=())
def _seeded_random(
    key: torch.Tensor, shape: list[int], dtype: torch.dtype, normal: bool
) -> torch.Tensor:
    # Generator creation and seeding need a scalar read. Run them together so
    # compiled plans keep the eager draw sequence and the device-local RNG.
    generator = _generator(key)
    if normal:
        return torch.randn(shape, dtype=dtype, device=key.device, generator=generator)
    bits = torch.randint(2, shape, device=key.device, dtype=torch.int8, generator=generator)
    return (2 * bits - 1).to(dtype)


@_seeded_random.register_fake
def _seeded_random_fake(key, shape, dtype, normal):
    return key.new_empty(shape, dtype=dtype)


@_seeded_random.register_vmap
def _seeded_random_vmap(info, in_dims, key, shape, dtype, normal):
    (dim, *_) = in_dims
    if not info.batch_size:
        return key.new_empty((0, *shape), dtype=dtype), 0
    keys = key.movedim(dim, 0).unbind()
    return torch.stack([_seeded_random(seed, shape, dtype, normal) for seed in keys]), 0


def _normal(key, *, shape, dtype):
    return _seeded_random(key, list(map(int, shape)), _dtype(dtype), True)


def _rademacher(key, *, shape, dtype):
    return _seeded_random(key, list(map(int, shape)), _dtype(dtype), False)


def _mix_key(key, counters):
    # SplitMix64 (Steele, Lea and Flood, 2014; Vigna's fixed-increment variant).
    # Signed int64 multiplication wraps; mask each shift to get unsigned high bits.
    def xor_shift(x, shift):
        return x ^ ((x >> shift) & ((1 << (64 - shift)) - 1))

    words = key.to(torch.int64) + counters * (0x9E3779B97F4A7C15 - (1 << 64))
    words = xor_shift(words, 30) * (0xBF58476D1CE4E5B9 - (1 << 64))
    words = xor_shift(words, 27) * (0x94D049BB133111EB - (1 << 64))
    return xor_shift(words, 31)


def _split_key(key, *, count):
    counters = torch.arange(1, count + 1, dtype=torch.int64, device=key.device)
    return _mix_key(key, counters).unbind()


def _fold_in(key, *, tag):
    # Negative counters cannot overlap the positive split counters.
    return _mix_key(key, key.new_full((), -1 - tag, dtype=torch.int64))


class _RequiresScalarMap(Exception):
    """An operation that needs one scalar lane rejected a batched tensor."""


class _ScalarOperations(torch.overrides.TorchFunctionMode):
    """Distinguish unsupported tensor operations from errors in the region itself."""

    def __torch_function__(self, func, types, args=(), kwargs=None):
        # array-api-compat uses conj_physical, which has no vmap rule. Materialize
        # the lazy conjugate with a batched clone to retain independent storage.
        if func is torch.conj_physical and len(args) == 1 and not kwargs and args[0].is_complex():
            return args[0].conj().clone()
        # Reading the imaginary component of a conjugate view can request an
        # unbatchable negative view in the native finite check.
        if func is torch.isfinite and args and args[0].is_complex():
            return func(args[0].resolve_conj(), **(kwargs or {}))
        if func not in (
            torch.Tensor.__bool__,
            torch.Tensor.item,
            torch.Tensor.__int__,
            torch.Tensor.__float__,
            torch.is_nonzero,
            torch._unpack_dual,
        ):
            return func(*args, **(kwargs or {}))
        try:
            return func(*args, **(kwargs or {}))
        except RuntimeError as exc:
            raise _RequiresScalarMap from exc


def _map(function, *arrays, count, column_loop=False, sequential=False):
    """Map a region natively, or explicitly serialize a leading-batch JVP.

    Empty IR regions carry an allocator derived from their result types, so they
    need neither a representative input nor a zero-sized PyTorch vmap execution.
    Ordinary unsupported batching rules retain the warned scalar fallback below.
    """
    if not arrays or any(not x.ndim or x.shape[0] != count for x in arrays):
        raise ValueError("Every mapped array must have count entries on its leading axis")
    if not count and hasattr(function, "empty_mapped"):
        return function.empty_mapped(arrays[0])
    if sequential and count:
        warn(
            "PyTorch leading-batch forward mode executes scalar slices because dual "
            "construction has no batching rule.",
            RuntimeWarning,
            stacklevel=2,
        )
        return _map_rows(function, *arrays, count=count)
    # Maps over indices can generate columns of an implicit operator. Keep
    # those columns streamed, so diagonal queries do not form the operator.
    indexed = any(x.ndim == 1 and not _differentiable(x) for x in arrays)
    chunk = 1 if count and (indexed or column_loop) else None
    mapped = torch.func.vmap(function, chunk_size=chunk)
    if torch.compiler.is_compiling():
        return torch_call_in_compiled_vmap(mapped, *arrays)
    if not count:
        return mapped(*arrays)
    try:
        with _ScalarOperations():
            return mapped(*arrays)
    except _RequiresScalarMap:
        warn(
            "The mapped region needs scalar tensor operations; executing sequentially. "
            "Use tensor control flow to enable vmap and full-graph compilation.",
            RuntimeWarning,
            stacklevel=2,
        )
    return _map_rows(function, *arrays, count=count)


def _map_rows(function, *arrays, count):
    outputs = [function(*(array[i] for array in arrays)) for i in range(count)]
    return tree_map(lambda *parts: torch.stack(parts), *outputs)


def _differentiable(x):
    return x.is_floating_point() or x.is_complex()


def _requested_leaf(x):
    return x.is_leaf and x.requires_grad and _differentiable(x)


@dataclass(frozen=True)
class _Inputs:
    tree: TreeSpec
    static: tuple[tuple[int, Any], ...]

    def __call__(self, arrays):
        leaves = list(arrays)
        for index, leaf in self.static:
            leaves.insert(index, leaf)
        return self.tree.unflatten(leaves)


def split_args(tree):
    """Separate tensor leaves from static arguments and return a restorer and tensors."""
    leaves, structure = tree_flatten(tree)
    arrays, static = [], []
    for i, leaf in enumerate(leaves):
        if isinstance(leaf, torch.Tensor):
            arrays.append(leaf)
        else:
            static.append((i, leaf))

    return _Inputs(structure, tuple(static)), tuple(arrays)


def _dual_jvp(function, points, directions, *, has_aux=False, like=None):
    # A custom Function's JVP may run with forward AD disabled and a dual level open.
    # Reuse that level because PyTorch does not support opening a nested one.
    def tangent(value, template=None):
        primal, direction = forward_ad.unpack_dual(value)
        if direction is not None:
            return direction
        return torch.zeros_like(primal if template is None else template)

    with forward_ad._set_fwd_grad_enabled(True):
        if any(forward_ad.unpack_dual(x).tangent is not None for x in points):
            raise Unsupported(
                "A forward derivative of a forward derivative needs torch.func.jvp; "
                "forward_ad.dual_level has one level"
            )
        output = function(*map(forward_ad.make_dual, points, directions))
        if has_aux:
            values, aux = output
            return tree_map(tangent, values), aux
        return tree_map(tangent, output) if like is None else tree_map(tangent, output, like)


def _forward_synced(function, points, directions, *, has_aux=False, like=None):
    prev_level = forward_ad._current_level
    prev_nesting = _transforms.JVP_NESTING
    forward_ad._current_level = 0
    _transforms.JVP_NESTING = max(prev_nesting, 1)
    try:
        return _forward(function, points, directions, has_aux=has_aux, like=like)
    finally:
        forward_ad._current_level = prev_level
        _transforms.JVP_NESTING = prev_nesting


def _forward(function, points, directions, *, has_aux=False, like=None):
    """Tangents of `function`, and its auxiliary output, where forward AD may be running.

    With no dual level open, or inside `torch.func.jvp`, `torch.func` opens or nests
    a level of its own. A level opened by `forward_ad.dual_level` is the only one
    PyTorch has, and is reused.
    """
    if not torch.compiler.is_dynamo_compiling() and _active_compiled_jvp():
        return _forward_synced(function, points, directions, has_aux=has_aux, like=like)
    open_level = forward_ad._current_level >= 0
    if open_level and not forward_ad._is_fwd_grad_enabled():
        # A custom Function runs with forward AD off, yet its inputs keep the
        # caller's tangents. They belong to the caller's derivative, not this one.
        with forward_ad._set_fwd_grad_enabled(True):
            points = tuple(forward_ad.unpack_dual(x).primal for x in points)
    if open_level and not _transforms.JVP_NESTING:
        return _dual_jvp(function, points, directions, has_aux=has_aux, like=like)
    _, *derivatives = torch.func.jvp(function, points, directions, has_aux=has_aux)
    return tuple(derivatives) if has_aux else derivatives[0]


def _directional(function, *arrays):
    count = len(arrays) // 2
    tangents, status = _forward(function, arrays[:count], arrays[count:], has_aux=True)
    return (*(tangents if isinstance(tangents, tuple) else (tangents,)), status)


def _pullback(vjp, inputs, outputs, count, *flat, zeros=_differentiable, activity=()):
    start = count + outputs.num_leaves
    actual = tree_unflatten(list(flat[:count]), inputs)
    results = tree_unflatten(list(flat[count:start]), outputs)
    bars = tree_unflatten(list(flat[start:]), outputs)
    with DeviceContext(flat[0].device if count else torch.get_default_device()):
        gradients = vjp(actual, results, bars, *activity)
    # An input the plan never reaches has a structural zero (None). Autograd
    # expects a zero tensor for a differentiable input.
    return tuple(
        torch.zeros_like(x) if g is None and zeros(x) else g
        for x, g in zip(flat[:count], tree_flatten(gradients)[0], strict=True)
    )


def _tangent(jvp, inputs, outputs, count, *flat, activity=()):
    start = count + outputs.num_leaves
    # The JVP context can save inputs carrying the caller's forward gradients.
    # Only the directions passed to a directional region should seed its AD.
    with forward_ad._set_fwd_grad_enabled(True):
        primals = [forward_ad.unpack_dual(x).primal for x in flat[:start]]
    actual = tree_unflatten(primals[:count], inputs)
    results = tree_unflatten(primals[count:], outputs)
    directions = tree_unflatten(list(flat[start:]), inputs)
    with DeviceContext(flat[0].device):
        derivatives = jvp(actual, directions, results, *activity)
    tangents = []
    for x, dx in zip(primals[count:], outputs.flatten_up_to(derivatives), strict=True):
        if _differentiable(x):
            # PyTorch expects a tensor even for a zero tangent of a float output.
            tangents.append(torch.zeros_like(x) if dx is None else dx)
        else:
            tangents.append(None)
    return tuple(tangents)


class _Linearized(torch.autograd.Function):
    """Transpose the kernel's tangent with its saved inputs and outputs held fixed."""

    @staticmethod
    def forward(value, tangent, *args):
        return value(*args)

    @staticmethod
    def setup_context(ctx, inputs, output):
        _, ctx.tangent, *args = inputs
        ctx.count = len(args)
        ctx.mark_non_differentiable(*(x for x in output if not _differentiable(x)))
        ctx.save_for_backward(*args, *output)

    @staticmethod
    def backward(ctx, *bars):
        saved = ctx.saved_tensors
        args, outputs = saved[: ctx.count], saved[ctx.count :]

        def linear(*directions):
            changes = ctx.tangent(args, directions, outputs)
            return tuple(dx for dx in changes if dx is not None)

        _, transpose = torch.func.vjp(linear, *(torch.zeros_like(x) for x in args))
        active = tuple(g for x, g in zip(outputs, bars, strict=True) if _differentiable(x))
        return None, None, *transpose(active)


class _EagerLinearized(_Linearized):
    # Dynamo does not trace custom Functions with a jvp.
    generate_vmap_rule = True

    @staticmethod
    def setup_context(ctx, inputs, output):
        _Linearized.setup_context(ctx, inputs, output)
        ctx.save_for_forward(*inputs[2:], *output)

    @staticmethod
    def jvp(ctx, _value, _tangent, *directions):
        saved = ctx.saved_tensors
        return ctx.tangent(saved[: ctx.count], directions, saved[ctx.count :])


class _FirstDerivative(torch.autograd.Function):
    # jacrev batches cotangents of first derivatives through this boundary.
    generate_vmap_rule = True

    @staticmethod
    def forward(function, *args):
        return function(*args)

    @staticmethod
    def setup_context(ctx, inputs, output):
        ctx.refusal = getattr(inputs[0], "refusal", None)

    @staticmethod
    def backward(ctx, *bars):
        refusal = ctx.refusal() if ctx.refusal is not None else None
        raise refusal or Unsupported("second derivatives of a Structax plan are not supported")

    jvp = backward


def _implicit_forward(value, inputs, flat):
    device = flat[0].device if flat else torch.get_default_device()
    with DeviceContext(device):
        return tree_flatten(value(*tree_unflatten(list(flat), inputs)))


class _ScalarPullback(torch.autograd.Function):
    """One eager reverse-over-reverse step for a scalar plan.

    The saved outputs are residuals. Their mathematical dependence on the
    inputs is already included by the mixed equation, so return no bars for
    them. The seed's adjoint is the plan JVP.
    """

    @staticmethod
    def forward(ctx, second, tangent, vjp, inputs, outputs, count, *flat):
        ctx.second, ctx.tangent = second, tangent
        ctx.inputs, ctx.outputs, ctx.count = inputs, outputs, count
        ctx.save_for_backward(*flat)
        # A structural zero, such as the bar of a handle's unused storage, is a zero
        # tensor only for a leaf the caller differentiates in. Formed storage keeps None:
        # a zero tensor would be differentiated through the arrays that formed it, where
        # 0 · ∞ from a division by a tiny entry gives NaN. Its mixed term follows suit.
        ctx.leaves = tuple(_requested_leaf(x) for x in flat[:count])
        return _pullback(vjp, inputs, outputs, count, *flat, zeros=_requested_leaf)

    @staticmethod
    def backward(ctx, *directions):
        if torch.is_grad_enabled():
            raise Unsupported("second derivatives of a Structax plan cannot build a third graph")
        n = ctx.count
        end = n + ctx.outputs.num_leaves
        saved = ctx.saved_tensors
        arrays = tree_unflatten(list(saved[:n]), ctx.inputs)
        result = tree_unflatten(list(saved[n:end]), ctx.outputs)
        seeds = tree_unflatten(list(saved[end:]), ctx.outputs)
        # The direction of a structural zero is None.
        directions = (
            torch.zeros_like(x) if dx is None and _differentiable(x) else dx
            for x, dx in zip(saved[:n], directions, strict=True)
        )
        dx = tree_unflatten(list(directions), ctx.inputs)
        with DeviceContext(saved[0].device):
            hvp = ctx.second(arrays, result, seeds, dx)
            changes = ctx.tangent(arrays, dx, result)
        mixed = ctx.inputs.flatten_up_to(hvp)
        mixed = (
            torch.zeros_like(x) if h is None and leaf else h
            for x, h, leaf in zip(saved[:n], mixed, ctx.leaves, strict=True)
        )
        return (
            (None,) * 6
            + tuple(mixed)
            + (None,) * ctx.outputs.num_leaves
            + tuple(ctx.outputs.flatten_up_to(changes))
        )


class _CompiledFirstDerivative(torch.autograd.Function):
    """Return a compiled first derivative and refuse differentiating it a second time."""

    generate_vmap_rule = True

    @staticmethod
    def forward(x, *anchors):
        return x.view_as(x)

    @staticmethod
    def setup_context(ctx, inputs, output):
        pass

    @staticmethod
    def backward(ctx, bar):
        raise Unsupported("second derivatives of a Structax plan require eager execution")


class _CompiledOutput(torch.autograd.Function):
    """Reject graph construction before crossing a detached AOT backward."""

    @staticmethod
    def forward(ctx, x):
        return x

    @staticmethod
    def backward(ctx, bar):
        if torch.is_grad_enabled():
            raise Unsupported("second derivatives of a Structax plan require eager execution")
        return bar


@torch.compiler.assume_constant_result
def _mutable_key_error():
    raise TypeError("Mutable generators are eager-only. Use an integer key in torch.compile")


def guard_generator(key):
    if isinstance(key, (torch.Generator, np.random.Generator)):
        _mutable_key_error()


class _Implicit(torch.autograd.Function):
    @staticmethod
    def forward(value, vjp, inputs, *flat):
        results, outputs = _implicit_forward(value, inputs, flat)
        # Dynamo numbers only tensor outputs for mark_non_differentiable.
        # Keep the tree last so status indices agree with autograd's positions.
        # Views let PyTorch save results that alias inputs.
        return *(v.view_as(v) for v in results), outputs

    @staticmethod
    def setup_context(ctx, args, outputs):
        _, (ctx.vjp, ctx.activity), ctx.inputs, *flat = args
        ctx.set_materialize_grads(False)
        *results, ctx.outputs = outputs
        ctx.count = len(flat)
        ctx.save_for_backward(*flat, *results)
        ctx.mark_non_differentiable(*(v for v in results if not _differentiable(v)))

    @staticmethod
    def backward(ctx, *grad_outputs):
        bars = grad_outputs[:-1]
        if all(bar is None for bar in bars):
            # A mixed step reaches the results it saved, and passes them no bar. Zero bars
            # would be carried into the arrays that formed a handle, where 0 · ∞ is NaN.
            return (None,) * (3 + ctx.count)
        args = (ctx.vjp, ctx.inputs, ctx.outputs, ctx.count, *ctx.saved_tensors, *bars)
        activity = ()
        if ctx.activity:
            needs = ctx.needs_input_grad[3:]
            if len(needs) == ctx.count:
                activity = (tuple(flag is not False for flag in needs),)
        if torch.compiler.is_compiling():
            raw = _pullback(*args, activity=activity)
            if torch.is_grad_enabled():
                anchors = tuple(
                    t
                    for t in (*ctx.saved_tensors[: ctx.count], *bars)
                    if isinstance(t, torch.Tensor) and _differentiable(t)
                )
                gradients = tuple(
                    _CompiledFirstDerivative.apply(g, *anchors)
                    if g is not None and _differentiable(g)
                    else g
                    for g in raw
                )
                return None, None, None, *gradients
            gradients = tuple(g.detach() if g is not None else None for g in raw)
            return None, None, None, *gradients
        if (
            torch.is_grad_enabled()
            and not torch._C._are_functorch_transforms_active()
            and getattr(ctx, "second", None) is not None
            and bars[0] is not None
            and bars[0].ndim == 0
            and all(bar is None for bar in bars[1:])
            # Only a plan with one floating output has this scalar mixed rule.
            and getattr(ctx.second, "floating_outputs", 1) == 1
        ):
            return None, None, None, *_ScalarPullback.apply(ctx.second, ctx.tangent, *args)
        pullback = partial(_pullback, activity=activity)
        if (refusal := getattr(getattr(ctx, "second", None), "refusal", None)) is not None:
            # A plan names the estimator of each output these cotangents differentiate.
            pullback.refusal = partial(refusal, cotangent=tree_unflatten(list(bars), ctx.outputs))
        return None, None, None, *_FirstDerivative.apply(pullback, *args)


def _compiled_tangent(value, jvp, inputs, flat, masked):
    """The dual outputs under forward AD in a compiled graph, or None without a tangent.

    Dynamo traces the body of a custom Function without its jvp, so forward AD would
    differentiate the algorithm instead of using the rule.
    """
    if jvp is None:
        return None
    pairs = [forward_ad.unpack_dual(x) if _differentiable(x) else (x, None) for x in flat]
    if all(dx is None for _, dx in pairs):
        if forward_ad._current_level >= 0:
            primals = [x for x, _ in pairs]
            results, outputs = with_selection(_implicit_forward, value, inputs, primals)
            return tree_unflatten(results, outputs)
        return None
    primals = [x for x, _ in pairs]
    results, outputs = with_selection(_implicit_forward, value, inputs, primals)
    directions = tuple(torch.zeros_like(x) if dx is None else dx for x, dx in pairs)
    count = len(primals)
    tangents = with_selection(
        partial(_tangent, activity=(tuple(dx is not None for _, dx in pairs),) if masked else ()),
        jvp,
        inputs,
        outputs,
        count,
        *primals,
        *results,
        *directions,
    )
    duals = [
        x if dx is None else forward_ad.make_dual(x, dx)
        for x, dx in zip(results, tangents, strict=True)
    ]
    return tree_unflatten(duals, outputs)


class _CompiledImplicit(_Implicit):
    """Compiled custom Function with forward-AD JVP for nonstrict-traced regions."""

    @staticmethod
    def forward(value, derivatives, inputs, *flat):
        results, outputs = _implicit_forward(value, inputs, flat)
        if forward_ad._current_level < 0 and not torch._C._are_functorch_transforms_active():
            return *(v.view_as(v) for v in results), outputs
        return *(
            v.detach().contiguous() if _differentiable(v) and 0 in v.stride() else v.detach()
            for v in results
        ), outputs

    @staticmethod
    def setup_context(ctx, args, outputs):
        value, (vjp, ctx.tangent, ctx.activity), inputs, *flat = args
        _Implicit.setup_context(ctx, (value, (vjp, ctx.activity), inputs, *flat), outputs)
        if forward_ad._current_level >= 0 or torch._C._are_functorch_transforms_active():
            ctx.save_for_forward(*flat, *outputs[:-1])

    @staticmethod
    def jvp(ctx, _value, _derivatives, _inputs, *tangents):
        if ctx.tangent is None:
            raise Unsupported("No tangent rule was supplied for this PyTorch function")
        saved = ctx.saved_tensors
        directions = tuple(
            torch.zeros_like(x) if dx is None else dx
            for x, dx in zip(saved[: ctx.count], tangents, strict=True)
        )
        args = (ctx.tangent, ctx.inputs, ctx.outputs, ctx.count, *saved, *directions)
        activity = (tuple(dx is not None for dx in tangents),) if ctx.activity else ()
        return *with_selection(partial(_tangent, activity=activity), *args), None


class _EagerImplicit(_Implicit):
    # A plain compiled caller can resume at the pullback of an eager domain
    # call. Its saved planning context still belongs to eager execution.
    backward = staticmethod(torch.compiler.disable(_Implicit.backward))

    # Dynamo refuses to trace a custom Function with a jvp.
    @staticmethod
    def forward(value, derivatives, inputs, *flat):
        results, outputs = _implicit_forward(value, inputs, flat)
        if forward_ad._current_level < 0 and not torch._C._are_functorch_transforms_active():
            return *(v.view_as(v) for v in results), outputs
        # Some plans return their inputs. Give each output its own autograd
        # history so its rule can return a tangent independently of input views.
        # PyTorch writes forward gradients with the primal strides. Expanded
        # views cannot store an independent tangent at each logical index.
        return *(
            v.detach().contiguous() if _differentiable(v) and 0 in v.stride() else v.detach()
            for v in results
        ), outputs

    @staticmethod
    def setup_context(ctx, args, outputs):
        value, (vjp, ctx.tangent, ctx.second), inputs, *flat = args
        _Implicit.setup_context(
            ctx, (value, (vjp, getattr(ctx.second, "activity", False)), inputs, *flat), outputs
        )
        if forward_ad._current_level >= 0 or torch._C._are_functorch_transforms_active():
            ctx.save_for_forward(*flat, *outputs[:-1])

    @staticmethod
    def jvp(ctx, _value, _derivatives, _inputs, *tangents):
        if ctx.tangent is None:
            raise Unsupported("No tangent rule was supplied for this PyTorch function")
        saved = ctx.saved_tensors
        directions = tuple(
            torch.zeros_like(x) if dx is None else dx
            for x, dx in zip(saved[: ctx.count], tangents, strict=True)
        )
        args = (ctx.tangent, ctx.inputs, ctx.outputs, ctx.count, *saved, *directions)
        activity = (tuple(dx is not None for dx in tangents),) if ctx.activity else ()
        return *_FirstDerivative.apply(partial(_tangent, activity=activity), *args), None

    @staticmethod
    def vmap(info, in_dims, value, derivatives, inputs, *flat):
        # Retain the analytical autograd boundary for each lane, including
        # shared inputs whose cotangents are accumulated by PyTorch.
        dims = in_dims[3:]
        outputs = None

        def lane(index):
            nonlocal outputs
            arrays = (
                x if dim is None else x.select(dim, index)
                for x, dim in zip(flat, dims, strict=True)
            )
            *results, outputs = _EagerImplicit.apply(value, derivatives, inputs, *arrays)
            return results

        if info.batch_size:
            results = tuple(
                map(torch.stack, zip(*(lane(i) for i in range(info.batch_size)), strict=True))
            )
        else:

            def forward(*arrays):
                nonlocal outputs
                empty = getattr(value, "unchecked", value)
                leaves, outputs = _implicit_forward(empty, inputs, arrays)
                return tuple(leaves)

            results = torch.func.vmap(forward, in_dims=dims, randomness=info.randomness)(*flat)
        return (*results, outputs), (*(0 for _ in results), None)


_registered = torch_registration.registered
_bands = Recurrences(xp, scan, asarray=torch.as_tensor)
# PyTorch's while_loop has no batching rule. Quadrature also streams its
# Jacobi matrices, because only one projected matrix is budgeted at a time.
_krylov = Krylov(
    xp,
    while_loop,
    _map,
    set_at,
    conditional,
    sequential_map=_map_rows,
    asarray=torch.as_tensor,
    accuracy=accuracy,
)


def _unsigned_divide(x, divisor, xp):
    """Unsigned division on the signed representation of a 64-bit word."""
    top = 1 << 63
    if divisor == 1:
        return x
    if divisor >= top:
        return xp.astype((x < 0) & (x >= divisor - 2 * top), x.dtype)
    quotient = 2 * (((x >> 1) & (top - 1)) // divisor)
    remainder = x - quotient * divisor
    return quotient + xp.astype((remainder < 0) | (remainder >= divisor), x.dtype)


# Sparse programs of these kernels are compared with eager execution after
# compilation. Static schedules fix their loops and indices.
_COMPILED_SPARSE = frozenset(
    {
        "arange",
        "_sparse_indices",
        "_sparse_eliminate",
        "_sparse_substitute",
        "_sparse_selected",
        "_sparse_selected_tangent",
        "_sparse_selected_adjoint",
    }
)


class Torch(Backend):
    """`Backend` on `torch` and `torch.linalg`, with SciPy Schur kernels on eager CPU."""

    def __init__(self):
        self.kernels = {**ArrayAPIBackend.elementwise(torch), **type(self).kernels}
        initialize_kernels(self, _krylov, numpy_dtype, scan=scan)

    name = "torch"

    @staticmethod
    def trace_inputs(build, inputs):
        """Run a pure query builder and report its storage dependencies."""
        from .torch_provenance import trace_inputs

        return trace_inputs(build, inputs)

    @staticmethod
    def plan_static(plan, *args):
        return plan_outside_dynamo(plan, *args)

    @staticmethod
    def prepare_binding(tree, count, call):
        return bind_tensors(tree, count), _PlanCall(call)

    @staticmethod
    def index_bounds(indices):
        if indices.dtype in (torch.uint16, torch.uint32, torch.uint64):
            indices = indices.to(torch.int64)
        return Backend.index_bounds(indices)

    @staticmethod
    def sum_dtype(dtype):
        return np.dtype("int64")

    execution = Capability("native", True, True, True, True)

    @staticmethod
    def native_capability(name):
        if name in {"schur", "hessenberg"}:
            return Capability("primitive", True, False, False, False, frozenset({"cpu"}), False)
        if name in HOST_PENCILS:
            return Capability("callback", True, False, False, False, frozenset({"cpu"}), False)
        if name == "_semiseparable_associative_scan":
            return Capability("primitive", True, True, None, None)
        if name in _COMPILED_SPARSE:
            return Capability("primitive", True, True, None, None)
        return array_capability(name)

    @staticmethod
    def compiler(function, **options):
        # Each plan owns its compilation budget even when its Python entry
        # point and all tensor metadata are shared with a different plan.
        options.setdefault("isolate_recompiles", True)
        # Each batch layout has a fixed shape. Other plans sharing this code
        # object must not promote its static sizes and status codes to SymInts.
        options.setdefault("dynamic", False)
        compiled = torch.compile(function, **options)

        def call(*args):
            if torch._C._are_functorch_transforms_active():
                raise Unsupported(
                    "compiled Structax plans require eager execution for torch.func transforms"
                )
            result = compiled(*args)
            leaves, tree = tree_flatten(result)
            return tree_unflatten(
                [
                    _CompiledOutput.apply(x)
                    if isinstance(x, torch.Tensor) and x.requires_grad
                    else x
                    for x in leaves
                ],
                tree,
            )

        return call

    @staticmethod
    def put_on_device(value, device):
        target = torch.get_default_device() if device is None else torch.device(device)
        return torch.as_tensor(value, device=target)

    @staticmethod
    def synchronize(value):
        if value.is_cuda:
            torch.cuda.synchronize(value.device)

    supports_implicit_ad = True
    batches_elimination_levels = True
    no_grad = staticmethod(torch.no_grad)
    stop_gradient = staticmethod(torch.Tensor.detach)
    is_compiling = staticmethod(torch.compiler.is_compiling)
    polygamma = staticmethod(torch.special.polygamma)
    gammaln = staticmethod(torch.special.gammaln)
    while_loop = staticmethod(while_loop)
    cond = staticmethod(conditional)
    set_at = staticmethod(set_at)

    def linear_solve(self, matvec, rhs, solve, transpose_solve, *, symmetric):
        # Include the action as an input to the implicit derivative. The
        # residual correction carries derivatives of any closed-over tensors.
        if transpose_solve is None and not symmetric:
            raise ValueError("A nonsymmetric solve needs transpose_solve")
        with torch.no_grad():
            solution = solve(matvec, rhs).detach()

        def value(residual):
            return solution

        def vjp(args, result, cotangent):
            if symmetric:
                return (solve(matvec, cotangent),)

            def transpose(v):
                return torch.func.vjp(matvec, torch.zeros_like(rhs))[1](v)[0]

            return (transpose_solve(transpose, cotangent),)

        def jvp(args, tangents, result):
            return solve(matvec, tangents[0])

        return self.implicit(value, vjp=vjp, jvp=jvp)(rhs - matvec(solution.detach()))

    tree_flatten = staticmethod(tree_flatten)
    tree_map = staticmethod(tree_map)

    @staticmethod
    def is_differentiated(value):
        return value.requires_grad or forward_ad.unpack_dual(value).tangent is not None

    @staticmethod
    def state_array(value):
        if not isinstance(value, torch.Tensor):
            raise TypeError("State leaves must use the same array backend")
        return value

    def map_leading(self, function, arguments, axes, *, count, like):
        # Independent data-dependent loops can stop at different iterations.
        # Keep each call's derivative context and failure status local to its lane.
        def lane(i):
            return function(
                *(
                    tree_map(lambda x: x[i], arg) if axis == 0 else arg
                    for arg, axis in zip(arguments, axes, strict=True)
                )
            )

        def stack(*values):
            if values[0] is None:
                return None
            return torch.stack([self.asarray(x, like=like) for x in values])

        return tree_map(stack, *(lane(i) for i in range(count)))

    grad = staticmethod(torch.func.grad)
    split_args = staticmethod(split_args)

    @staticmethod
    def asarray(x, *, like=None, dtype=None):
        return torch.as_tensor(
            x, dtype=None if dtype is None else _dtype(dtype), device=Torch.device_of(like)
        )

    def accumulation_dtype(self, dtype, *, like):
        if like.device.type == "mps":
            return dtype
        return super().accumulation_dtype(dtype, like=like)

    @staticmethod
    def grid_coordinate(indices, dtype, stride, width):
        # PyTorch lacks unsigned floor division for wide coordinates.
        xp = array_namespace(indices)
        if dtype.kind == "u":
            values = xp.astype(indices, xp.int64)
            if dtype.itemsize == 8:
                coordinate = _unsigned_divide(values, stride, xp)
                if width is not None:
                    divisor = width if width < 1 << 63 else width - (1 << 64)
                    coordinate = coordinate - _unsigned_divide(coordinate, width, xp) * divisor
            else:
                coordinate = values // stride
                if width is not None:
                    coordinate = coordinate % width
            return xp.astype(coordinate, indices.dtype)
        return Backend.grid_coordinate(indices, dtype, stride, width)

    def place_indices(self, indices, *, like):
        return self.asarray(indices, like=like)

    def sample_key(self, key, *, like):
        if isinstance(key, torch.Generator):
            key = torch.randint(2**63 - 1, (), generator=key, device=key.device)
        return self.asarray(key, like=like)

    @staticmethod
    def random_gamma(key, concentration, shape, dtype):
        if not isinstance(concentration, torch.Tensor):
            concentration = Torch.asarray(concentration, like=key, dtype=dtype)
        else:
            concentration = Torch.asarray(concentration, dtype=dtype)
        generator = _generator(Torch.asarray(key, like=concentration))
        return torch._standard_gamma(concentration.expand(shape), generator=generator)

    @staticmethod
    def cotangent_fill(tree, fill):
        return tree_map(
            lambda x: (
                torch.full_like(x, fill)
                if isinstance(x, torch.Tensor) and _differentiable(x)
                else None
            ),
            tree,
        )

    @property
    def default_dtype(self):
        return numpy_dtype(torch.get_default_dtype())

    kernels = {
        "conjugate_gradient": conjugate_gradient,
        "batched_conjugate_gradient": _krylov.batched_conjugate_gradient,
        "cg_lanczos": _krylov.cg_lanczos,
        "pivoted_cholesky": _krylov.pivoted_cholesky,
        "gmres": _krylov.gmres,
        "minres": _krylov.minres,
        "leave_one_out": partial(leave_one_out, xp=_krylov.xp, cond=_krylov.cond),
        "lsmr": _krylov.lsmr,
        "lanczos": _krylov.lanczos,
        "lanczos_tridiagonal": _krylov.lanczos_tridiagonal,
        "log_quadrature_factors": _krylov.log_quadrature_factors,
        "gauss_quadrature": _floating(_krylov.gauss_quadrature),
        "lobpcg": _krylov.lobpcg,
        "levinson": _floating(_bands.levinson),
        "banded_cholesky": _floating(
            torch_lapack.with_lapack(torch_lapack.banded_cholesky, _bands.banded_cholesky)
        ),
        "banded_substitution": _floating(
            torch_lapack.with_lapack(torch_lapack.banded_substitution, _bands.banded_substitution)
        ),
        "banded_lu": _floating(torch_lapack.with_lapack(torch_lapack.banded_lu, _bands.banded_lu)),
        "banded_lu_solve": _floating(
            torch_lapack.with_lapack(torch_lapack.banded_lu_solve, _bands.banded_lu_solve),
            positions=(0, 2),
        ),
        "banded_inverse_diagonal": _floating(_bands.banded_inverse_diagonal),
        "fft": _floating(_fft),
        "dst": _floating(_dst),
        "map": _map,
        "matmul": _matmul,
        "cholesky": _floating(_cholesky),
        "lu": _floating(_lu),
        "pivots_to_permutation": _pivots_to_permutation,
        "solve_triangular": _floating(_triangular),
        "eigh": _floating(_eigh),
        "qr": _floating(lambda a: torch.linalg.qr(a, mode="reduced")),
        "svd": _floating(_svd),
        "schur": _floating(partial(_similarity, schur=True)),
        "hessenberg": _floating(partial(_similarity, schur=False)),
        "sylvester_triangular": _floating(_sylvester_triangular),
        "exp": _floating(torch.exp),
        "power": _floating(lambda x, *, exponent: x**exponent),
        "sort": lambda x: torch.sort(x).values,
        "argsort": lambda x: torch.argsort(x, stable=True).int(),
        "add": torch.add,
        "sub": torch.sub,
        "mul": torch.mul,
        "div": _floating(torch.true_divide),
        "neg": torch.neg,
        "conj": lambda x: torch.conj(x) if x.is_complex() else x,
        "frexp": _floating(frexp),
        "ldexp": reads_parts(_binary(_floating(ldexp, positions=(0,)))),
        "complex": _floating(lambda *parts: torch.complex(*complex_parts(xp, *parts))),
        "component_abs": reads_parts(
            _floating(lambda x: component_abs(xp, x) if x.is_complex() else torch.abs(x))
        ),
        # Complex isfinite reads component views. Detach this boolean check from
        # a CSR/CSC values view whose sparse autograd base has no strides.
        "isfinite": reads_parts(lambda x: torch.isfinite(x.detach() if x.is_complex() else x)),
        "is_zero": partial(is_zero, xp, _bits),
        "any_subnormal": partial(any_subnormal, xp, _bits),
        "sum_squares": reads_parts(_floating(partial(sum_squares, xp))),
        "backward_error_metrics": lambda a_x, x, b, norm=None: accuracy.backward_error_metrics(
            a_x, x, b, norm
        ),
        "abs": _floating(torch.abs),
        "real": lambda x: x.real if x.is_complex() else x,
        "imag": reads_parts(lambda x: x.imag if x.is_complex() else torch.zeros_like(x)),
        "log": _floating(torch.log),
        "sqrt": _floating(torch.sqrt),
        "cos": _floating(torch.cos),
        "lt": _binary(partial(_ordered, torch.lt)),
        "le": _binary(partial(_ordered, torch.le)),
        "gt": _binary(partial(_ordered, torch.gt)),
        "ge": _binary(partial(_ordered, torch.ge)),
        "eq": _binary(torch.eq),
        "ne": _binary(torch.ne),
        "logical_and": _binary(torch.logical_and),
        "astype": lambda x, *, dtype: x if x.dtype == (dt := _dtype(dtype)) else x.to(dt),
        "where": torch.where,
        "maximum": _binary(_maximum),
        "all": lambda x, *, axis=None: torch.all(x, dim=axis),
        "sum": lambda x, *, axis=None: torch.sum(x, dim=axis, dtype=x.dtype),
        "prod": _prod,
        "max": lambda x, *, axis=None: torch.amax(x, dim=axis),
        "reshape": lambda x, *, shape: torch.reshape(x, tuple(int(dim) for dim in shape)),
        "broadcast_to": lambda value, *, shape: value.expand(shape),
        "moveaxis": torch.movedim,
        "concatenate": lambda *xs, axis=0: torch.cat(xs, dim=axis),
        "outer": lambda a, b: torch.outer(a.reshape(-1), b.reshape(-1)),
        "call": _call,
        "call_if": _call_if,
        "call_adjoint": _call_adjoint,
        "directional": _directional,
        "arange": lambda source=None, *, n: torch.arange(
            int(n), dtype=torch.int32, device=getattr(source, "device", None)
        ),
        "one_hot": lambda i, *, n, dtype: (
            i[..., None] == torch.arange(int(n), device=i.device)
        ).to(_dtype(dtype)),
        "transpose": lambda x: x.permute(tuple(reversed(range(x.ndim)))),
        "prefix_sum": lambda x: torch.cumsum(x, dim=0, dtype=x.dtype),
        "flip": lambda x, *, axis=0: torch.flip(x, (axis,) if isinstance(axis, int) else axis),
        "pad": _pad,
        "einsum": lambda *xs, subscripts: torch.einsum(subscripts, *xs),
        "matrix_power": lambda x, *, exponent: torch.linalg.matrix_power(x, exponent),
        "pow": torch.pow,
        "expand_dims": lambda x, *, axis: torch.unsqueeze(x, axis),
        "stack": lambda *xs, axis=0: torch.stack(xs, dim=axis),
        "diag": torch.diag,
        "diagonal": torch.diagonal,
        "tril": lambda x, *, k=0: torch.tril(x, diagonal=k),
        "triu": lambda x, *, k=0: torch.triu(x, diagonal=k),
        "gather": _gather,
        "scatter_add": _scatter_add,
        "inverse_permutation": _inverse_permutation,
        "permutation_sign": _permutation_sign,
        "getitem": _getitem,
        "constant": lambda like=None, *, value, dtype: torch.as_tensor(
            value, dtype=_dtype(dtype), device=getattr(like, "device", None)
        ),
        "zeros": partial(_full, 0),
        "random_key": lambda seed: seed,
        "normal": _normal,
        "rademacher": _rademacher,
        "fold_in": _fold_in,
        "split_key": _split_key,
        "ones": partial(_full, 1),
        "eye": lambda like=None, *, n, dtype: torch.eye(
            int(n), dtype=_dtype(dtype), device=getattr(like, "device", None)
        ),
        "guard": lambda x, *statuses: x,
        "freeze": lambda x: x,
        "check": _check,
        "verify": lambda holds, *, property, otherwise: _check(holds, otherwise=otherwise),
    }

    def promote_inexact(self, *arrays):
        dtype = _working_dtype(tuple(x.dtype for x in arrays), torch.get_default_dtype())
        return tuple(x.to(dtype) for x in arrays)

    def apply_jvp(self, value, tangent, *inputs):
        operation = _Linearized if torch.compiler.is_compiling() else _EagerLinearized
        return operation.apply(value, tangent, *inputs)

    def implicit(self, value, *, vjp, jvp=None, second=None):
        # The pullback may build its static program on the first call. Trace
        # its tensor operations without asking Dynamo to trace that planning.
        compiled_vjp = (_PlanCall(vjp), getattr(second, "activity", False))
        compiled_both = (_PlanCall(vjp), jvp, getattr(second, "activity", False))

        def run(leaves, inputs, value):
            if torch.compiler.is_compiling():
                dual = _compiled_tangent(value, jvp, inputs, leaves, compiled_vjp[1])
                if dual is not None:
                    return dual
                if not torch.compiler.is_dynamo_compiling() and jvp is not None:
                    *results, outputs = _CompiledImplicit.apply(
                        value, compiled_both, inputs, *leaves
                    )
                else:
                    *results, outputs = _Implicit.apply(value, compiled_vjp, inputs, *leaves)
            else:
                *results, outputs = _EagerImplicit.apply(value, (vjp, jvp, second), inputs, *leaves)
            return tree_unflatten(results, outputs)

        def wrapped(*args):
            leaves, inputs = tree_flatten(args)
            if torch.compiler.is_dynamo_compiling():
                return run(leaves, inputs, value)
            return run_differentiated(partial(run, leaves, inputs), value)

        return wrapped

    def vjp(self, function, x, cotangent, *, has_aux=False):
        leaves, structure = tree_flatten(x)
        indices = [i for i, v in enumerate(leaves) if _differentiable(v)]
        gradients = [None] * len(leaves)
        if indices:

            def active(*values):
                current = leaves.copy()
                for i, v in zip(indices, values, strict=True):
                    current[i] = v
                return function(tree_unflatten(current, structure))

            output, pullback, *aux = torch.func.vjp(
                active, *(leaves[i] for i in indices), has_aux=has_aux
            )
            if isinstance(cotangent, (int, float, complex)):
                cotangent = output.new_tensor(cotangent)
            for i, g in zip(indices, pullback(cotangent), strict=True):
                gradients[i] = g
        elif has_aux:
            _, auxiliary = function(x)
            aux = (auxiliary,)
        bars = tree_unflatten(gradients, structure)
        return (bars, aux[0]) if has_aux else bars

    def jvp(self, function, x, tangent, *, like=None):
        leaves, structure = tree_flatten(x)
        directions = structure.flatten_up_to(tangent)
        active = tuple(
            (i, point, direction)
            for i, (point, direction) in enumerate(zip(leaves, directions, strict=True))
            if isinstance(point, torch.Tensor) and _differentiable(point) and direction is not None
        )
        if not active:
            return self.cotangent_fill(function(x) if like is None else like, 0)
        positions, points, directions = zip(*active, strict=True)

        def evaluate(*values):
            merged = list(leaves)
            for i, value in zip(positions, values, strict=True):
                merged[i] = value
            return function(tree_unflatten(merged, structure))

        return _forward(evaluate, points, directions, like=like)

    def output_spec(self, function, *arrays, abstract_only=False):
        if abstract_only:
            return None
        with torch.no_grad():
            result = function(*arrays)
        return result_spec(result)

    @staticmethod
    def certification_issue(value):
        if value.device.type not in ("cpu", "cuda"):
            return "Unverified device for full precision matmul"
        if torch.is_autocast_enabled(value.device.type):
            return "Unverified autocast precision"
        if (
            torch.get_float32_matmul_precision() != "highest"
            or torch.backends.cuda.matmul.allow_tf32
            or torch.backends.cuda.matmul.fp32_precision not in ("ieee", "none")
            or getattr(torch.backends.mkldnn, "matmul").fp32_precision not in ("ieee", "none")
            or os.environ.get("TORCH_ALLOW_TF32_CUBLAS_OVERRIDE") == "1"
        ):
            return "TF32 or reduced float32 matmul precision enabled, expected highest"
        return None

    @staticmethod
    def certification_matmul(a, b, like):
        with torch.no_grad():
            x, y = (torch.tensor(v.copy(order="C"), device=like.device) for v in (a, b))
            return torch.matmul(x, y).cpu().numpy()

    @staticmethod
    def is_concrete(value):
        if not isinstance(value, torch.Tensor) or Torch.is_compiling() or torch.jit.is_tracing():
            return False
        try:
            return value.untyped_storage().device.type != "meta"
        except (RuntimeError, NotImplementedError):
            # Batched and gradient-tracking tensors have no accessible storage.
            return False

    @staticmethod
    def check_traced_status(status, fail):
        # Eager grad and jvp wrap tensors without storage but preserve scalar reads.
        if not (Torch.is_compiling() or torch.jit.is_tracing()) and (
            torch._C._are_functorch_transforms_active()
        ):
            try:
                worst = int(status.max()) if status.numel() else 0
            except RuntimeError:
                pass  # Batched or abstract tensors have no single concrete status.
            else:
                if worst:
                    fail(worst)
                return
        torch._assert_async((status == 0).all(), "Structax result failed")

    @staticmethod
    def assert_status(status, message, fail):
        torch._assert_async((status == 0).all(), message)

    def register(self, kind, data, static):
        torch_registration.register(kind, data, static)
