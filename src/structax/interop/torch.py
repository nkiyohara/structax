"""Use PyTorch modules as parameter spaces and linear operators."""

from collections import OrderedDict, defaultdict, deque
from collections.abc import Callable, Iterable, Mapping
from copy import deepcopy
from dataclasses import dataclass, field
from functools import lru_cache, partial
from math import prod
from types import BuiltinMethodType, FunctionType, MethodType, MethodWrapperType, ModuleType
from typing import Any

import torch
from torch import Tensor, nn
from torch.utils._pytree import TreeSpec, tree_flatten

from ..fields import literal_key
from ..operators import Operator, hessian, jacobian, sparse
from ..operators import linear as _linear
from ..properties import Property
from ..structures.sparse_direct import static_sparse

_ResourceCopies = Iterable[tuple[object, object]]


def _inexact(tensor):
    return isinstance(tensor, Tensor) and (tensor.is_floating_point() or tensor.is_complex())


def _ravel(tensors):
    return torch.cat([tensor.reshape(-1) for tensor in tensors])


@dataclass(frozen=True)
class _Coordinates:
    shapes: tuple[torch.Size, ...]
    dtypes: tuple[torch.dtype, ...]

    @classmethod
    def of(cls, tensors):
        return cls(tuple(t.shape for t in tensors), tuple(t.dtype for t in tensors))

    def unravel(self, vector):
        parts = vector.split([prod(shape) for shape in self.shapes])
        return tuple(
            (part if dtype.is_complex else part.real).reshape(shape).to(dtype)
            for part, shape, dtype in zip(parts, self.shapes, self.dtypes, strict=True)
        )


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
    leaves, definition = tree_flatten(tree)
    arrays, static = [], []
    for index, leaf in enumerate(leaves):
        if isinstance(leaf, Tensor):
            arrays.append(leaf)
        else:
            static.append((index, leaf))
    return _Inputs(definition, tuple(static)), tuple(arrays)


def _state(module):
    return dict(module.named_parameters()) | dict(module.named_buffers())


def _call(module, names, tensors, args):
    # In-place changes to module tensors during forward stay in this call.
    state = {name: t.clone() for name, t in zip(names, tensors, strict=True)}
    return torch.func.functional_call(module, state, args, strict=True)


def _static_key(value, seen):
    if value is None or type(value) in (bool, int, float, complex, str, bytes):
        return literal_key(value)
    if type(value) not in (dict, OrderedDict, tuple, list, set, frozenset):
        raise TypeError
    if id(value) in seen:
        return "reference", seen[id(value)]
    seen[id(value)] = len(seen)
    if type(value) in (dict, OrderedDict):
        entries = tuple((_static_key(k, seen), _static_key(v, seen)) for k, v in value.items())
    else:
        entries = tuple(_static_key(v, seen) for v in value)
    return type(value), entries


def _slot_values(value):
    """Read declared slots, including private names and shadowed base-class slots."""
    for cls in type(value).__mro__:
        names = vars(cls).get("__slots__", ())
        for name in (names,) if isinstance(names, str) else names:
            if name in ("__dict__", "__weakref__"):
                continue
            owner = cls.__name__.lstrip("_")
            if owner and name.startswith("__") and not name.endswith("__"):
                name = f"_{owner}{name}"
            slot = vars(cls)[name]
            try:
                yield slot, slot.__get__(value)
            except AttributeError:
                pass  # An unassigned slot.


def _instance_state(module):
    """Walk instance state and callback captures that a snapshot must own.

    Class definitions, function globals and executable code belong to the caller.
    Tuples and functions may be shared, but their mutable contents may not.
    """
    pending, visited = [(module, "module")], set()
    while pending:
        value, role = pending.pop()
        if id(value) in visited:
            continue
        visited.add(id(value))
        if (
            value is None
            or isinstance(value, (type, ModuleType))
            or type(value)
            in (
                bool,
                int,
                float,
                complex,
                str,
                bytes,
            )
        ):
            continue
        if isinstance(value, FunctionType):
            role = f"capture of {value.__qualname__}"
            pending.extend((v, role) for v in value.__defaults__ or ())
            if value.__kwdefaults__ is not None:
                pending.append((value.__kwdefaults__, role))
            for cell in value.__closure__ or ():
                yield cell, f"closure of {value.__qualname__}"
                try:
                    pending.append((cell.cell_contents, role))
                except ValueError:
                    pass  # An empty closure cell.
            if vars(value):
                pending.append((vars(value), role))
        elif isinstance(value, (MethodType, BuiltinMethodType, MethodWrapperType)):
            pending.append((value.__self__, role))
            if isinstance(value, MethodType):
                pending.append((value.__func__, role))
        else:
            if not isinstance(value, (tuple, frozenset)):
                yield value, "module" if isinstance(value, nn.Module) else role
            if isinstance(value, partial):
                pending.extend((v, role) for v in (value.func, value.args, value.keywords))
            elif isinstance(value, Mapping):
                pending.extend((v, role) for pair in value.items() for v in pair)
                if isinstance(value, defaultdict):
                    pending.append((value.default_factory, role))
            elif isinstance(value, (tuple, list, set, frozenset, deque)):
                pending.extend((v, role) for v in value)
            if not isinstance(value, Tensor):
                if hasattr(value, "__dict__"):
                    pending.append((vars(value), "attribute"))
                pending.extend((v, "slot") for _, v in _slot_values(value))


def _copy_module(module, memo):
    template = deepcopy(module, memo)
    for child in module.modules():
        copied = memo.get(id(child))
        if copied is None:
            continue  # A parent copy hook rebuilt this child itself.
        for slot, value in _slot_values(child):
            # A module's copy hooks may already have restored this slot.
            try:
                slot.__get__(copied)
            except AttributeError:
                slot.__set__(copied, deepcopy(value, memo))
    original = {id(value) for value, _ in _instance_state(module)}
    for value, role in _instance_state(template):
        if id(value) in original:
            raise TypeError(
                f"the copy kept a live source {role}; rebuild the capture for the copied module "
                "or pass its state as explicit inputs to structax.linear"
            )
    return template


@dataclass(frozen=True)
class _ModuleSnapshot:
    _template: nn.Module | str = field(compare=False, repr=False)
    configuration: object = field(repr=False)

    @property
    def template(self) -> nn.Module:
        if isinstance(self._template, str):
            raise TypeError(self._template)
        return self._template

    @classmethod
    def of(cls, module, arrays, resource_copies):
        """Capture the module configuration and its template with tensor slots unbound."""
        memo = {id(t): torch.empty(0, device="meta") for t in arrays}
        slots = {id(memo[id(t)]): i for i, t in enumerate(arrays)}
        slots[id(None)] = None
        for resource, copied in resource_copies:
            if isinstance(resource, (Tensor, nn.Module)) or resource is copied:
                raise ValueError("resource_copies needs independent copies of non-tensor resources")
            memo[id(resource)] = copied
        try:
            template = _copy_module(module, memo)
        except (MemoryError, RecursionError):
            raise
        except Exception as error:
            reason = str(error).partition("\n")[0] or type(error).__name__
            return cls(
                f"Cannot copy {type(module).__name__} for a PyTorch operator ({reason}). "
                "Supply resource_copies or define __deepcopy__ or __getstate__ and __setstate__.",
                object(),
            )
        modules = tuple(template.modules())
        indices = {id(child): i for i, child in enumerate(modules)}
        seen, configuration = {}, []
        for child in modules:
            registries = ("_modules", "_parameters", "_buffers")
            attributes = [(k, v) for k, v in vars(child).items() if k not in registries]
            attributes.extend(_slot_values(child))
            try:
                configuration.append(
                    (
                        type(child),
                        tuple((name, _static_key(v, seen)) for name, v in attributes),
                        tuple((k, indices.get(id(v))) for k, v in child._modules.items()),
                        tuple((k, slots[id(v)]) for k, v in child._parameters.items()),
                        tuple((k, slots[id(v)]) for k, v in child._buffers.items()),
                    )
                )
            except (TypeError, KeyError):
                # Opaque configuration or a tensor rebuilt by a copy hook needs its own plan.
                return cls(template, object())
        return cls(template, tuple(configuration))


class _ModuleFunction(nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, f, *args):
        return f(self.model, *args)


def _differential_action(snapshot, f, names, coordinates, frozen_names, restore):
    module = _ModuleFunction(snapshot.template)
    state_names = tuple(f"model.{name}" for name in (*names, *frozen_names))

    def evaluate(vector, *arrays):
        frozen, args = restore(arrays)
        tensors = (*coordinates.unravel(vector), *frozen)
        return _call(module, state_names, tensors, (f, *args))

    return evaluate


# The core identifies differential actions by callable identity.
_cached_differential = lru_cache(maxsize=128)(_differential_action)


@dataclass(frozen=True)
class ModuleCoordinates:
    """The selected parameters of a PyTorch module in flat coordinates."""

    vector: Tensor
    _snapshot: _ModuleSnapshot = field(init=False, repr=False)
    _names: tuple[str, ...] = field(init=False, repr=False)
    _coordinates: _Coordinates = field(init=False, repr=False)
    _frozen_names: tuple[str, ...] = field(init=False, repr=False)
    _frozen: tuple[Tensor, ...] = field(init=False, repr=False)

    @classmethod
    def _create(cls, vector, snapshot, names, coordinates, frozen_names, frozen):
        result = object.__new__(cls)
        object.__setattr__(result, "vector", vector)
        object.__setattr__(result, "_snapshot", snapshot)
        object.__setattr__(result, "_names", names)
        object.__setattr__(result, "_coordinates", coordinates)
        object.__setattr__(result, "_frozen_names", frozen_names)
        object.__setattr__(result, "_frozen", frozen)
        return result

    @property
    def size(self) -> int:
        """The number of scalar coordinates."""
        return self.vector.numel()

    def ravel(self, tree: nn.Module | Mapping[str, Tensor]) -> Tensor:
        """Flatten the selected parameters of a matching module, gradient or update."""
        if isinstance(tree, nn.Module):
            tree = dict(tree.named_parameters())
        tensors = tuple(tree.get(name) for name in self._names)
        if any(not isinstance(t, Tensor) for t in tensors) or (
            _Coordinates.of(tensors) != self._coordinates
        ):
            raise ValueError("Expected tensors matching the parameter names, shapes and dtypes")
        return _ravel(tensors) if tensors else self.vector.new_empty(0)

    def unravel(self, vector: Tensor) -> dict[str, Tensor]:
        """Rebuild an update dictionary with an entry for each selected parameter."""
        if vector.shape != self.vector.shape:
            raise ValueError(f"Expected a parameter vector of shape {tuple(self.vector.shape)}")
        tensors = self._coordinates.unravel(vector.to(self.vector))
        return dict(zip(self._names, tensors, strict=True))

    def _differential(self, derivative, f, args):
        restore, arrays = split_args((self._frozen, args))
        key = (self._snapshot, f, self._names, self._coordinates, self._frozen_names, restore)
        try:
            hash(key)
        except TypeError:
            evaluate = _differential_action(*key)
        else:
            evaluate = _cached_differential(*key)
        return derivative(evaluate, self.vector, *arrays)

    def jacobian(self, f: Callable, *args: Any) -> Operator:
        """The Jacobian of the vector-valued function f(model, *args)."""
        return self._differential(jacobian, f, args)

    def hessian(self, f: Callable, *args: Any) -> Operator:
        """The Hessian of the scalar-valued function f(model, *args)."""
        return self._differential(hessian, f, args)


def module_coordinates(
    model: nn.Module,
    filter_spec: Callable[[nn.Parameter], bool] | None = None,
    *,
    resource_copies: _ResourceCopies = (),
) -> ModuleCoordinates:
    """Give the selected parameters flat coordinates. The filter defaults to `p.requires_grad`.

    Jacobians and Hessians use the module configuration captured here.
    `resource_copies` supplies pairs of an original resource and its independent
    replacement in this snapshot, for objects such as locks that cannot be deep-copied.
    """
    if not isinstance(model, nn.Module):
        raise TypeError("space expects a PyTorch module")
    parameters = {
        name: tensor
        for name, tensor in model.named_parameters()
        if (tensor.requires_grad if filter_spec is None else filter_spec(tensor))
    }
    tensors = tuple(parameters.values())
    if any(not _inexact(t) for t in tensors):
        raise TypeError("Select only inexact tensor parameters with filter_spec")
    state = _state(model)
    frozen = {name: t for name, t in state.items() if name not in parameters}
    if tensors:
        vector = _ravel(tensors)
    else:
        example = next(iter(frozen.values()), None)
        dtype = example.dtype if _inexact(example) else torch.get_default_dtype()
        vector = torch.empty(0, dtype=dtype, device=getattr(example, "device", None))
    return ModuleCoordinates._create(
        vector,
        _ModuleSnapshot.of(model, state.values(), resource_copies),
        tuple(parameters),
        _Coordinates.of(tensors),
        tuple(frozen),
        tuple(frozen.values()),
    )


@dataclass(frozen=True)
class _LinearAction:
    module: _ModuleSnapshot
    names: tuple[str, ...]
    in_tree: TreeSpec
    coordinates: _Coordinates
    out_tree: TreeSpec
    input_dtype: torch.dtype
    dtype: torch.dtype

    def __call__(self, vector, *arrays):
        state = arrays if self.names else ()

        def apply(seed):
            x = self.in_tree.unflatten(self.coordinates.unravel(seed.to(self.input_dtype)))
            out = _call(self.module.template, self.names, state, (x,))
            return _ravel(self.out_tree.flatten_up_to(out))

        if not self.input_dtype.is_complex and vector.is_complex():
            result = apply(vector.real) + 1j * apply(vector.imag)
        else:
            result = apply(vector)
        return result.to(torch.promote_types(self.dtype, vector.dtype))


def linear(
    module: nn.Module, in_example: Any, *, resource_copies: _ResourceCopies = ()
) -> Operator:
    """Wrap a linear module acting on a tensor PyTree, using flat coordinates.

    The caller supplies a linear action with inexact tensor leaves, all real or all
    complex across the input and output. For a PyTorch Linear, set bias=False.
    Configuration, including training mode, is captured here. Parameters and buffers
    remain tensor inputs. Instance callbacks with captured state need independent
    copies. The module's code must depend only on its arguments and owned state.
    As in `space`, `resource_copies` supplies independent replacements.
    """
    if not isinstance(module, nn.Module):
        raise TypeError("linear expects a PyTorch module")
    in_leaves, in_tree = tree_flatten(in_example)
    if not in_leaves or any(not _inexact(t) for t in in_leaves):
        raise TypeError("linear needs inexact tensor leaves in its input and output")
    state = _state(module)
    arrays = tuple(state.values())
    snapshot = _ModuleSnapshot.of(module, arrays, resource_copies)
    with torch.no_grad():
        out_example = _call(snapshot.template, state, arrays, (in_example,))
    out_leaves, out_tree = tree_flatten(out_example)
    if not out_leaves or any(not _inexact(t) for t in out_leaves):
        raise TypeError("linear needs inexact tensor leaves in its input and output")
    if len({t.is_complex() for t in (*in_leaves, *out_leaves)}) > 1:
        raise TypeError("linear needs wholly real or wholly complex coordinates")
    domain, codomain = map(_ravel, (in_leaves, out_leaves))
    dtype = torch.promote_types(domain.dtype, codomain.dtype)
    action = _LinearAction(
        snapshot,
        tuple(state),
        in_tree,
        _Coordinates.of(in_leaves),
        out_tree,
        domain.dtype,
        dtype,
    )
    # A parameterless module still needs a tensor to select the PyTorch backend.
    return _linear(
        action, (codomain.numel(), domain.numel()), dtype, inputs=arrays or (domain.new_empty(0),)
    )


def from_torch_sparse(
    tensor: Tensor, *properties: Property, static_pattern: bool = False
) -> Operator:
    """Wrap a 2D COO, CSR or CSC tensor, keeping its device, dtype and gradients.

    Duplicate entries add. Inexact COO tensors are coalesced to expose differentiable
    values; integer contributions stay separate until arithmetic chooses its dtype.
    `static_pattern=True` copies coordinates to host tuples for direct plans.
    Gradients through CSR/CSC construction require sorted, unique indices in PyTorch;
    use COO for duplicate entries that need gradients through their construction.
    """
    if not isinstance(tensor, Tensor) or tensor.layout not in (
        torch.sparse_coo,
        torch.sparse_csr,
        torch.sparse_csc,
    ):
        raise TypeError("from_torch_sparse expects a COO, CSR or CSC sparse tensor")
    if tensor.ndim != 2 or tensor.dense_dim() != 0:
        raise ValueError("from_torch_sparse expects a two-dimensional scalar sparse tensor")
    if tensor.layout == torch.sparse_coo:
        if _inexact(tensor):
            tensor = tensor.coalesce()
            values, indices = tensor.values(), tensor.indices()
        else:
            values, indices = tensor._values(), tensor._indices()
        rows, cols = indices.unbind()
    else:
        values = tensor.values()
    if tensor.layout == torch.sparse_csr:
        rows = torch.repeat_interleave(
            torch.arange(tensor.shape[0], device=tensor.device, dtype=tensor.crow_indices().dtype),
            tensor.crow_indices().diff(),
            output_size=values.numel(),
        )
        cols = tensor.col_indices()
    elif tensor.layout == torch.sparse_csc:
        rows = tensor.row_indices()
        cols = torch.repeat_interleave(
            torch.arange(tensor.shape[1], device=tensor.device, dtype=tensor.ccol_indices().dtype),
            tensor.ccol_indices().diff(),
            output_size=values.numel(),
        )
    if static_pattern:
        return static_sparse(
            values, tuple(rows.tolist()), tuple(cols.tolist()), tensor.shape, *properties
        )
    return sparse(values, rows, cols, tensor.shape, *properties)


__all__ = ["ModuleCoordinates", "module_coordinates", "linear", "from_torch_sparse"]
