"""Cast, move and index stored operator arrays."""

from __future__ import annotations

from dataclasses import fields, replace

import numpy as np
from array_api_compat import is_jax_array, is_torch_array

from .. import kernels
from ..backends import backend_of, canonical_dtype
from ..fields import Structured, is_structure
from .base import Operator
from .expressions import Factored
from .helpers import (
    _cast_entries,
    _exact_cast,
    _full_slice,
    _index_array,
    _put_on_device,
)
from .leaves import (
    DFT,
    DST,
    BandedLU,
    Identity,
    Linear,
    Orthonormal,
    Permutation,
    Selection,
    ToeplitzLevinson,
    Zero,
)


def _axis_selection(key, n, like):
    if _full_slice(key):
        return None
    if isinstance(key, slice):
        picks = range(*key.indices(n))
        indices = np.arange(picks.start, picks.stop, picks.step, dtype=np.int64)
        largest = max(picks[0], picks[-1]) if picks else -1
    else:
        if isinstance(key, (tuple, list)) and any(isinstance(i, (bool, np.bool_)) for i in key):
            raise TypeError("operator indexing needs integer indices")
        if getattr(key, "ndim", 1) != 1 or np.isscalar(key):
            raise TypeError("operator indexing needs a slice or a one-dimensional integer array")
        try:
            indices = _index_array(key, "operator indices")
        except ValueError:
            raise TypeError("operator indexing needs a one-dimensional integer array") from None
        backend = backend_of(indices)
        if not backend.is_concrete(indices):
            raise TypeError(
                "operator indexing needs concrete indices. Use stx.selection for tracers."
            )
        dtype = canonical_dtype(indices.dtype)
        comparable = indices
        if is_torch_array(indices) and dtype.kind == "u" and dtype.itemsize > 1:
            comparable = kernels.astype(indices, dtype=np.int64)
        largest = -1
        if indices.shape[0]:
            least, largest = int(comparable.min()), int(comparable.max())
            if least < (-n if dtype.kind == "i" else 0) or largest >= n:
                raise IndexError(f"operator index out of bounds for axis of size {n}")
            if least < 0:
                word = np.dtype(np.int64 if n > np.iinfo(np.int32).max else np.int32)
                indices = _cast_entries(indices, np.promote_types(word, dtype))
                where = np.where if isinstance(indices, np.ndarray) else kernels.where
                indices = where(indices < 0, indices + n, indices)
                largest = int(indices.max())
    if is_torch_array(like) and isinstance(indices, np.ndarray):
        import torch

        indices = torch.as_tensor(indices, device=like.device)
    elif like is not None:
        if not isinstance(indices, np.ndarray) and backend_of(like) is not backend_of(indices):
            raise TypeError("operator and index arrays must use the same backend")
        if is_jax_array(like) and largest > np.iinfo(canonical_dtype(indices)).max:
            raise ValueError("JAX needs jax_enable_x64 for indices outside the 32-bit range")
        device = getattr(like, "device", None)
        if is_jax_array(like) or device is not None:
            indices = _put_on_device(indices, device)
    return Selection(indices, n)


def _convert_operator(operator, device, dtype):
    converted = {}

    def move(value, target, promised):
        if isinstance(value, Operator):
            changes = {}
            if target is not None:
                if isinstance(value, Linear) and value.dtype != target:
                    raise TypeError(
                        "Cannot cast an action-only operator. Rebuild it with a callable "
                        "and inputs for the requested dtype."
                    )
                saved = isinstance(value, (Factored, BandedLU, ToeplitzLevinson))
                if saved and value.dtype != target:
                    raise ValueError("Cast the original operator before computing a factorization")
                if isinstance(value, (Identity, Zero, DFT, DST, Selection, Permutation)):
                    if isinstance(value, DFT) and target.kind != "c":
                        raise ValueError("A DFT operator needs a complex dtype")
                    if isinstance(value, DST) and target.kind not in "fc":
                        raise ValueError("A sine operator needs a floating or complex dtype")
                    if not isinstance(value.dtype, np.dtype) or value.dtype != target:
                        changes["scalar_type"] = target
            promised = promised or bool(value.properties) or isinstance(value, Orthonormal)
            opaque = isinstance(value, (Linear, Factored, BandedLU, ToeplitzLevinson))
            for item in fields(value):
                if item.metadata.get("static"):
                    continue
                child = getattr(value, item.name)
                child_dtype = None if opaque or item.metadata.get("coordinate") else target
                result = move(child, child_dtype, promised)
                if result is not child:
                    changes[item.name] = result
            return replace(value, **changes) if changes else value
        if isinstance(value, Structured):
            return replace(
                value,
                **{
                    f.name: move(getattr(value, f.name), target, promised)
                    for f in fields(value)
                    if not f.metadata.get("static")
                },
            )
        if isinstance(value, (tuple, list)):
            return type(value)(move(item, target, promised) for item in value)
        if isinstance(value, dict):
            return {key: move(item, target, promised) for key, item in value.items()}
        if is_structure(value):
            if target is not None and type(value) in (int, float, complex):
                if type(value) is complex and target.kind != "c":
                    raise ValueError("Cannot cast a complex weight to a real dtype")
                if target.kind in "iu":
                    bounds = np.iinfo(target)
                    if type(value) is not int or not bounds.min <= value <= bounds.max:
                        raise ValueError(f"Cannot represent weight {value} as {target}")
            return value
        if target is not None:
            source = canonical_dtype(value.dtype)
            if source.kind == "c" and target.kind != "c":
                raise ValueError(f"Cannot cast complex entries from {source} to {target}")
            if (promised or target.kind in "iu") and not _exact_cast(source, target):
                reason = (
                    "could invalidate operator promises" if promised else "could truncate entries"
                )
                raise ValueError(f"Casting {source} to {target} {reason}")
        key = (id(value), target)
        if key not in converted:
            result = value if target is None else _cast_entries(value, target)
            if device is not None:
                placed = _put_on_device(result, device)
                if canonical_dtype(placed.dtype) != canonical_dtype(result.dtype):
                    raise ValueError(f"The device move cannot preserve dtype {result.dtype}")
                result = placed
            converted[key] = result
        return converted[key]

    return move(operator, dtype, False)
