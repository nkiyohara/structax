"""Versioned operator checkpoints and data-only plan summaries."""

import json
import os
from dataclasses import fields, is_dataclass
from enum import Enum
from importlib import import_module
from numbers import Number
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
from array_api_compat import is_jax_array, is_torch_array

from ..algebra import Axis, Signature, TensorNetwork, TensorNode, TensorSpace, Wire
from ..backends import by_name, canonical_dtype, use_backend
from ..errors import Unsupported
from ..fields import Structured
from ..functions.matrix_functions.scalar import BUILTIN_SCALAR_FUNCTIONS
from ..kernels.cost import Poly
from ..operators import MatrixFunction, Operator
from ..properties import Property
from ..structures.sparse_direct import SparseAnalysis, SparseOrdering, SparseQRAnalysis

_VERSION = 1


def _library_version():
    return import_module("structax").__version__


def _record_types():
    """Discover stored operator records after the public package loads its families."""
    import_module("structax")
    records = {
        kind.__name__: kind
        for kind in (
            Property,
            MatrixFunction,
            SparseAnalysis,
            SparseQRAnalysis,
            Axis,
            TensorNode,
            *(
                kind
                for kind in TensorNode.__subclasses__()
                if kind.__module__ == TensorNode.__module__
            ),
            Signature,
            TensorSpace,
            Wire,
        )
    }
    for kind in Structured.__subclasses__():
        if kind.__module__ == "structax.structures.hierarchical.operators" and kind.__name__ in {
            "_ULVNode",
            "_SymmetricNode",
            "_InverseNode",
        }:
            records[kind.__name__] = kind
    pending = list(Operator.__subclasses__())
    seen = set()
    while pending:
        kind = pending.pop()
        if kind in seen:
            continue
        seen.add(kind)
        pending.extend(kind.__subclasses__())
        if (
            not kind.__module__.startswith("structax.")
            or kind.shape is Operator.shape
            or not kind._serializable
        ):
            continue
        name = kind.__name__
        if name in records and records[name] is not kind:
            raise ValueError(
                f"Duplicate checkpoint record name {name!r}: "
                f"{_type_name(records[name])} and {_type_name(kind)}"
            )
        records[name] = kind
    return records


def _json(value):
    return json.dumps(
        value, ensure_ascii=True, allow_nan=False, separators=(",", ":"), sort_keys=True
    )


def _record(value, encode):
    parts = {}
    for field in fields(value):
        part = getattr(value, field.name)
        if (
            field.name == "coefficient"
            and isinstance(value, TensorNetwork)
            and isinstance(part, np.generic)
        ):
            # A NumPy coefficient is a static number, including on JAX or Torch.
            parts[field.name] = _encode(part, records={})
        else:
            parts[field.name] = encode(part)
    return parts


def _type_name(kind):
    return f"{kind.__module__}.{kind.__qualname__}"


def _restore_tensor_network(parts, coefficient_type):
    """Restore an already canonical incidence table with its exact storage bindings."""
    nodes, scalars, wires = (parts[name] for name in ("nodes", "_coefficients", "wires"))
    outputs, inputs = parts["output_ports"], parts["input_ports"]
    if (
        not all(isinstance(items, tuple) for items in (nodes, scalars, wires, outputs, inputs))
        or not all(isinstance(node, TensorNode) for node in nodes)
        or not all(isinstance(node, coefficient_type) for node in scalars)
        or not all(isinstance(wire, Wire) for wire in wires)
        or not isinstance(parts["coefficient"], Number)
    ):
        raise ValueError("Invalid tensor network record")
    for port in (*outputs, *inputs, *(p for node in (*nodes, *scalars) for p in node.ports)):
        if type(port) is not int or not 0 <= port < len(wires):
            raise ValueError("wire index outside the incidence table")
    for node in (*nodes, *scalars):
        if tuple(wires[port].axis for port in node.ports) != node.signature.axes:
            raise ValueError("generator port disagrees with wire type")
    # Canonicalization can reorder interchangeable generators or create new zero
    # storage. Both would change the input slots referenced by compiled instructions.
    network = object.__new__(TensorNetwork)
    for name, value in parts.items():
        object.__setattr__(network, name, value)
    return network


def _encode(value, array=None, *, records=None):
    """Encode literals, containers and records. A checkpoint supplies an array writer."""
    if records is None:
        records = _record_types()
    kind = type(value)

    def child(part):
        return _encode(part, array, records=records)

    if value is None or kind in (bool, int, str):
        return value
    if kind is float:
        return {"float": value.hex()}
    if kind is complex:
        return {"complex": [value.real.hex(), value.imag.hex()]}
    if isinstance(value, np.dtype):
        return {"dtype": value.str}
    if isinstance(value, Poly):
        if array is not None:
            # A retained factor has concrete dimensions. Symbolic size formulas
            # describe the plan that produced it, not its stored data.
            return int(value)
        return {"formula": str(value), "value": child(value.value)}
    if isinstance(value, Enum):
        if array is None or kind is SparseOrdering:
            return {"enum": [_type_name(kind), child(value.value)]}
    if isinstance(value, tuple):
        return {"tuple": list(map(child, value))}
    if kind in (list, frozenset):
        parts = list(map(child, value))
        return {kind.__name__: sorted(parts, key=_json) if kind is frozenset else parts}
    if kind is dict:
        # Query dictionaries preserve the order in which queries were planned.
        return {"dict": [[child(key), child(part)] for key, part in value.items()]}
    if isinstance(value, MatrixFunction) and BUILTIN_SCALAR_FUNCTIONS.get(value.name) is value:
        return {"builtin_scalar": value.name}
    name = kind.__name__
    if name not in records:
        name = name.lstrip("_")
    if records.get(name) is kind:
        return {"record": [name, _record(value, child)]}
    if array is None:
        if value is Ellipsis:
            return {"ellipsis": True}
        if isinstance(value, np.generic):
            return {"scalar": [value.dtype.str, value.tobytes().hex()]}
        if callable(value):
            qualified = getattr(value, "__qualname__", None)
            module = getattr(value, "__module__", None)
            return {"callable": f"{module}.{qualified}" if qualified else _type_name(kind)}
        if is_dataclass(value) and not isinstance(value, type):
            return {"record": [_type_name(kind), _record(value, child)]}
    elif (
        isinstance(value, (np.ndarray, np.generic)) or is_torch_array(value) or is_jax_array(value)
    ):
        return {"array": array(value)}
    raise Unsupported(
        f"Cannot checkpoint {kind.__name__}; rebuild it and any Python callables in code, "
        "and checkpoint its data arrays as an operator with stored entries"
        if array is not None
        else f"Cannot describe plan metadata for {kind.__name__}"
    )


def _decode(value, array, *, records=None):
    if records is None:
        records = _record_types()
    if value is None or type(value) in (bool, int, str):
        return value
    if not isinstance(value, dict) or len(value) != 1:
        raise ValueError("Invalid checkpoint entry")
    ((tag, data),) = value.items()

    def child(part):
        return _decode(part, array, records=records)

    if tag == "array":
        if type(data) is not int or data < 0:
            raise ValueError("Invalid checkpoint array index")
        return array(data)
    if tag == "float":
        return float.fromhex(data)
    if tag == "complex":
        return complex(*map(float.fromhex, data))
    if tag == "dtype":
        return _array_dtype(data)
    if tag == "scalar":
        return _decode_scalar(data)
    if tag == "enum" and data[0] == _type_name(SparseOrdering):
        return SparseOrdering(child(data[1]))
    if tag in ("tuple", "list", "frozenset"):
        return {"tuple": tuple, "list": list, "frozenset": frozenset}[tag](map(child, data))
    if tag == "dict":
        return {child(key): child(part) for key, part in data}
    if tag == "builtin_scalar":
        if data not in BUILTIN_SCALAR_FUNCTIONS:
            raise ValueError(f"Unknown built-in scalar function {data!r}")
        return BUILTIN_SCALAR_FUNCTIONS[data]
    if tag == "record":
        name, parts = data
        kind = records.get(name)
        if kind is None:
            raise ValueError(f"Unknown checkpoint record {name!r}")
        if name == "TensorNetwork" and isinstance(parts, dict):
            # Version-one checkpoints predating typed cancellation have no scalar storage.
            parts = {"_coefficients": {"tuple": []}, **parts}
        if not isinstance(parts, dict) or parts.keys() != {field.name for field in fields(kind)}:
            raise ValueError(f"Invalid fields for checkpoint record {name!r}")
        decoded = {key: child(part) for key, part in parts.items()}
        if kind is TensorNetwork:
            if isinstance(coefficient := parts["coefficient"], dict) and "array" in coefficient:
                # Early manifests could store a static NumPy scalar as a 0D array.
                decoded["coefficient"] = _array_on_host(decoded["coefficient"]).reshape(())[()]
            return _restore_tensor_network(decoded, records["_Coefficient"])
        return kind(**decoded)
    raise ValueError(f"Unknown checkpoint entry {tag!r}")


def _array_dtype(dtype):
    dtype = np.dtype(dtype)
    if dtype.fields is not None or dtype.kind not in "biufc":
        raise ValueError(f"Unsupported checkpoint array dtype {dtype}")
    return dtype


def _decode_scalar(data):
    return np.frombuffer(bytes.fromhex(data[1]), dtype=_array_dtype(data[0])).reshape(())[()]


def _array_on_host(value):
    if is_torch_array(value):
        value = value.detach().resolve_conj().resolve_neg().cpu().numpy()
    result = np.asarray(value)
    _array_dtype(result.dtype)
    return result


def _atomic_write(path, write):
    path = Path(path)
    with NamedTemporaryFile(dir=path.parent, prefix=f".{path.name}.", delete=False) as stream:
        temp = Path(stream.name)
        try:
            write(stream)
            stream.close()
            os.replace(temp, path)
        finally:
            temp.unlink(missing_ok=True)


def save_operator(operator: Operator, path) -> None:
    """Save an operator to a NumPy archive with a versioned JSON manifest."""
    if not isinstance(operator, Operator):
        raise TypeError("save_operator expects a Structax operator")
    arrays = {}
    seen = {}

    def store(value):
        identity = id(value)
        if identity not in seen:
            index = len(seen)
            arrays[f"array_{index}"] = _array_on_host(value)
            seen[identity] = index
        return seen[identity]

    manifest = {
        "version": _VERSION,
        "library_version": _library_version(),
        "operator": _encode(operator, store),
    }
    arrays["manifest"] = np.frombuffer(_json(manifest).encode("ascii"), dtype=np.uint8)
    _atomic_write(path, lambda stream: np.savez_compressed(stream, **arrays))


def _converter(backend):
    by_name(backend)
    if backend == "numpy":
        return np.asarray
    if backend == "jax":
        import jax.numpy as jnp

        return jnp.asarray
    if backend == "torch":
        import torch

        return torch.from_numpy
    raise Unsupported(f"Cannot restore arrays for backend {backend!r}")


def load_operator(path, *, backend: str = "jax") -> Operator:
    """Load an operator and preserve its array dtypes on the selected backend.

    Each record must contain exactly the fields written by `save_operator`.
    Enable JAX x64 before loading 64-bit arrays into JAX. Build and run queries
    with restored NumPy operators inside `structax.backends.use_backend("numpy")`.
    """
    convert = _converter(backend)
    with open(path, "rb") as stream, use_backend(backend):
        archive = np.load(stream, allow_pickle=False)
        if isinstance(archive, np.ndarray):
            raise ValueError("An operator checkpoint must be an NPZ archive")
        with archive:
            encoded = archive["manifest"]
            if encoded.ndim != 1 or encoded.dtype != np.uint8:
                raise ValueError("Invalid operator checkpoint manifest")
            manifest = json.loads(encoded.tobytes())
            if not isinstance(manifest, dict) or manifest.get("version") != _VERSION:
                raise ValueError(f"Unsupported operator checkpoint version (expected {_VERSION})")

            arrays = {}

            def restore(index):
                if index not in arrays:
                    array = archive[f"array_{index}"]
                    dtype = _array_dtype(array.dtype)
                    target = convert(array)
                    if canonical_dtype(target) != dtype:
                        raise Unsupported(
                            f"Backend {backend!r} cannot restore {dtype} exactly; "
                            "enable JAX x64 for 64-bit JAX arrays or choose backend='numpy'"
                        )
                    arrays[index] = target
                return arrays[index]

            operator = _decode(manifest["operator"], restore)
            if not isinstance(operator, Operator):
                raise ValueError("The checkpoint does not contain an operator")
            return operator


__all__ = ["save_operator", "load_operator"]
