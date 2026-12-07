"""Versioned operator checkpoints and data-only plan summaries."""

import json
import os
from dataclasses import fields, is_dataclass
from enum import Enum
from hashlib import sha256
from importlib import import_module
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
from array_api_compat import is_jax_array, is_torch_array

from .backends import by_name, canonical_dtype, use_backend
from .errors import Unsupported
from .ir.program import Region
from .kernels.cost import Poly
from .operators import MatrixFunction, Operator
from .properties import Property
from .structures.sparse_direct import SparseOrdering

_VERSION = 1


def _record_types():
    """Discover stored operator records after the public package loads its families."""
    import_module("structax")
    records = {kind.__name__: kind for kind in (Property, MatrixFunction)}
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
            or kind.__name__.startswith("_")
            or kind.shape is Operator.shape
            or not kind.serializable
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
    return {field.name: encode(getattr(value, field.name)) for field in fields(value)}


def _type_name(kind):
    return f"{kind.__module__}.{kind.__qualname__}"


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
    if records.get(kind.__name__) is kind:
        return {"record": [kind.__name__, _record(value, child)]}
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
    if tag == "enum" and data[0] == _type_name(SparseOrdering):
        return SparseOrdering(child(data[1]))
    if tag in ("tuple", "list", "frozenset"):
        return {"tuple": tuple, "list": list, "frozenset": frozenset}[tag](map(child, data))
    if tag == "dict":
        return {child(key): child(part) for key, part in data}
    if tag == "record":
        name, parts = data
        kind = records.get(name)
        if kind is None:
            raise ValueError(f"Unknown checkpoint record {name!r}")
        if not isinstance(parts, dict) or parts.keys() != {field.name for field in fields(kind)}:
            raise ValueError(f"Invalid fields for checkpoint record {name!r}")
        return kind(**{key: child(part) for key, part in parts.items()})
    raise ValueError(f"Unknown checkpoint entry {tag!r}")


def _array_dtype(dtype):
    dtype = np.dtype(dtype)
    if dtype.fields is not None or dtype.kind not in "biufc":
        raise ValueError(f"Unsupported checkpoint array dtype {dtype}")
    return dtype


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


def save_operator(path, a: Operator) -> None:
    """Save an operator to a NumPy archive with a versioned JSON manifest."""
    if not isinstance(a, Operator):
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

    manifest = {"version": _VERSION, "operator": _encode(a, store)}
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


def _program_signature(program):
    ids = {}

    def declare(value):
        index = ids.setdefault(value, len(ids))
        return [index, _encode(value.shape), _encode(value.dtype)]

    def input_signature(value):
        if not isinstance(value, Region):
            return ids[value]
        return {
            "params": [declare(v) for v in value.params],
            "captures": [ids[v] for v in value.captures],
            "body": instructions(value.body),
            "results": [ids[v] for v in value.results],
            "status": ids[value.status],
        }

    def instructions(body):
        return [
            [
                ins.op,
                _encode(ins.static),
                [input_signature(v) for v in ins.inputs],
                [declare(v) for v in ins.outputs],
            ]
            for ins in body
        ]

    def output(value):
        if isinstance(value, tuple):
            return [output(v) for v in value]
        return ids[value]

    return [
        [declare(v) for v in program.inputs],
        instructions(program.body),
        [
            [output(r.value), ids[r.status], [[name, ids[v]] for name, v in r.diagnostics]]
            for r in program.results
        ],
    ]


def plan_summary(plan) -> dict:
    """Describe a plan as JSON data with a fingerprint independent of array values.

    The backend is recorded separately. Equivalent plans on other backends can have
    the same fingerprint. A Python callable is described by its qualified name.
    """
    cost = plan.cost()

    def work(value):
        return {
            **{
                name: str(Poly.constant(getattr(value, name)))
                for name in ("flops", "memory", "depth")
            },
            "kernel_flops": {name: str(amount) for name, amount in value.kernel_flops},
        }

    limits = {
        f.name: getattr(plan.limits, f.name) for f in fields(plan.limits) if f.name != "target"
    }
    if (target := plan.limits.target) is not None:
        if not is_dataclass(target):
            raise Unsupported(
                f"To export plan metadata for cost model {target.name!r}, "
                "use a frozen dataclass with fields for its reproducible settings"
            )
        limits["target"] = _encode(target)
    core = {
        "version": _VERSION,
        "queries": _encode(plan.structure.tree),
        "limits": limits,
        "check": plan.graph.check,
        "program": sha256(_json(_program_signature(plan.program)).encode("ascii")).hexdigest(),
        "rules": [
            {"name": rule.name, "proof": rule.proof, "reference": rule.reference}
            for rule in plan.rules_used
        ],
        "cost": {
            "factor": work(cost.factor),
            "queries": [[name, work(value)] for name, value in cost.queries.items()],
            "checks": work(cost.checks),
            "sizes": dict(cost.sizes),
        },
        "promises": {
            "verified": [[path, _encode(prop)] for path, prop in plan.verified],
            "relied_on": [[path, _encode(prop)] for path, prop in plan.relied_on],
        },
        "explanation": plan.explain(),
    }
    fingerprint = sha256(_json(core).encode("ascii")).hexdigest()
    return {**core, "backend": plan.backend.name, "fingerprint": fingerprint}


def save_plan_metadata(path, plan) -> None:
    """Save the plan summary as JSON."""
    summary = _json(plan_summary(plan))
    _atomic_write(path, lambda stream: stream.write((summary + "\n").encode("ascii")))


__all__ = ["load_operator", "plan_summary", "save_operator", "save_plan_metadata"]
