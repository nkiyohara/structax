"""Plan summaries and versioned executable plan manifests."""

import json
from dataclasses import fields, is_dataclass
from enum import Enum
from functools import lru_cache
from hashlib import sha256
from pathlib import Path

import numpy as np

from ..algebra import TensorNetwork
from ..backends import by_name
from ..errors import Unsupported
from ..ir.program import Region
from ..kernels.cost import Poly
from ..rules.library import select
from .objectives import restore_selection, selection
from .operators import (
    _array_dtype,
    _atomic_write,
    _decode_scalar,
    _encode,
    _json,
    _library_version,
    _restore_tensor_network,
    _type_name,
)


def program_fingerprint(program, *, layout=None):
    """Identify the final SSA and optionally bind its ordered inputs to the query."""
    signature = _program_signature(program)
    if layout is not None:
        signature = [layout.backend, _encode(layout.tree), signature]
    return sha256(_json(signature).encode("ascii")).hexdigest()


def _program_signature(program):
    ids = {}

    def declare(value):
        index = ids.setdefault(value, len(ids))
        return [
            index,
            _encode(value.shape),
            _encode(value.dtype),
            value.per_column,
            [ids.setdefault(guard, len(ids)) for guard in value.guards],
        ]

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
                for name in ("flops", "stored_entries", "depth")
            },
            "kernel_flops": {name: str(amount) for name, amount in value.kernel_flops},
        }

    limits = {
        f.name: getattr(plan.limits, f.name) for f in fields(plan.limits) if f.name != "cost_model"
    }
    if (target := plan.limits.cost_model) is not None:
        if not is_dataclass(target):
            raise Unsupported(
                f"To export plan metadata for cost model {target.name!r}, "
                "use a frozen dataclass with fields for its reproducible settings"
            )
        limits["cost_model"] = _encode(target)
    core = {
        "version": _PLAN_VERSION,
        "objective": selection(plan.objective),
        "library_version": _library_version(),
        "kernels": plan.rules.kernels.fingerprint,
        "queries": _encode(plan._layout.tree),
        "limits": limits,
        "verify_residuals": plan._assembled.graph.verify_residuals,
        "program": program_fingerprint(plan._program),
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
    if cost.joint is not None:
        core["cost"]["joint"] = {
            "forward": work(cost.joint.forward),
            "reverse": work(cost.joint.reverse) if cost.joint.reverse is not None else None,
            "seconds": str(cost.joint.seconds) if cost.joint.seconds is not None else None,
        }
    fingerprint = sha256(_json(core).encode("ascii")).hexdigest()
    return {**core, "backend": plan.backend.name, "fingerprint": fingerprint}


def save_plan_metadata(plan, path) -> None:
    """Save the plan summary as JSON."""
    summary = _json(plan_summary(plan))
    _atomic_write(path, lambda stream: stream.write((summary + "\n").encode("ascii")))


_PLAN_VERSION = 3
_GOAL_GRAPH = "structax.planner.goals.GoalGraph"


def _plan_rules(rules):
    from ..api.defaults import default_rules

    return default_rules if rules is None else rules


@lru_cache(maxsize=1)
def _source_fingerprint():
    """The installed implementation is immutable for this process lifetime."""
    root = Path(__file__).resolve().parent.parent
    digest = sha256()
    for path in sorted(root.rglob("*.py")):
        digest.update(str(path.relative_to(root)).encode("utf8"))
        digest.update(path.read_bytes())
    return digest.digest()


@lru_cache(maxsize=512)
def _code_signature(code):
    """Describe executable code independently of source location and debug metadata."""
    from types import CodeType

    def encode(value):
        if isinstance(value, CodeType):
            names = (
                "co_argcount",
                "co_posonlyargcount",
                "co_kwonlyargcount",
                "co_nlocals",
                "co_stacksize",
                "co_flags",
                "co_code",
                "co_consts",
                "co_names",
                "co_varnames",
                "co_name",
                "co_qualname",
                "co_exceptiontable",
                "co_freevars",
                "co_cellvars",
            )
            return {"code": {name: encode(getattr(value, name)) for name in names}}
        if isinstance(value, bytes):
            return {"bytes": value.hex()}
        if isinstance(value, slice):
            return {"slice": [encode(value.start), encode(value.stop), encode(value.step)]}
        if isinstance(value, (tuple, frozenset)):
            parts = [encode(part) for part in value]
            return {
                type(value).__name__: sorted(parts, key=_json)
                if isinstance(value, frozenset)
                else parts
            }
        return _encode(value, records={})

    return encode(code)


def _rules_fingerprint(rules):
    """Installed rules are immutable; custom callables retain dynamic invalidation."""
    if rules is _plan_rules(None):
        return _installed_rules_fingerprint(rules)
    return _dynamic_rules_fingerprint(rules)


@lru_cache(maxsize=1)
def _installed_rules_fingerprint(rules):
    return _dynamic_rules_fingerprint(rules)


def _dynamic_rules_fingerprint(rules):
    """Cache rule policy while detecting replacement code and captured settings."""
    signatures = []
    for rule in rules:
        for item in fields(rule):
            function = getattr(rule, item.name)
            code = getattr(function, "__code__", None)
            if code is not None:
                captured = (
                    tuple(c.cell_contents for c in (function.__closure__ or ())),
                    function.__defaults__,
                    function.__kwdefaults__,
                )
                signatures.append((_json(_code_signature(code)), _json(_encode(captured))))
    if hasattr(rules, "kernels"):
        rules.kernels.require_portable()
        target = rules.mode
        signatures.append(
            (rules.kernels.fingerprint, _json((target, rules.device, rules.tf32, rules.providers)))
        )
        if rules.codecs:
            signatures.append(("codecs", _json(rules.codecs.contract)))
    return _fingerprint(tuple(rules), tuple(signatures))


@lru_cache(maxsize=128)
def _fingerprint(rules, signatures):
    """Include rule policy and installed implementation, not just display names."""

    digest = sha256(_json([_encode(rule) for rule in rules]).encode("ascii"))
    for code, captured in signatures:
        digest.update(code.encode("ascii"))
        digest.update(captured.encode("ascii"))
    digest.update(_source_fingerprint())
    return digest.hexdigest()


def _plan_symbols(rules, codecs):
    """Allow only already installed record types and explicitly supplied rule objects.

    A JSON document never selects a module to import or a callable to execute.
    Shapes and rules are trusted local objects, referenced by stable names.
    """
    from ..egraph.operator_egraph import collect_literal_sum
    from ..rules import forms
    from .records import PLAN_TYPES

    symbols = {"rule:builtin:collect_literal_sum": collect_literal_sum}
    for kind in (*PLAN_TYPES, *codecs.builtin, *codecs.plan_types):
        symbols[_type_name(kind)] = kind
    for form in forms.CHECKPOINT_FORMS:
        symbols[f"shape:{form.id}@{form.version}"] = form
    for i, rule in enumerate(rules):
        symbols[f"rule:{i}:{rule.id}"] = rule
        if rule.kind in ("factorization", "recognition"):
            for form in rule.gives if isinstance(rule.gives, tuple) else (rule.gives,):
                if form.element is None:
                    symbols[f"shape:{form.id}@{form.version}"] = form
    symbols["rules"] = rules
    return symbols


class _PlanCodec:
    """Data-only object table preserving the identity of SSA values and shared goals."""

    def __init__(self, rules, binding=None, *, codecs=None):
        if codecs is None:
            codecs = rules.codecs or _plan_rules(None).codecs
        self.binding = binding
        self.symbols = _plan_symbols(rules, codecs)
        self.symbols.update(codecs.records)
        self.names = {id(value): name for name, value in self.symbols.items()}
        self.objects = []
        self.ids = {}
        self.decoded = {}
        self.active = set()

    def encode(self, value):
        from fractions import Fraction

        from ..kernels.library import KernelRef
        from ..rules.forms import FactoredForm

        if isinstance(value, KernelRef):
            return {"kernel": str(value)}
        if id(value) in self.names:
            return {"symbol": self.names[id(value)]}
        if value is None or type(value) in (bool, int, str):
            return value
        if isinstance(value, np.dtype):
            return {"dtype": value.str}
        if type(value) is float:
            return {"float": value.hex()}
        if type(value) is complex:
            return {"complex": [value.real.hex(), value.imag.hex()]}
        if isinstance(value, np.generic):
            return {"scalar": [value.dtype.str, value.tobytes().hex()]}
        if isinstance(value, Fraction):
            return {"fraction": [value.numerator, value.denominator]}
        if value is Ellipsis:
            return {"ellipsis": True}
        if isinstance(value, Enum):
            return {"enum": [_type_name(type(value)), self.encode(value.value)]}
        if isinstance(value, FactoredForm):
            if value.element is None:
                raise ValueError(f"Cannot persist unregistered shape {value.name!r}")
            return {"each": self.encode(value.element)}
        identity = id(value)
        if identity in self.ids:
            return {"ref": self.ids[identity]}
        index = len(self.objects)
        self.ids[identity] = index
        self.objects.append(None)
        if isinstance(value, (tuple, list, set, frozenset)):
            # Ordered containers retain query order; sets use stable encoded ordering.
            items = [self.encode(part) for part in value]
            if isinstance(value, (set, frozenset)):
                items.sort(key=_json)
            record = {"container": type(value).__name__, "items": items}
        elif isinstance(value, dict):
            record = {
                "container": "dict",
                "items": [[self.encode(k), self.encode(v)] for k, v in value.items()],
            }
        elif is_dataclass(value) and id(type(value)) in self.names:
            name = self.names[id(type(value))]
            record = {
                "record": name,
                "fields": {
                    f.name: (
                        None
                        if name == _GOAL_GRAPH and f.name == "operator_egraph"
                        else self.encode(getattr(value, f.name))
                    )
                    for f in fields(value)
                    if f.init
                },
            }
        else:
            raise ValueError(f"Cannot persist plan value of type {_type_name(type(value))}")
        self.objects[index] = record
        return {"ref": index}

    def decode(self, value):
        if isinstance(value, dict) and set(value) == {"kernel"}:
            return self.binding.resolve(value["kernel"])
        from fractions import Fraction

        from ..rules.forms import each

        if value is None or type(value) in (bool, int, str):
            return value
        if not isinstance(value, dict) or len(value) != 1:
            raise ValueError("Invalid plan entry")
        ((tag, data),) = value.items()
        if tag == "symbol":
            return self.symbols[data]
        if tag == "dtype":
            return _array_dtype(data)
        if tag == "float":
            return float.fromhex(data)
        if tag == "complex":
            return complex(*map(float.fromhex, data))
        if tag == "fraction":
            return Fraction(*data)
        if tag == "scalar":
            return _decode_scalar(data)
        if tag == "ellipsis" and data is True:
            return Ellipsis
        if tag == "enum":
            kind = self.symbols[data[0]]
            if not isinstance(kind, type) or not issubclass(kind, Enum):
                raise ValueError("Invalid plan enum")
            return kind(self.decode(data[1]))
        if tag == "each":
            return each(self.decode(data))
        if tag != "ref" or type(data) is not int or not 0 <= data < len(self.objects):
            raise ValueError("Invalid plan reference")
        if data in self.decoded:
            return self.decoded[data]
        if data in self.active:
            raise ValueError("Cyclic plan data")
        self.active.add(data)
        record = self.objects[data]
        if set(record) == {"container", "items"}:
            kind = record["container"]
            items = record["items"]
            if kind == "dict":
                result = {self.decode(k): self.decode(v) for k, v in items}
            else:
                result = {"tuple": tuple, "list": list, "set": set, "frozenset": frozenset}[kind](
                    self.decode(v) for v in items
                )
        elif set(record) == {"record", "fields"}:
            kind = self.symbols.get(record["record"])
            if kind is None:
                raise ValueError(
                    f"Unknown plan record {record['record']!r}. Check the supplied codecs."
                )
            if not isinstance(kind, type) or not is_dataclass(kind):
                raise ValueError("Invalid plan record")
            name = _type_name(kind)
            parts = record["fields"]
            names = {f.name for f in fields(kind) if f.init}
            if not isinstance(parts, dict) or parts.keys() != names:
                raise ValueError("Invalid plan record fields")
            if name == _GOAL_GRAPH and parts.get("operator_egraph") is not None:
                raise ValueError("Invalid plan operator e-graph")
            decoded = {k: self.decode(v) for k, v in parts.items()}
            if kind is TensorNetwork:
                result = _restore_tensor_network(
                    decoded, self.symbols["structax.algebra.nodes._Coefficient"]
                )
            else:
                result = kind(**decoded)
        else:
            raise ValueError("Invalid plan object")
        self.decoded[data] = result
        self.active.remove(data)
        return result


def save_plan(plan, path, *, codecs=None, library=None):
    """Atomically store an executable plan and its selected policy as versioned JSON.

    Arrays and arbitrary Python callables are unsupported. The checkpoint retains
    compiled instructions, selected candidates, rewrite proofs and derivative
    metadata. The live operator e-graph is transient search state. Loading
    restores the recorded program and policy without running planner search.
    """
    from ..api.plans import Plan

    if not isinstance(plan, Plan):
        raise TypeError("save_plan expects a Plan")
    _, codecs = select(library, plan.rules, codecs, _plan_rules(None))
    plan.rules.kernels.require_portable()
    codec = _PlanCodec(plan.rules, codecs=codecs)
    root = codec.encode((plan._layout, plan._assembled, plan.limits, plan.tuning, plan.joint_cost))
    payload = {"root": root, "objects": codec.objects, "objective": selection(plan.objective)}
    document = {
        "schema": "structax.plan",
        "version": _PLAN_VERSION,
        "library_version": _library_version(),
        "backend": plan.backend.name,
        "rules_fingerprint": _rules_fingerprint(plan.rules),
        "codec_fingerprint": sha256(_json(codecs.contract).encode()).hexdigest(),
        "payload": payload,
        "checksum": sha256(_json(payload).encode("ascii")).hexdigest(),
    }
    _atomic_write(path, lambda stream: stream.write((_json(document) + "\n").encode("ascii")))


def load_plan(path, *, rules=None, codecs=None, library=None):
    """Restore a Plan without search, rejecting incompatible schema or installed rules."""
    from ..api.plans import Plan
    from ..ir import Program
    from ..planner.assemble import Assembled, check_limits
    from ..planner.structure import InputLayout

    rules, codecs = select(library, rules, codecs, _plan_rules(None))
    try:
        with open(path, encoding="ascii") as stream:
            document = json.load(stream)
        if (
            not isinstance(document, dict)
            or document.get("schema") != "structax.plan"
            or type(document.get("version")) is not int
            or document["version"] != _PLAN_VERSION
        ):
            raise ValueError("Incompatible plan schema/version")
        if document.get("rules_fingerprint") != _rules_fingerprint(rules):
            raise ValueError("Incompatible plan rule-set fingerprint")
        if document.get("codec_fingerprint") != sha256(_json(codecs.contract).encode()).hexdigest():
            raise ValueError("Incompatible plan codec fingerprint")
        payload = document["payload"]
        if document["checksum"] != sha256(_json(payload).encode("ascii")).hexdigest():
            raise ValueError("Plan checksum mismatch")

        codec = _PlanCodec(rules, rules.bind(by_name(document["backend"])), codecs=codecs)
        codec.objects = payload["objects"]
        root = codec.decode(payload["root"])
        if not isinstance(root, tuple) or len(root) != 5:
            raise ValueError("Invalid executable plan")
        structure, assembled, limits, tuning, price = root
        if (
            not isinstance(structure, InputLayout)
            or not isinstance(assembled, Assembled)
            or not isinstance(assembled.program, Program)
            or assembled.graph.rules is not rules
        ):
            raise ValueError("Invalid executable plan")
        if structure != assembled.graph.structure or structure.backend != document["backend"]:
            raise ValueError("Inconsistent plan structure/backend")
        if limits != assembled.graph.limits:
            raise ValueError("Inconsistent plan limits")
        check_limits(assembled.graph, assembled.program)
        target = restore_selection(structure, assembled, payload["objective"], price, tuning)
        return Plan(structure, assembled, rules, limits, tuning, target, price)
    except (KeyError, TypeError, IndexError, AttributeError, RecursionError) as error:
        raise ValueError(f"Invalid plan checkpoint: {error}") from error


def plan_cache_key(structure, limits, verify_residuals, rules, *, mask=None):
    """Stable key for the static query structure, backend, limits, checks and rules."""
    rules = _plan_rules(rules)
    core = (
        _PLAN_VERSION,
        mask,
        structure,
        limits,
        verify_residuals,
        by_name(structure.backend).default_dtype,
    )
    # A callable record can carry configuration. Inspect only the records
    # explicitly selected by this binding, leaving opaque callbacks alone.
    codecs = rules.codecs or _plan_rules(None).codecs
    records = dict(codecs.records)
    records.update((kind.__name__, kind) for kind in codecs.plan_types)
    key = _json(_encode(core, records=records)) + _rules_fingerprint(rules)
    return sha256(key.encode("ascii")).hexdigest()


def load_or_save_plan(cache_dir, key, build_plan, *, rules=None, mask=None):
    """Load an existing cache entry or atomically publish a newly built plan.

    Concurrent builders may do duplicate work; readers always see a complete file.
    Incompatible or corrupt entries raise ValueError instead of silently rebuilding.
    """
    if not isinstance(key, str) or len(key) != 64 or any(c not in "0123456789abcdef" for c in key):
        raise ValueError("A plan cache key must be a SHA-256 hex digest")
    directory = Path(cache_dir)
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f"{key}.json"
    try:
        plan = load_plan(path, rules=rules)
    except FileNotFoundError:
        plan = build_plan()
        save_plan(plan, path)
        return plan
    if plan.objective.mask != mask or key != plan_cache_key(
        plan._layout, plan.limits, plan._graph.verify_residuals, plan.rules, mask=mask
    ):
        raise ValueError("Cached plan does not match the requested structure or objective")
    return plan


__all__ = ["plan_summary", "save_plan_metadata", "load_plan", "save_plan"]
