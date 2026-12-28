"""Value-free plan metadata independent of executable checkpoint loading."""

from dataclasses import fields, is_dataclass
from hashlib import sha256

from ..errors import Unsupported
from ..ir.layout import InputLayout
from ..ir.program import Program, Region
from ..kernels.cost import Poly
from .objectives import selection
from .operators import _encode, _json, _library_version

_PLAN_VERSION = 3


def program_fingerprint(program: Program, *, layout: InputLayout | None = None) -> str:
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

    signature = [
        [declare(v) for v in program.inputs],
        instructions(program.body),
        [
            [output(r.value), ids[r.status], [[name, ids[v]] for name, v in r.diagnostics]]
            for r in program.results
        ],
    ]
    if program.independent is not None:
        signature.append(_program_signature(program.independent))
    return signature


def plan_reference(plan) -> tuple[str, str]:
    """Return display metadata even when an opaque plan cannot be exported."""
    try:
        summary = plan_summary(plan)
    except Unsupported:
        return _library_version(), "unavailable"
    return summary["library_version"], summary["fingerprint"]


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
