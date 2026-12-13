"""Canonical, value-free selection records for summaries and executable checkpoints."""

from fractions import Fraction

from ..ir.layout import input_slots
from ..kernels.cost import JointCost, Work
from ..planner.assemble import exceeds_work_limits
from ..planner.differential import differentiable
from ..planner.differentiate import (
    FORWARD,
    ArgumentPath,
    Dependencies,
    Objective,
    Origin,
    slot_objective,
)
from .operators import _json


def selection(target: Objective) -> dict:
    """Keep external argument labels separate from the effective storage mask."""
    if target.optimize == "forward":
        return {"optimize": "forward"}
    requested = (
        None
        if target.wrt is None
        else [target.names[i] if target.names is not None else i for i in sorted(target.wrt)]
    )
    return {
        "optimize": target.optimize,
        "names": None if target.names is None else list(target.names),
        "wrt": requested,
        "selected": list(target.selected),
        "widened": target.widened,
        "origins": [
            {
                "slot": origin.slot.index,
                "opaque": origin.dependencies.opaque,
                "paths": [[p.index, p.path] for p in sorted(origin.dependencies.paths)],
            }
            for origin in target.origins
        ],
    }


def _parameter_target(slots, record):
    names = tuple(record["names"])
    if len(set(names)) != len(names) or not all(
        isinstance(n, str) and n.isidentifier() for n in names
    ):
        raise ValueError("Invalid objective parameter names")
    requested = record["wrt"]
    if requested is not None and not set(requested).issubset(names):
        raise ValueError("Unknown objective parameter in wrt")
    wrt = None if requested is None else frozenset(names.index(n) for n in requested)
    origins = []
    for slot, data in zip(slots, record["origins"], strict=True):
        paths = set()
        for index, path in data["paths"]:
            if type(index) is not int or not 0 <= index < len(names) or not isinstance(path, str):
                raise ValueError("Invalid objective parameter path")
            paths.add(ArgumentPath(index, path))
        if type(data["opaque"]) is not bool:
            raise ValueError("Invalid objective opacity")
        origins.append(Origin(slot, Dependencies(frozenset(paths), data["opaque"])))
    return Objective("joint", tuple(origins), wrt, names)


def restore_selection(layout, assembled, record, price, tuning) -> Objective:
    """Rebind paths to the actual slots, then validate both requested and effective sets."""
    if record == selection(FORWARD) and price is None:
        return FORWARD
    if not isinstance(price, JointCost) or tuning is not None or record["optimize"] != "joint":
        raise ValueError("Incompatible optimization objective and price")
    slots = tuple(s for s in input_slots(layout) if differentiable(s))
    if record["names"] is None:
        valid = {s.index for s in slots}
        requested = record["wrt"]
        if requested is not None and any(type(i) is not int or i not in valid for i in requested):
            raise ValueError("Invalid objective slot in wrt")
        origins = slot_objective(layout, valid).origins
        target = Objective("joint", origins, None if requested is None else frozenset(requested))
    else:
        target = _parameter_target(slots, record)
    if _json(record) != _json(selection(target)) or (
        not isinstance(price.selected, tuple)
        or any(type(i) is not int for i in price.selected)
        or price.selected != target.selected
        or price.forward != assembled.program.work
        or (bool(price.selected) != isinstance(price.reverse, Work))
        or (not price.selected and price.reverse is not None)
    ):
        raise ValueError("Inconsistent objective, input paths or selected reverse work")
    limits = assembled.graph.limits
    if (limits.cost_model is None) != (price.seconds is None) or (
        price.seconds is not None and (not isinstance(price.seconds, Fraction) or price.seconds < 0)
    ):
        raise ValueError("Inconsistent objective cost model")
    if exceeds_work_limits(limits, price.total):
        raise ValueError("Stored objective exceeds work limits")
    return target
