"""Shape and incidence certificates. No contraction order or numerical kernels."""

from contextvars import ContextVar
from dataclasses import dataclass, field

from ..algebra.space import TensorSpace
from ..algebra.topology import connectivity
from ..errors import SearchBudgetExceeded
from ..operators import same
from ..properties import isometric


@dataclass
class Meter:
    remaining: int
    incidence: dict = field(default_factory=dict, repr=False)
    layouts: dict = field(default_factory=dict, repr=False)

    def charge(self, work):
        if work > self.remaining:
            raise SearchBudgetExceeded(
                "plan",
                "tensor incidence",
                ("incidence budget exhausted",),
                ("increase Limits.search_budget",),
            )
        self.remaining -= work


active_meter: ContextVar[Meter | None] = ContextVar("incidence_meter", default=None)


def _charge(a, meter):
    if meter is None:
        return
    # Incidence depends on ordered ports and axes only. Replacing numerical
    # operands or weights can share connectivity, never value-dependent facts.
    key = (
        tuple(n.ports for n in a.nodes),
        tuple(w.axis for w in a.wires),
        a.output_ports,
        a.input_ports,
    )
    if key not in meter.incidence:
        work = len(a.wires) + sum(len(n.ports) + 1 for n in a.nodes)
        meter.charge(work)
        meter.incidence[key] = work
    else:
        meter.charge(1)
    return key


@dataclass(frozen=True)
class Components:
    components: tuple
    bonds: tuple


@dataclass(frozen=True)
class Cut:
    wires: tuple
    left: tuple
    right: tuple
    space: TensorSpace


@dataclass(frozen=True)
class IsometricBoundary:
    left: object
    middle: tuple
    right: object


@dataclass(frozen=True)
class Star:
    factor: object
    layout: object


@dataclass(frozen=True)
class TuckerModes:
    core: object
    rows: tuple
    columns: tuple


def components(a, *, meter=None):
    meter = meter or active_meter.get()
    key = _charge(a, meter)
    if meter is not None:
        if key in meter.layouts:
            return meter.layouts[key]
        internal = len(a.wires) - len(set(a.output_ports + a.input_ports))
        meter.charge(meter.incidence[key] * internal)
    layout = connectivity(a)
    result = Components(layout.components, layout.bonds)
    if meter is not None:
        meter.layouts[key] = result
    return result


def separating_bonds(a, *, meter=None):
    if len(a.nodes) < 2 or not a.output_ports or not a.input_ports or min(a.shape) < 2:
        return
    layout = components(a, meter=meter)
    if len(layout.components) != 1:
        return
    rows, cols = set(a.output_ports), set(a.input_ports)
    bound = min(a.shape)
    for bond in layout.bonds:
        if bond.space.size >= bound:
            continue
        for left, right in (bond.sides, bond.sides[::-1]):
            if rows.issubset(w for i in left for w in a.nodes[i].ports) and cols.issubset(
                w for i in right for w in a.nodes[i].ports
            ):
                yield Cut(bond.wires, left, right, bond.space)
                break


def enclosed_centers(a, *, meter=None):
    """Return interior node positions in their original occurrence order."""
    _charge(a, meter or active_meter.get())
    exterior = set(a.output_ports + a.input_ports)
    return tuple(i for i, n in enumerate(a.nodes) if not exterior.intersection(n.ports))


def isometric_boundary(a, *, meter=None):
    if len(a.nodes) < 2 or not a.output_ports or not a.input_ports:
        return None
    _charge(a, meter or active_meter.get())
    outer = a.output_ports + a.input_ports
    exterior = set(outer)
    if (
        a._coefficients
        or not a.output_ports
        or not a.input_ports
        or len(exterior) != len(outer)
        or any(a.wires[w].weight is not None for w in exterior)
    ):
        return
    left = [node for node in a.nodes if node.output_ports == a.output_ports]
    right = [node for node in a.nodes if node.output_ports == a.input_ports]
    if len(left) != 1 or len(right) != 1:
        return
    (left,), (right,) = left, right
    if (
        left.signature != right.signature
        or left.conjugated == right.conjugated
        or not same(left.value, right.value)
        or isometric not in left.known_properties | right.known_properties
        or any(
            exterior.intersection(node.input_ports)
            or len(set(node.input_ports)) != len(node.input_ports)
            for node in (left, right)
        )
    ):
        return
    middle = tuple(node for node in a.nodes if node is not left and node is not right)
    if any(exterior.intersection(node.ports) for node in middle):
        return
    return IsometricBoundary(left, middle, right)


def star_gram(a, *, meter=None):
    if not a.nodes or len(a.nodes) % 2 or a.inputs != a.outputs:
        return None
    _charge(a, meter or active_meter.get())
    factor = a.gram_factor()
    if factor is not None and (layout := factor.star_incidence()) is not None:
        return Star(factor, layout)


def tucker_modes(a, *, meter=None):
    if not a.nodes or a.coefficient != 1:
        return None
    _charge(a, meter or active_meter.get())
    if (layout := a.tucker_modes) is not None:
        return TuckerModes(*layout)
