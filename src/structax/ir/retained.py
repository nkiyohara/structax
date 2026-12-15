"""Rule-owned approximate inverses with factor slots local to one call."""

from collections.abc import Callable
from dataclasses import dataclass

from .trace import hold


@dataclass(frozen=True)
class RetainedInverse:
    """Share a linear apply routine and its fixed operands across AD stages.

    Only named SSA values cross the boundary. The provider owns the routine
    and invokes it with either freshly computed or retained factors.
    """

    apply: Callable
    names: tuple[str, ...]

    @property
    def slots(self):
        return tuple(f"inverse.{name}" for name in self.names)

    def retain(self, *factors):
        for name, value in zip(self.slots, factors, strict=True):
            hold(name, value)
        return self.bind(dict(zip(self.slots, factors, strict=True)))

    def bind(self, held):
        factors = tuple(held[name] for name in self.slots)
        return lambda rhs: self.apply(*factors, rhs)


def inverse_positions(group):
    """Return the factor registers retained by a root and its delegates."""
    return {
        position
        for _, indices in group.values()
        for name, position in indices.items()
        if name.startswith("inverse.")
    }
