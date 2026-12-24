"""Dependencies of builder outputs on distinct array arguments, scoped to one call."""

from collections.abc import Iterable
from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class Sources:
    """An empty known set is a constant for differentiation. Opacity preserves any known edges."""

    indices: frozenset[int] = frozenset()
    opaque: bool = False


UNKNOWN = Sources(opaque=True)


def parameters(inputs):
    return {id(x): Sources(frozenset((i,))) for i, x in enumerate(inputs)}


def combine(groups: Iterable[Sources]) -> Sources:
    indices: set[int] = set()
    opaque = False
    for group in groups:
        indices.update(group.indices)
        opaque |= group.opaque
    return Sources(frozenset(indices), opaque)


def direct_inputs(build, inputs):
    """Only direct forwarding is known for an opaque builder."""
    template, outputs = build(*inputs)
    sources = parameters(inputs)
    return template, outputs, tuple(sources.get(id(x), UNKNOWN) for x in outputs)
