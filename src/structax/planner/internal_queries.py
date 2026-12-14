"""Queries introduced by planning and verification."""

from dataclasses import dataclass

from ..backends import register_kinds
from ..fields import static
from ..methods import CG
from ..operators import Array
from ..queries import Apply, Query, TensorEntries, working_precision


@dataclass(frozen=True, repr=False, kw_only=True)
class ShiftedSolveBatch(Query):
    vector: Array
    shifts: tuple[float, ...] = static()
    methods: tuple[CG, ...] = static()

    def output_spec(self, properties):
        n, count = self.operator.shape[0], len(self.shifts)
        return (
            ((n, count), working_precision(self.operator, self.vector)),
            ((count,), "index"),
            ((count,), bool),
        )


class JointQuery(Query):
    """Answers computed together by a fusion rule."""


class ResidualAction(Apply):
    """The original coefficient action used to check a solve."""


class RightHandSideEntries(TensorEntries):
    """Read an operator-valued RHS in its declared coordinates.

    Its final tensor is RHS data. Contractions still obey the formation limit
    for their intermediates.
    """


register_kinds()
