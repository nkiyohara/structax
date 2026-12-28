"""Batch scaling for shared API reports."""

from dataclasses import replace
from math import prod

from ..backends import by_name
from ..kernels.cost import Work
from ..planner.report import CostStages


def _batch_work(work, count, *, sequential=False):
    return Work(
        work.flops * count,
        work.stored_entries * count,
        work.depth * (count if sequential else int(count != 0)),
        tuple((name, amount * count) for name, amount in work.kernel_flops),
    )


def _batch_cost(cost: CostStages, shape, backend) -> CostStages:
    """Scale per-lane work before rendering the cost table."""

    def scale(work):
        return _batch_work(work, prod(shape), sequential=not by_name(backend).supports_implicit_ad)

    joint = cost.joint
    if joint is not None:
        joint = replace(
            joint,
            forward=scale(joint.forward),
            reverse=scale(joint.reverse) if joint.reverse is not None else None,
            seconds=None if joint.seconds is None else joint.seconds * prod(shape),
        )
    return replace(
        cost,
        joint=joint,
        factor=scale(cost.factor),
        queries=tuple(
            replace(stage, work=scale(stage.work)) if stage.per_lane else stage
            for stage in cost.queries
        ),
        checks=scale(cost.checks),
    )
