"""Batch scaling for shared API reports."""

from math import prod

from ..kernels.cost import Cost, Work


def _batch_work(work, count, *, sequential=False):
    return Work(
        work.flops * count,
        work.memory * count,
        work.depth * (count if sequential else int(count != 0)),
        tuple((name, amount * count) for name, amount in work.kernel_flops),
    )


def _batch_cost(cost, shape, backend):
    def scale(work):
        return _batch_work(work, prod(shape), sequential=backend == "numpy")

    return Cost(
        scale(cost.factor),
        {name: scale(work) for name, work in cost.queries.items()},
        scale(cost.checks),
        cost.sizes,
    )
