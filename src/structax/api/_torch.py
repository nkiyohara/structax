"""Run Python planner operations eagerly at Dynamo graph boundaries."""

from torch.compiler import disable


@disable
def plan_outside_dynamo(make_runner, *args):
    return make_runner(*args)
