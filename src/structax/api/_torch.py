"""Run Python planner operations eagerly at Dynamo graph boundaries."""

from torch.compiler import disable


@disable
def select_plan(compile_plan, *args):
    return compile_plan(*args)
