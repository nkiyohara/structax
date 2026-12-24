"""Observe native tensor operations while the query builder runs."""

from numbers import Number
from weakref import WeakValueDictionary

import numpy as np

from .provenance import UNKNOWN, Sources, combine, parameters


class _Dataflow:
    def __init__(self, inputs):
        self.sources = parameters(inputs)
        # Check identity without retaining the builder's temporary tensors.
        self.values = WeakValueDictionary({id(x): x for x in inputs})
        self.host_value = False

    def read(self, value):
        key = id(value)
        return self.sources[key] if self.values.get(key) is value else UNKNOWN

    def record(self, inputs, outputs, *, stopped=False):
        if stopped:
            deps = Sources()
        else:
            deps = combine(self.read(x) for x in inputs) if inputs else UNKNOWN
        for value in outputs:
            key = id(value)
            previous = (self.sources[key],) if self.values.get(key) is value else ()
            self.values[key] = value
            self.sources[key] = combine((*previous, deps))


def trace_inputs(build, inputs):
    """Load the optional framework only for an active PyTorch builder."""
    from torch import Tensor, detach
    from torch.overrides import TorchFunctionMode
    from torch.utils._pytree import tree_leaves

    trace = _Dataflow(inputs)

    def tensors(tree):
        return [x for x in tree_leaves(tree) if isinstance(x, Tensor)]

    class Observe(TorchFunctionMode):
        def __torch_function__(self, func, types, args=(), kwargs=None):
            kwargs = {} if kwargs is None else kwargs
            result = func(*args, **kwargs)
            if outputs := tensors(result):
                # Only an explicit detach is a promise. A tensor without requires_grad
                # may still receive a tangent, or a gradient on a later call.
                stopped = func is Tensor.detach or func is detach
                trace.record(tensors((args, kwargs)), outputs, stopped=stopped)
            elif isinstance(result, (Number, np.ndarray)) or func is Tensor.tolist:
                # Host values can select even a directly forwarded array.
                trace.host_value = True
            return result

    with Observe():
        template, outputs = build(*inputs)
    deps = tuple(trace.read(x) for x in outputs)
    if trace.host_value:
        deps = tuple(combine((source, UNKNOWN)) for source in deps)
    return template, outputs, deps
