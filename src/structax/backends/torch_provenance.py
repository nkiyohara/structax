"""Observe native tensor operations while the query builder runs."""

from numbers import Number
from weakref import WeakValueDictionary

import numpy as np
import torch
from torch.overrides import TorchFunctionMode
from torch.utils._pytree import tree_leaves

from .provenance import UNKNOWN, combine, parameters


class _Dataflow(TorchFunctionMode):
    def __init__(self, inputs):
        super().__init__()
        self.sources = parameters(inputs)
        # Check identity without retaining the builder's temporary tensors.
        self.values = WeakValueDictionary({id(x): x for x in inputs})
        self.host_value = False

    def read(self, value):
        key = id(value)
        return self.sources[key] if self.values.get(key) is value else UNKNOWN

    def __torch_function__(self, func, types, args=(), kwargs=None):
        kwargs = {} if kwargs is None else kwargs
        result = func(*args, **kwargs)
        outputs = [x for x in tree_leaves(result) if isinstance(x, torch.Tensor)]
        if not outputs:
            # Host values can drive Python control flow, even a choice between
            # two directly forwarded arrays. There are no further edges to see.
            if isinstance(result, (Number, np.ndarray)) or func is torch.Tensor.tolist:
                self.host_value = True
            return result

        inputs = [x for x in tree_leaves((args, kwargs)) if isinstance(x, torch.Tensor)]
        deps = combine(self.read(x) for x in inputs) if inputs else UNKNOWN
        for value in outputs:
            key = id(value)
            previous = (self.sources[key],) if self.values.get(key) is value else ()
            self.values[key] = value
            self.sources[key] = combine((*previous, deps))
        return result


def trace_inputs(build, inputs):
    with _Dataflow(inputs) as trace:
        template, outputs = build(*inputs)
    deps = tuple(trace.read(x) for x in outputs)
    if trace.host_value:
        deps = tuple(combine((source, UNKNOWN)) for source in deps)
    return template, outputs, deps
