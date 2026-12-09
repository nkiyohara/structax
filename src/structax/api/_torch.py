"""PyTorch graph boundaries for structural planning and numerical execution."""

from dataclasses import dataclass
from dis import get_instructions
from inspect import isroutine
from types import FunctionType, ModuleType, SimpleNamespace

from torch.compiler import assume_constant_result, disable, nonstrict_trace

from ..backends import by_name
from ..errors import Unsupported
from ..planner.structure import bind_factory
from ..result import values


@disable
def plan_outside_dynamo(make_runner, *args):
    return make_runner(*args)


def trace_flat_call(function):
    """Keep static SSA bookkeeping outside Dynamo while AOT traces tensor operations."""
    traced = nonstrict_trace(function)

    def call(*arrays):
        return traced(*arrays)

    return call


@dataclass(frozen=True)
class _Builder:
    function: FunctionType
    data: tuple
    helpers: tuple

    def read(self):
        fn = self.function

        def get(kind, key):
            return fn.__closure__[key].cell_contents if kind == "cell" else fn.__globals__[key]

        nested = []
        for kind, key, helper in self.helpers:
            if get(kind, key) is not helper.function:
                raise Unsupported(f"Compiled builder helper {helper.function.__name__} changed")
            nested.append(helper.read())
        return (
            tuple(get(kind, key) for kind, key in self.data),
            tuple(nested),
            fn.__defaults__,
            fn.__kwdefaults__,
        )

    def bind(self, values):
        data, nested, defaults, keywords = values
        bindings = [(kind, key, v) for (kind, key), v in zip(self.data, data, strict=True)]
        bindings.extend(
            (kind, key, h.bind(v)) for (kind, key, h), v in zip(self.helpers, nested, strict=True)
        )
        bindings.extend((("defaults", None, defaults), ("keywords", None, keywords)))
        return bind_factory(self.function, bindings)


def _builder(fn, active=()):
    if not isinstance(fn, FunctionType) or fn in active:
        raise Unsupported(f"Cannot trace compute helper {getattr(fn, '__qualname__', fn)}")
    cells = (("cell", i, c.cell_contents) for i, c in enumerate(fn.__closure__ or ()))
    names = (("global", k, fn.__globals__[k]) for k in fn.__code__.co_names if k in fn.__globals__)
    data, helpers = [], []
    for kind, key, value in (*cells, *names):
        if isinstance(value, (ModuleType, type)) or isroutine(value):
            module = (
                value.__name__
                if isinstance(value, ModuleType)
                else getattr(value, "__module__", "")
            )
            if (module or "").partition(".")[0] not in {
                "structax",
                "torch",
                "math",
                "numpy",
                "builtins",
            }:
                helpers.append((kind, key, _builder(value, (*active, fn))))
        else:
            data.append((kind, key))
    return _Builder(fn, tuple(data), tuple(helpers))


@assume_constant_result
def prepare_compute(computed):
    """Prepare a flat tensor boundary, exposing builder and helper captures as inputs."""
    if hasattr(computed, "_torch_trace"):
        return True
    by_name("torch")
    fn = computed.build_queries
    builder = _builder(fn)
    # Dynamo guards each attribute read on the receiver outside nonstrict_trace.
    # Pass ordinary tensor fields (including nn.Module parameters) into the trace.
    instructions = tuple(get_instructions(fn))
    receiver = fn.__code__.co_varnames[0] if fn.__code__.co_argcount else None
    attrs = tuple(
        dict.fromkeys(
            b.argval
            for a, b in zip(instructions, instructions[1:])
            if a.opname.startswith("LOAD_FAST") and a.argval == receiver and b.opname == "LOAD_ATTR"
        )
    )

    @nonstrict_trace
    def evaluate(args, kwargs, captures, fields):
        if fields is not None:
            args = (SimpleNamespace(**dict(zip(attrs, fields, strict=True))), *args)
        query = builder.bind(captures)(*args, **kwargs)
        return values(computed._query_results(query), errors=computed.errors)

    object.__setattr__(computed, "_torch_trace", (builder, attrs, evaluate))
    return True


def compiled_compute(computed, args, kwargs, instance=None):
    builder, attrs, evaluate = computed._torch_trace
    fields = None if instance is None else tuple(getattr(instance, name) for name in attrs)
    return evaluate(args, kwargs, builder.read(), fields)
