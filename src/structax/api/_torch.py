"""PyTorch graph boundaries for structural planning and numerical execution."""

from inspect import isroutine
from types import FunctionType, ModuleType

from torch.compiler import assume_constant_result, disable, nonstrict_trace

from ..backends import by_name
from ..planner.structure import bind_factory
from ..result import values


@disable
def plan_outside_dynamo(make_runner, *args):
    return make_runner(*args)


def _captures(bindings):
    """Lift data into explicit trace inputs; keep only library code in the closure."""
    data, code = [], []
    for key, value in bindings:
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
                # Dynamo can guard reads made inside arbitrary user helpers.
                return None
            code.append((key, value))
        else:
            data.append(key)
    return tuple(data), tuple(code)


@assume_constant_result
def prepare_compute(computed):
    """Prepare one tensor trace per builder, including builders defined before importing torch."""
    if hasattr(computed, "_torch_trace"):
        return True
    function = computed.build_queries
    if not isinstance(function, FunctionType):
        return False
    cells = _captures((i, c.cell_contents) for i, c in enumerate(function.__closure__ or ()))
    names = _captures(
        (k, function.__globals__[k])
        for k in function.__code__.co_names
        if k in function.__globals__
    )
    if cells is None or names is None:
        return False

    # Register Structax operand pytrees before Dynamo flattens the arguments.
    by_name("torch")

    @nonstrict_trace
    def evaluate(args, kwargs, captured, globals_, defaults, keywords):
        bindings = [("cell", i, value) for i, value in zip(cells[0], captured, strict=True)]
        bindings.extend(
            ("global", name, value) for name, value in zip(names[0], globals_, strict=True)
        )
        bindings.extend((("defaults", None, defaults), ("keywords", None, keywords)))
        query = bind_factory(function, bindings)(*args, **kwargs)
        checked = computed._query_results(query)
        return values(checked, errors=computed.errors)

    object.__setattr__(computed, "_torch_trace", (cells, names, evaluate))
    return True


def compiled_compute(computed, args, kwargs):
    function = computed.build_queries
    cells, names, evaluate = computed._torch_trace
    closure, namespace = function.__closure__, function.__globals__
    if any(closure[i].cell_contents is not v for i, v in cells[1]) or any(
        namespace.get(k) is not v for k, v in names[1]
    ):
        return values(computed.results(*args, **kwargs), errors=computed.errors)
    captured = tuple(closure[i].cell_contents for i in cells[0])
    globals_ = tuple(namespace[k] for k in names[0])
    return evaluate(
        args, kwargs, captured, globals_, function.__defaults__, function.__kwdefaults__
    )
