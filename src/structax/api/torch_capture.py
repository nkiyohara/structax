"""PyTorch graph boundaries for structural planning and numerical execution.

Dynamo cannot build queries: it has no rule for `K @ x` on an operator, and an
operator's static structure cannot enter its graph. A compute function's builder
therefore runs under `nonstrict_trace`, where AOT traces only its tensor
operations and planning stays ordinary Python. Dynamo is shown instead what the
builder can read: its arguments and receiver, its closure, the globals it names
and its defaults. Dynamo guards each of those reads, so a changed value compiles
again, and makes each tensor among them an input of the graph.

Dynamo follows tensors, numbers, strings and `None`; lists, tuples and
dictionaries; dataclasses, namespaces and modules; and the attributes of an
argument, receiver or captured object itself. Any other object is taken as it
is: replacing it compiles again, and changing it in place does not.
"""

from contextvars import ContextVar, Token
from copy import copy
from dataclasses import dataclass, is_dataclass
from dis import get_instructions
from enum import Enum
from inspect import isroutine
from sys import stdlib_module_names
from types import CodeType, FunctionType, ModuleType, SimpleNamespace

from torch import Tensor
from torch.compiler import assume_constant_result, disable, is_compiling
from torch.nn import Module
from torch.utils._pytree import tree_flatten

from ..backends import by_name
from ..backends.torch import nonstrict, numpy_dtype, own_code
from ..ir.layout import input_slots
from ..planner.structure import bind_factory
from ..result import values

# Functions of these packages are not followed as helpers of a builder, nor their objects.
_LIBRARIES = frozenset({"structax", "torch", "numpy", *stdlib_module_names})
# What Dynamo can pass into a traced call, alone or as the leaves of a PyTree.
_LEAVES = (Tensor, int, float, complex, str, type(None))
# What PyTorch keeps of a module, which Dynamo passes with the module.
_MODULE_STATE = frozenset(vars(Module())) - {"training", "_modules"}
# A copy of one of these is the same object, or no longer the one a builder tests for.
_ATOMIC = (ModuleType, type, Enum)


@dataclass
class _Trial:
    """Dynamo's trial run of a builder, and the error that run raised.

    Dynamo reports any exception of a nonstrict call as an unsupported output
    type. The trial run keeps the error instead, and `_raise_failure` raises it
    where Dynamo reports an exception by its message.
    """

    token: Token | None = None
    error: Exception | None = None


_trial: ContextVar[_Trial | None] = ContextVar("structax_torch_trial", default=None)


@assume_constant_result
def _begin_trial():
    trial = _Trial()
    trial.token = _trial.set(trial)
    return True


@disable
def plan_outside_dynamo(make_runner, *args):
    return make_runner(*args)


def bind_tensors(layout):
    """Prepare the static PyTree matcher used when Dynamo traces a prebuilt plan."""
    slots, tree = tree_flatten(layout.tree)
    count = len(input_slots(layout))

    def bind(queries):
        arrays = [None] * count
        for slot, value in zip(slots, tree.flatten_up_to(queries), strict=True):
            if not isinstance(value, Tensor) or tuple(value.shape) != slot.shape:
                raise ValueError("The query structure differs from this plan")
            dtype = numpy_dtype(value.dtype)
            if not (dtype.kind in "iu" if slot.dtype == "key" else dtype == slot.dtype):
                raise ValueError("The query dtype differs from this plan")
            previous = arrays[slot.index]
            if previous is not None and previous is not value:
                raise ValueError("This plan shares an input array at two query paths")
            arrays[slot.index] = value
        return tuple(arrays)

    return bind


def trace_flat_call(function):
    """Keep static SSA bookkeeping outside Dynamo while AOT traces tensor operations."""
    traced = nonstrict(function)

    def call(*arrays):
        return traced(*arrays)

    return own_code(call)


def _graphable(value):
    return all(isinstance(leaf, _LEAVES) for leaf in tree_flatten(value)[0])


def _names(code):
    # co_names includes attributes. For a module-level function named solve,
    # stx.solve would spuriously capture the compiler wrapper of the function.
    names = dict.fromkeys(
        ins.argval
        for ins in get_instructions(code)
        if ins.opname in {"LOAD_GLOBAL", "LOAD_NAME", "LOAD_FROM_DICT_OR_GLOBALS"}
    )
    for constant in code.co_consts:
        if isinstance(constant, CodeType):
            names |= _names(constant)
    return names


@dataclass(frozen=True)
class _Captures:
    """What a function reads from outside its arguments, and its helpers likewise."""

    function: FunctionType
    slots: tuple
    helpers: tuple

    def _get(self, kind, key):
        fn = self.function
        if kind == "cell":
            return fn.__closure__[key].cell_contents
        if kind == "global":
            return fn.__globals__[key]
        return fn.__defaults__[key] if kind == "default" else fn.__kwdefaults__[key]

    def read(self, computed):
        """Read every capture where Dynamo traces, which guards it."""
        handed = [_hand(computed, self._get(*slot)) for slot in self.slots]
        return handed, tuple(helper.read(computed) for _, _, helper in self.helpers)

    def bind(self, objects, state):
        """The function, reading the traced values in place of the ones it captured."""
        handed, nested = state
        fn = self.function
        defaults, keywords = list(fn.__defaults__ or ()), dict(fn.__kwdefaults__ or {})
        bindings = []
        for (kind, key), value in zip(self.slots, handed, strict=True):
            value = _received(objects, *value)
            if kind == "default":
                defaults[key] = value
            elif kind == "keyword":
                keywords[key] = value
            else:
                bindings.append((kind, key, value))
        for (kind, key, helper), inner in zip(self.helpers, nested, strict=True):
            bindings.append((kind, key, helper.bind(objects, inner)))
        if fn.__defaults__:
            bindings.append(("defaults", None, tuple(defaults)))
        if fn.__kwdefaults__:
            bindings.append(("keywords", None, keywords))
        return bind_factory(fn, bindings) if bindings else fn


def _captures(fn, seen=()):
    found = []
    for index, cell in enumerate(fn.__closure__ or ()):
        try:
            found.append(("cell", index, cell.cell_contents))
        except ValueError:  # Assigned after the function was defined.
            continue
    scope = fn.__globals__
    found.extend(("global", name, scope[name]) for name in _names(fn.__code__) if name in scope)
    found.extend(("default", i, value) for i, value in enumerate(fn.__defaults__ or ()))
    found.extend(("keyword", name, value) for name, value in (fn.__kwdefaults__ or {}).items())
    slots, helpers = [], []
    for kind, key, value in found:
        if isinstance(value, FunctionType):
            library = (value.__module__ or "").partition(".")[0] in _LIBRARIES
            if not library and value not in seen and kind in ("cell", "global"):
                helpers.append((kind, key, _captures(value, (*seen, fn))))
        elif not (isinstance(value, (ModuleType, type)) or isroutine(value)):
            slots.append((kind, key))
    return _Captures(fn, tuple(slots), tuple(helpers))


@assume_constant_result
def prepare_compute(computed):
    """Prepare the traced boundary of a compute function, once per set of captures."""
    by_name("torch")
    captures = _captures(computed.build_queries)
    if getattr(computed, "_torch_trace", (None,))[0] == captures:
        return True
    # The objects a trace names stay alive for as long as its graph may run.
    objects = {}

    def evaluate(args, kwargs, state):
        try:
            build = captures.bind(objects, state)
            args = tuple(_received(objects, *arg) for arg in args)
            kwargs = {name: _received(objects, *arg) for name, arg in kwargs.items()}
            return values(
                computed._query_results(build(*args, **kwargs)),
                errors=computed._values_errors,
            )
        except Exception as error:
            # A compiled graph that calls this function, and AOT, raise as usual.
            trial = _trial.get()
            if trial is None or not is_compiling():
                raise
            trial.error = error
            return None

    evaluate.__name__ = getattr(computed, "__name__", "compute")
    object.__setattr__(computed, "_torch_trace", (captures, nonstrict(evaluate), objects))
    return True


@assume_constant_result
def _raise_failure():
    trial = _trial.get()
    if trial is None or trial.token is None:
        raise RuntimeError("No active Torch capture")
    _trial.reset(trial.token)
    if trial.error is not None:
        raise trial.error
    return True


@assume_constant_result
def _remember(computed, value):
    computed._torch_trace[2][id(value)] = value
    return id(value)


@assume_constant_result
def _followed(value, nested):
    """Whether Dynamo reads an object's attributes, or only which object it is."""
    if isinstance(value, _ATOMIC) or isroutine(value) or not hasattr(value, "__dict__"):
        return False
    if isinstance(value, (Module, SimpleNamespace)):
        return True
    if type(value).__module__.partition(".")[0] in _LIBRARIES:
        return False
    return not nested or is_dataclass(value)


def _hand(computed, value, path=()):
    """A value as Dynamo can pass it, beside what a builder may read through it."""
    module = isinstance(value, Module)
    if not module and _graphable(value):
        return "value", value, None
    if type(value) in (list, tuple):
        kind = "list" if type(value) is list else "tuple"
        return kind, None, [_hand(computed, item, path) for item in value]
    if type(value) is dict:
        items = {name: _hand(computed, item, path) for name, item in value.items()}
        return "dict", None, items
    # Arithmetic gives the key no source: Dynamo cannot guard a value it assumed.
    key = value if module else _remember(computed, value) + 0
    if any(value is seen for seen in path) or not _followed(value, bool(path)):
        # Nothing of the object is visible to guard except which object it is.
        return "object", key + 0 * id(value), None
    fields = {
        name: _hand(computed, item, (*path, value))
        for name, item in vars(value).items()
        if not (module and name in _MODULE_STATE)
    }
    # Dynamo passes a module's parameters and buffers itself.
    return "module" if module else "object", key, fields


def _received(objects, kind, value, fields):
    """Inside the trace, what a builder reads where `_hand` read a value."""
    if kind == "value":
        return value
    if kind in ("list", "tuple"):
        items = [_received(objects, *item) for item in fields]
        return items if kind == "list" else tuple(items)
    if kind == "dict":
        return {name: _received(objects, *item) for name, item in fields.items()}
    if kind == "object":
        value = objects[value]
    if fields is None:
        return value
    # The builder reads the traced attributes through a shallow copy.
    twin = copy(value)
    vars(twin).update({name: _received(objects, *field) for name, field in fields.items()})
    return twin


def compiled_compute(computed, receiver, args, kwargs):
    """Run a compute function where Dynamo is tracing."""
    prepare_compute(computed)
    captures, evaluate, _ = computed._torch_trace
    if receiver is not None:
        args = (receiver, *args)
    handed = (
        tuple(_hand(computed, arg) for arg in args),
        {name: _hand(computed, arg) for name, arg in kwargs.items()},
    )
    state = captures.read(computed)
    _begin_trial()
    try:
        return evaluate(*handed, state)
    finally:
        _raise_failure()
