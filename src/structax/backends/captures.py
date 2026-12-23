"""Find values a callback reads without receiving them as arguments."""

from dataclasses import is_dataclass
from dis import get_instructions
from functools import partial
from inspect import getattr_static
from sys import stdlib_module_names
from types import (
    BuiltinMethodType,
    CodeType,
    FunctionType,
    MemberDescriptorType,
    MethodType,
    MethodWrapperType,
    ModuleType,
)
from typing import Any

from .base import is_torch_array

# Packages whose functions and objects hold no state of the user's own.
LIBRARIES = frozenset({"structax", "torch", "numpy", *stdlib_module_names})


def package(value) -> str:
    """The top-level package that defines a function or class."""
    return (getattr(value, "__module__", None) or "").partition(".")[0]


def in_library(value) -> bool:
    """Whether a function or class is defined by Structax, PyTorch, NumPy or Python."""
    return package(value) in LIBRARIES


def global_names(code: CodeType, scope: dict[str, Any]) -> set[str]:
    """Find global reads, including those in nested functions.

    On Python 3.11 getclosurevars also reports attribute names. In a builder
    called solve, stx.solve would then capture the compiled wrapper itself.
    """
    names = {
        ins.argval
        for ins in get_instructions(code)
        if ins.opname in ("LOAD_GLOBAL", "LOAD_NAME") and ins.argval in scope
    }
    for constant in code.co_consts:
        if isinstance(constant, CodeType):
            names.update(global_names(constant, scope))
    return names


def _function_values(function):
    for cell in function.__closure__ or ():
        try:
            yield cell.cell_contents
        except ValueError:  # A cell that is still empty holds nothing.
            pass
    yield from function.__defaults__ or ()
    yield from (function.__kwdefaults__ or {}).values()


def _state(value):
    """Stored attributes only, in the instance or in slots. Properties never run."""
    yield from getattr(value, "__dict__", {}).values()
    for name in {name for base in type(value).__mro__ for name in vars(base)}:
        descriptor = getattr_static(type(value), name)
        if isinstance(descriptor, MemberDescriptorType):
            try:
                yield descriptor.__get__(value)
            except AttributeError:  # An empty slot holds nothing.
                pass


def captured_arrays(function, *, reachable=False):
    """Yield the arrays in closure cells, default values and partial bindings.

    Tuples, lists, dicts and captured functions are searched. With `reachable`,
    the search also follows the objects behind bound methods and callable
    instances, their stored attributes, and the globals named by functions of
    the callback's own package. It then finds the tensors that the callback can
    read, whether or not it does.
    """
    pending, seen, home = [function], {}, None
    while pending:
        value = pending.pop()
        if id(value) in seen:
            continue
        # Keep temporary bound methods alive while their ids identify them.
        seen[id(value)] = value
        if isinstance(value, (type, ModuleType)):
            continue
        if is_torch_array(value) or (not reachable and hasattr(value, "dtype")):
            # Reading an attribute of an arbitrary object could run its code.
            yield value
        if isinstance(value, (tuple, list)):
            pending.extend(value)
        elif isinstance(value, dict):
            pending.extend(value.values())
        elif isinstance(value, partial):
            pending.extend((value.func, *value.args, *value.keywords.values()))
        elif isinstance(value, MethodType):
            pending.append(value.__func__)
            if reachable:
                pending.append(value.__self__)
        elif isinstance(value, FunctionType):
            pending.extend(_function_values(value))
            if reachable:
                pending.extend(vars(value).values())
                if not in_library(value):
                    home = home or package(value)
                    if package(value) == home:
                        scope = value.__globals__
                        pending.extend(scope[name] for name in global_names(value.__code__, scope))
        elif reachable and isinstance(value, (BuiltinMethodType, MethodWrapperType)):
            pending.append(value.__self__)
        elif reachable and (callable(value) or is_dataclass(value) or not in_library(type(value))):
            pending.extend(_state(value))
