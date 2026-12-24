"""Find values a callback reads without receiving them as arguments."""

from dis import get_instructions
from functools import partial
from sys import stdlib_module_names
from types import (
    CodeType,
    FunctionType,
    MethodType,
)
from typing import Any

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


def captured_arrays(function):
    """Yield the arrays in closure cells, default values and partial bindings.

    Tuples, lists, dicts and captured functions are searched. An object that holds
    arrays in another way is not opened, so an empty result proves nothing.
    """
    pending, seen = [function], {}
    while pending:
        value = pending.pop()
        if id(value) in seen:
            continue
        # Keep temporary objects alive while their ids identify them.
        seen[id(value)] = value
        if hasattr(value, "dtype"):
            yield value
        if isinstance(value, (tuple, list)):
            pending.extend(value)
        elif isinstance(value, dict):
            pending.extend(value.values())
        elif isinstance(value, partial):
            pending.extend((value.func, *value.args, *value.keywords.values()))
        elif isinstance(value, MethodType):
            pending.append(value.__func__)
        elif isinstance(value, FunctionType):
            pending.extend(_function_values(value))
