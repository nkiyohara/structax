"""Compatibility facade for structural query rules.

Structure providers import lightweight helpers while registering their own forms.
Load the consuming rules on demand, after those providers have initialized, to
avoid a dependency cycle through the form definitions.
"""

from importlib import import_module

from .closure_parts import (
    _checked_reciprocal as _checked_reciprocal,
)
from .closure_parts import (
    determinant_of_part as determinant_of_part,
)
from .forwarding import as_original as as_original

# Compatibility until block_banded adopts the public helper.
_determinant_of_part = determinant_of_part

_RULE_MODULES = (
    "closure_apply",
    "closure_det",
    "closure_diag",
    "closure_forms",
    "closure_sample",
    "closure_updates",
)
_HELPERS = {
    "ResidualAction": "closure_apply",
    "original_action": "closure_apply",
    "diagonal_block_parts": "closure_diag",
}
pending = ()


def __getattr__(name):
    if name in _HELPERS:
        value = getattr(import_module(f".{_HELPERS[name]}", __package__), name)
    elif name == "rules" or not name.startswith("_"):
        registry = globals().get("rules")
        if registry is None:
            registry = tuple(
                rule
                for module in _RULE_MODULES
                for rule in import_module(f".{module}", __package__).rules
            )
            globals()["rules"] = registry
        if name == "rules":
            return registry
        value = next((rule for rule in registry if rule.name == name), None)
        if value is None:
            raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    else:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    globals()[name] = value
    return value
