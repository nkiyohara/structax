"""Optional connections to external libraries and tools. Core Structax never imports from here."""

from importlib import import_module as _import_module

_MODULES = frozenset({"jax", "torch", "equinox", "flax", "lineax", "scipy", "lean"})


def __getattr__(name: str):
    if name in _MODULES:
        module = _import_module(f"{__name__}.{name}")
        globals()[name] = module
        return module
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__():
    return sorted(set(globals()) | _MODULES)
