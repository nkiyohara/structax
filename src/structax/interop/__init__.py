"""Optional connections to external libraries and tools.

Each submodule is imported on first access, and only it needs its library:

- `structax.interop.jax`: flat coordinates and linear maps for JAX PyTrees.
- `structax.interop.flax`, `structax.interop.equinox` and `structax.interop.torch`:
  model parameters as flat coordinates, and models as linear operators.
- `structax.interop.lineax`: Lineax operators in and out.
- `structax.interop.scipy`: SciPy sparse arrays and ``LinearOperator`` bridges.
- `structax.interop.lean`: Lean 4 theorem references and goals for plan steps.

Core Structax never imports from here.
"""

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


__all__ = ["equinox", "flax", "jax", "lean", "lineax", "scipy", "torch"]
