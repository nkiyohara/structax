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

_NAMESPACES = {
    "equinox": lambda: _import_module(".equinox", __name__),
    "flax": lambda: _import_module(".flax", __name__),
    "jax": lambda: _import_module(".jax", __name__),
    "lean": lambda: _import_module(".lean", __name__),
    "lineax": lambda: _import_module(".lineax", __name__),
    "scipy": lambda: _import_module(".scipy", __name__),
    "torch": lambda: _import_module(".torch", __name__),
}
__all__ = ["equinox", "flax", "jax", "lean", "lineax", "scipy", "torch"]


def __getattr__(name: str):
    if name in _NAMESPACES:
        return _NAMESPACES[name]()
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__():
    return sorted(set(globals()).union(__all__))
