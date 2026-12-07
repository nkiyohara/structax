"""Temporary compatibility redirect for the former algebra rule collection."""


def __getattr__(name):
    from . import kronecker_exponential, lowrank_complement, periodic_circulant, unitary_algebra

    modules = (unitary_algebra, kronecker_exponential, periodic_circulant, lowrank_complement)
    if name == "rules":
        return sum((module.rules for module in modules), ())
    for module in modules:
        if hasattr(module, name):
            return getattr(module, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
