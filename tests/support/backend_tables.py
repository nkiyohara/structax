import importlib.util
import inspect

import numpy as np

import structax as stx
from structax.api import default_rules
from structax.backends import by_name, use_backend
from structax.ir.trace import Builder


def assert_predicates_preserve_backend_tables():
    """Exercise every predicate, including predicates given nonmatching structures."""
    names = ("numpy", "jax", "torch") if importlib.util.find_spec("torch") else ("numpy", "jax")
    backends = [by_name(name) for name in names]
    with use_backend("numpy"):
        diagonal = stx.diag(np.array([2.0, 3.0, 4.0]))
        toeplitz = stx.toeplitz(np.array([3.0, 0.2, 0.1]), stx.positive_definite)
        cauchy = stx.structures.cauchy_like(
            np.arange(3, dtype=float),
            np.arange(3, dtype=float) + 4,
            np.ones((3, 1)),
            np.ones((3, 1)),
        )
        structures = (diagonal, toeplitz, cauchy, stx.inv(cauchy), stx.inv(toeplitz))
        samples = (*structures, *(stx.solve(op, np.ones(3)) for op in structures))
        before = [dict(backend.kernels) for backend in backends]
        evaluated = set()
        for rule in default_rules.rules:
            if rule.where is None:
                continue
            parameters = inspect.signature(rule.where).parameters
            for sample in samples:
                args = {
                    name: (
                        np.ones(3)
                        if name in ("vector", "b", "rhs")
                        else 0
                        if name == "offset"
                        else ()
                        if name in ("forms", "choices")
                        else sample
                    )
                    for name, parameter in parameters.items()
                    if parameter.kind
                    not in (inspect.Parameter.VAR_POSITIONAL, inspect.Parameter.VAR_KEYWORD)
                }
                try:
                    with Builder():
                        rule.where(**args)
                except (AttributeError, TypeError, ValueError, LookupError, stx.Unsupported):
                    # Predicates normally receive only their declared operator/query types.
                    pass
                finally:
                    evaluated.add(rule.name)
                    assert [dict(backend.kernels) for backend in backends] == before, rule.name
        assert evaluated == {rule.name for rule in default_rules.rules if rule.where is not None}
