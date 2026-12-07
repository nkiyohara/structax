"""Shared helper callers use public internal names without adding import cycles."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from test_layers import (
    ALLOWED_CROSS_PACKAGE_PRIVATE_IMPORTS,
    ALLOWED_CYCLE_EDGES,
    _runtime_graph_and_private_imports,
    _strongly_connected_components,
)

from structax.implicit import _norm

OWNED_MODULES = frozenset(
    f"structax.{name}"
    for name in (
        "operators.helpers",
        "operators.builders",
        "operators.expressions",
        "queries",
        "tensor_train",
        "tiled",
        "spectral_decompositions",
        "rules.cosine_shifted",
        "rules.factorizations",
        "rules.facts",
        "rules.kron_block",
        "rules.algebra_extra",
        "rules.named",
        "rules.schur",
        "planner.structure",
        "planner.report",
        "sparse_direct.factor",
        "sparse_direct.updates",
        "implicit",
        "interop.torch",
        "interop.lean",
    )
)

# The coordinator deferred this promotion to Batch B2: operators/base.py belongs
# to another lane. Remove this exception when Entrywise becomes public.
DEFERRED_PRIVATE_IMPORTS = frozenset({("structax.tiled", "structax.operators.base", "_Entrywise")})


def test_owned_callers_use_public_internal_helpers():
    _, _, private_imports = _runtime_graph_and_private_imports()
    owned_private = {entry for entry in private_imports if entry[0] in OWNED_MODULES}
    assert not owned_private - DEFERRED_PRIVATE_IMPORTS


def test_no_new_cross_package_private_imports():
    _, _, private_imports = _runtime_graph_and_private_imports()
    assert not private_imports - ALLOWED_CROSS_PACKAGE_PRIVATE_IMPORTS


def test_no_new_cycle_edges():
    modules, edges, _ = _runtime_graph_and_private_imports()
    components = _strongly_connected_components(modules, edges)
    cycle_edges = {
        (source, target)
        for component in components
        for source in component
        for target in edges.get(source, ())
        if target in component
    }
    assert not cycle_edges - ALLOWED_CYCLE_EDGES


@pytest.mark.parametrize("backend", ["jax", "torch"])
@pytest.mark.parametrize(
    ("values", "expected"),
    [
        ([], 0),
        ([0.0, 0.0], 0),
        ([3.0, 4.0], 5),
        ([3j, 4], 5),
        ([3e200, 4e200], 5e200),
        ([3e-200, 4e-200], 5e-200),
    ],
    ids=["empty", "zero", "real", "complex", "large", "small"],
)
def test_implicit_residual_norm_preserves_scaling(backend, values, expected):
    values = np.asarray(values, dtype=np.complex128 if np.iscomplexobj(values) else np.float64)
    if backend == "torch":
        torch = pytest.importorskip("torch")
        actual = _norm(torch.as_tensor(values)).numpy()
    else:
        with jax.enable_x64():
            actual = np.asarray(jax.jit(_norm)(jnp.asarray(values)))
    np.testing.assert_allclose(actual, expected, rtol=1e-14, atol=0)
