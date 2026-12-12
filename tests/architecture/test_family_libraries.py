"""Each provider works in the default library and its own declared closure."""

import subprocess
import sys
from importlib import import_module

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import structax as s
from structax.api.defaults import family_library, providers


def example(name):
    v = jnp.arange(1.0, 4.0)
    a = jnp.eye(3)
    i = jnp.arange(3)
    u = s.identity(2)
    provider = import_module("structax.families." + name)
    return {
        "banded": lambda: provider.banded([v], [0]),
        "block": lambda: provider.block_diag(u, u),
        "block_banded": lambda: provider.block_banded((a[None, :, :],), (0,)),
        "chain": lambda: provider.triangle().edges,
        "dense": lambda: provider.dense(a),
        "diagonal": lambda: provider.diag(v),
        "displacement": lambda: provider.cauchy_like(v, -v, 2 * a, a),
        "fourier": lambda: provider.dct(3),
        "hierarchical": lambda: provider.hodlr((a,), ()),
        "kronecker": lambda: provider.kron(s.dense(a * 2), u),
        "low_rank": lambda: provider.low_rank(v[:, None]),
        "lti_state_space": lambda: provider.lti_state_space(s.identity(3), v, v, length=2),
        "orthonormal": lambda: provider.orthonormal(a),
        "permutation": lambda: provider.permutation(i[::-1]),
        "selection": lambda: provider.selection(jnp.array([2, 2]), 3),
        "semiseparable": lambda: provider.semiseparable(v, v[:, None], v[:, None]),
        "sketch": lambda: provider.sparse_sketch((3, 4), key=1),
        "sparse": lambda: provider.sparse(v, i, i, (3, 3)),
        "symplectic": lambda: provider.symplectic_form(2),
        "tensor_network": lambda: provider.cp_unfold((a, a), row_modes=0),
        "tensor_train": lambda: provider.tensor_train((a[None, :, :, None],)),
        "tiled": lambda: provider.convolution(jnp.array([1.0, 2.0, 1.0]), (3,), boundary="reflect"),
        "toeplitz": lambda: provider.toeplitz(v),
        "triangular": lambda: provider.triangular(a),
        "wavelet": lambda: provider.wavelet(4),
    }[name]()


@pytest.mark.parametrize("name", providers)
def test_family_library(name, tmp_path):
    with s.use_backend("jax"):
        op = example(name)
        x = jnp.arange(1.0, op.shape[1] + 1)
        expected = jnp.array([5.0, 8.0, 11.0]) if name == "tiled" else op.matvec(x)
        for lib in (family_library(name), s.default_library):
            path = tmp_path / "operator.npz"
            s.serialization.save_operator(op.H, path, library=lib)
            restored = s.serialization.load_operator(path, library=lib, backend="jax").H
            assert type(restored) is type(op)

            def apply(rhs):
                return s.compute(
                    (2 * restored) @ rhs, library=lib, limits=s.Limits(max_dense_entries=0)
                )

            y, dy = jax.jvp(apply, (x,), (3 * x,))
            np.testing.assert_allclose(y, 2 * expected, atol=1e-10)
            np.testing.assert_allclose(dy, 6 * expected, atol=1e-10)
            # Check the adjoint pairing independently of the forward AD rule.
            cotangent = jnp.arange(1.0, op.shape[0] + 1)
            _, pullback = jax.vjp(apply, x)
            (dx,) = pullback(cotangent)
            np.testing.assert_allclose(
                jnp.vdot(dx, x), jnp.vdot(cotangent, 2 * expected), atol=1e-10
            )


@pytest.mark.parametrize("name", providers)
def test_import_closure_in_clean_interpreter(name):
    subprocess.run(
        [
            sys.executable,
            "-c",
            """
from importlib import import_module
import sys
from structax.families.graph import manifest,closure,family_providers
from structax.rules.library import Library,Provider
from structax.generic import catalog

name=sys.argv[1]
specs=manifest()["families"]
names=closure({n:spec["requires"] for n,spec in specs.items()},name)
allowed={part for n in names for part in specs[n].get("implements",())}
modules=[import_module("structax.families."+n) for n in names]
providers=family_providers(*modules,names=[name])
base=Provider("structax.generic",1,catalog.RULES,catalog.KERNELS,catalog.CODECS)
library=Library.compose(base,*providers.values())
for path in sys.modules:
    if path.startswith("structax.families."):
        assert path.split(".")[2] in (*names,"graph"),path
    if path.startswith("structax.structures."):
        assert path.split(".")[2] in allowed,path
    assert not path.startswith(("structax.integrations.","structax.api.defaults")),path
""",
            name,
        ],
        check=True,
    )


@pytest.mark.parametrize("orientation", ["plain", "transpose", "adjoint"])
def test_complex_sparse_phase_on_transposed_support(orientation):
    from structax.families.sparse import static_sparse

    rows = (0, 0, 1, 1, 1, 2, 2)
    cols = (0, 1, 0, 1, 2, 1, 2)

    def orient(a):
        if orientation == "plain":
            return a
        if orientation == "transpose":
            return a.T
        return a.H if isinstance(a, s.Operator) else a.conj().T

    with s.use_backend("jax"):
        v = jnp.array([4.0 + 1j, 1j, 2.0, 3.0, 0.5, 0.75j, 5.0])
        dx = jnp.arange(7.0) + 1j

        def loss(x):
            a = orient(static_sparse(x, rows, cols, (3, 3)))
            (phase, y), z = s.compute(
                (s.slogdet(a), s.logabsdet(a)), library=lib, limits=s.Limits(max_dense_entries=0)
            )
            return phase.real + 2 * phase.imag + y + z

        def ref(x):
            m = jnp.zeros((3, 3), v.dtype).at[(jnp.array(rows), jnp.array(cols))].set(x)
            phase, y = jnp.linalg.slogdet(orient(m))
            return phase.real + 2 * phase.imag + 2 * y

        for lib in (family_library("sparse"), s.default_library):
            np.testing.assert_allclose(
                jax.jvp(loss, (v,), (dx,)), jax.jvp(ref, (v,), (dx,)), atol=1e-12
            )
            np.testing.assert_allclose(jax.grad(loss)(v), jax.grad(ref)(v), atol=1e-12)
