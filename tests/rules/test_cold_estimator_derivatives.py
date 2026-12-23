"""Estimator derivatives plan safely inside their first backend trace."""

import os
import subprocess
import sys
import textwrap

import pytest


@pytest.mark.parametrize("method", ["SLQ", "HutchPP", "XTrace"])
@pytest.mark.parametrize("mode", ["forward", "reverse"])
def test_cold_compiled_sum_derivative(method, mode):
    script = (
        textwrap.dedent("""
        import jax
        import jax.numpy as jnp
        import numpy as np
        import structax as stx
        from structax.generic.named import sign_probes
        from structax.kernels import streams
        jax.config.update("jax_enable_x64", True)
        n = 8
        u = jnp.asarray(np.random.default_rng(19).normal(size=(n, 2)))
        diagonal = jnp.linspace(2., 3., n)
        delta = jnp.linspace(.01, .03, n)
        weights = jnp.array([.2, .3])
        dw = jnp.array([.03, -.02])
        key = jax.random.key(48)
        method_name, mode = METHOD, MODE
        method = (stx.methods.SLQ(3, num_steps=4) if method_name == "SLQ"
                  else getattr(stx.methods, method_name)(6))
        def operator(t):
            U = stx.dense(u)
            a = stx.diag(diagonal + t * delta) + U @ stx.diag(weights + t * dw) @ U.H
            return stx.assume(a, stx.positive_definite)
        def f(t):
            quantity = stx.logdet if method_name == "SLQ" else stx.trace
            query = quantity(operator(t), method=method, key=key)
            return stx.compute(query, limits=stx.Limits(max_dense_entries=0))
        point = jnp.array(.17)
        # No eager derivative or cost call precedes compilation.
        forward = lambda t: jax.jvp(f, (t,), (jnp.ones_like(t),))[1]
        compiled = jax.jit(jax.grad(f) if mode == "reverse" else forward)
        actual = compiled(point)
        if method_name == "SLQ":
            expected = (f(point + 1e-5) - f(point - 1e-5)) / 2e-5
        else:
            U = np.asarray(u)
            a = np.diag(np.asarray(diagonal + point * delta))
            a += (U * np.asarray(weights + point * dw)) @ U.T
            change = np.diag(np.asarray(delta)) + (U * np.asarray(dw)) @ U.T
            if method_name == "HutchPP":
                first, second = jax.random.split(key)
                probes = np.asarray(sign_probes(operator(point), first, 2, tag=streams.HUTCH_PP))
                basis, _ = np.linalg.qr(a @ probes)
                residual = np.array(sign_probes(operator(point), second, 2, tag=streams.HUTCH_PP))
                residual -= basis @ (basis.T @ residual)
                expected = np.trace(basis.T @ change @ basis)
                expected += np.sum(residual * (change @ residual)) / 2
            else:
                probes = np.asarray(sign_probes(operator(point), key, 3, tag=streams.EXCHANGEABLE))
                expected = 0.
                for i in range(3):
                    basis, _ = np.linalg.qr(a @ np.delete(probes, i, axis=1))
                    residual = probes[:, i] - basis @ (basis.T @ probes[:, i])
                    exact = np.trace(basis.T @ change @ basis)
                    expected += (exact + residual @ change @ residual) / 3
        np.testing.assert_allclose(actual, expected, rtol=3e-6, atol=2e-8)
    """)
        .replace("METHOD", repr(method))
        .replace("MODE", repr(mode))
    )
    environment = dict(
        os.environ, JAX_PLATFORMS="cpu", OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1"
    )
    result = subprocess.run(
        [sys.executable, "-c", script], env=environment, capture_output=True, text=True, timeout=120
    )
    assert result.returncode == 0, result.stdout + result.stderr
