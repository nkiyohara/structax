"""Partial Kronecker axis separation: one axis reduced jointly, the other left as a block
per mode, never formed whole.

K = C₁ ⊗ B₁ + C₂ ⊗ B₂ with C₁, C₂ circulant (one Fourier basis for both) and B₁, B₂
symmetric banded (no shared basis). Reducing the circulant axis leaves one banded block
per Fourier mode, d₁ᵢ B₁ + d₂ᵢ B₂, which is banded again.
"""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import structax as stx

jax.config.update("jax_enable_x64", True)

rng = np.random.default_rng(8)

m, n = (
    6,
    40,
)  # circulant side, banded side: forming an n × n banded factor exceeds the default limit


def circulant_column(shift):
    """The first column of a symmetric circulant with positive spectrum above `shift`."""
    c = np.zeros(m)
    c[0], c[1], c[-1] = 2.0 + shift, -0.5, -0.5
    return jnp.asarray(c)


def banded_parts(shift):
    """The three bands of a symmetric positive definite tridiagonal matrix."""
    off = rng.uniform(-0.4, 0.4, n - 1)
    main = 2.0 + shift + rng.uniform(0, 0.5, n)
    return jnp.asarray(off), jnp.asarray(main)


c1, c2 = circulant_column(1.0), circulant_column(0.0)

(o1, d1), (o2, d2) = banded_parts(1.0), banded_parts(0.5)

y = jnp.asarray(rng.standard_normal(m * n))


def operator(c1, c2, o1, d1, o2, d2):
    C1 = stx.circulant(c1, stx.positive_definite)
    C2 = stx.circulant(c2, stx.positive_semidefinite)
    B1 = stx.banded((o1, d1, o1), (-1, 0, 1), stx.positive_definite)
    B2 = stx.banded((o2, d2, o2), (-1, 0, 1), stx.positive_definite)
    return stx.kron(C1, B1) + stx.kron(C2, B2)


def dense(c1, c2, o1, d1, o2, d2):
    def circ(c):
        return jnp.stack([jnp.roll(c, k) for k in range(m)], axis=1)

    def band(o, d):
        return jnp.diag(d) + jnp.diag(o, 1) + jnp.diag(o, -1)

    return jnp.kron(circ(c1), band(o1, d1)) + jnp.kron(circ(c2), band(o2, d2))


arrays = (c1, c2, o1, d1, o2, d2)


def test_solve_and_logdet_without_forming():
    K = operator(*arrays)
    x, logdet = stx.compute((stx.solve(K, y), stx.logdet(K)), return_result=True)
    assert x.ok and logdet.ok
    k = dense(*arrays)
    np.testing.assert_allclose(x.value, jnp.linalg.solve(k, y), rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(logdet.value, jnp.linalg.slogdet(k)[1], rtol=1e-12)
    assert "separate_one_axis" in stx.explain(stx.solve(K, y))


def test_explain_marks_the_banded_cholesky_shared_by_solve_and_logdet():
    K = operator(*arrays)
    tree = stx.explain((stx.solve(K, y), stx.logdet(K))).split("\nRules\n", 1)[0]
    steps = [
        line.strip() for line in tree.splitlines() if line.lstrip().startswith("banded_cholesky ")
    ]
    assert len([step for step in steps if "[shared]" not in step]) == 1
    assert "[shared by solve(K, y), logdet(K)]" in steps[0]


def test_cost_is_known_and_small():
    """m banded solves of side n, two Fourier transforms of the right-hand side: far
    below one dense factorization of side m n."""
    K = operator(*arrays)
    (row,) = stx.cost(stx.solve(K, y)).queries.values()
    factor = stx.cost(stx.solve(K, y)).factor
    assert (factor.flops.value + row.flops.value) < (m * n) ** 3 / 3


def test_full_separation_is_still_chosen_when_both_axes_reduce():
    """When both axes reduce, both are separated: partial separation is only the
    fallback where full separation cannot apply."""
    p, q = 12, 9
    a, b, c, d = (rng.standard_normal((k, k)) for k in (p, q, p, q))
    A = stx.dense(a @ a.T + p * np.eye(p), stx.positive_definite)
    B = stx.dense(b @ b.T + q * np.eye(q), stx.positive_definite)
    C = stx.dense(c @ c.T, stx.positive_semidefinite)
    D = stx.dense(d @ d.T, stx.positive_semidefinite)
    text = stx.explain(stx.solve(stx.kron(A, B) + stx.kron(C, D), jnp.ones(p * q)))
    assert "separate_axes" in text and "separate_one_axis" not in text


def test_derivatives_in_both_modes():
    def logdet(*arrays):
        return stx.compute(stx.logdet(operator(*arrays)))

    def reference(*arrays):
        return jnp.linalg.slogdet(dense(*arrays))[1]

    gradient = jax.grad(logdet, argnums=(2, 3))(*arrays)
    expected = jax.grad(reference, argnums=(2, 3))(*arrays)
    for g, e in zip(gradient, expected, strict=True):
        np.testing.assert_allclose(g, e, rtol=1e-10)
    tangents = tuple(jnp.asarray(rng.standard_normal(np.shape(a))) for a in arrays)
    forward = jax.jvp(logdet, arrays, tangents)[1]
    np.testing.assert_allclose(forward, jax.jvp(reference, arrays, tangents)[1], rtol=1e-10)
    jitted = jax.jit(jax.grad(logdet, argnums=3))(*arrays)
    np.testing.assert_allclose(jitted, expected[1], rtol=1e-10)


def test_torch_reverse_mode():
    torch = pytest.importorskip("torch")
    tensors = tuple(torch.tensor(np.asarray(a), requires_grad=True) for a in arrays)
    value = stx.compute(stx.logdet(operator(*tensors)))
    value.backward()
    expected = jax.grad(lambda d1: jnp.linalg.slogdet(dense(c1, c2, o1, d1, o2, d2))[1])(d1)
    np.testing.assert_allclose(tensors[3].grad.numpy(), expected, rtol=1e-10)


def test_three_term_partial_separation_with_identity_shift():
    size, blocks = 4, 5
    first = stx.circulant(jnp.array([3.0, -0.2, 0.0, -0.2]), stx.hermitian)
    second = stx.circulant(jnp.array([4.0, -0.1, -0.2, -0.1]), stx.hermitian)

    def band(shift):
        off = jnp.linspace(-0.2, -0.1, blocks - 1)
        return stx.banded(
            (off, jnp.arange(blocks) / 5 + shift, off), (-1, 0, 1), stx.positive_definite
        )

    coefficient = (
        stx.kron(first, band(2.0)) + stx.kron(second, band(3.0)) + 0.5 * stx.identity(size * blocks)
    )
    rhs = jnp.cos(jnp.arange(size * blocks, dtype=float))
    query = stx.solve(coefficient, rhs)
    plan = stx.plan(query, limits=stx.Limits(form=0))
    assert "separate_one_axis" in plan.explain()
    answer = plan(query, return_result=True)
    assert answer.ok
    np.testing.assert_allclose(
        answer.value,
        jnp.linalg.solve(coefficient.matvec(jnp.eye(size * blocks)), rhs),
        rtol=1e-11,
        atol=1e-11,
    )
