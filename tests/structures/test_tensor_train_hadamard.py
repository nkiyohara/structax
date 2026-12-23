"""The trace of an entrywise product of two tensor trains, one core at a time."""

from math import prod

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import structax as stx
from structax.ir.program import column_loops
from structax.structures import tensor_train

jax.config.update("jax_enable_x64", True)

LIMITS = stx.Limits(max_dense_entries=0, max_column_loops=0)
RULE = "trace_tensor_train_hadamard"
ORIENTATIONS = {
    "plain": (lambda a: a, lambda a: a),
    "transpose": (lambda a: a.T, lambda a: a.T),
    "adjoint": (lambda a: a.H, lambda a: a.conj().T),
    "conjugate": (lambda a: a.conj(), lambda a: a.conj()),
}


def random_cores(rng, modes, ranks, complex_values=False):
    bonds = (1, *ranks, 1)
    cores = []
    for left, mode, right in zip(bonds[:-1], modes, bonds[1:], strict=True):
        rows, columns = mode if isinstance(mode, tuple) else (mode, mode)
        core = rng.normal(size=(left, rows, columns, right))
        if complex_values:
            core = core + 1j * rng.normal(size=core.shape)
        cores.append(core)
    return cores


def dense(cores, xp=np):
    d = len(cores)
    entries = cores[0][0]
    for core in cores[1:]:
        entries = xp.tensordot(entries, core, axes=1)
    shape = tuple(prod(core.shape[i] for core in cores) for i in (1, 2))
    order = (*range(0, 2 * d, 2), *range(1, 2 * d, 2))
    return xp.reshape(xp.transpose(entries[..., 0], order), shape)


def core_flops(modes, left, right):
    """Two matrix products per core, in the cheaper of the two orders."""
    total = 0
    x, y = (1, *left, 1), (1, *right, 1)
    for mode, xl, xr, yl, yr in zip(modes, x, x[1:], y, y[1:], strict=False):
        total += mode * min(yl * xr * (xl + yr), xl * yr * (yl + xr))
    return total


@pytest.mark.parametrize("backend", ["numpy", "jax"])
@pytest.mark.parametrize("left", ORIENTATIONS)
@pytest.mark.parametrize("right", ORIENTATIONS)
def test_every_orientation_matches_the_dense_trace(backend, left, right):
    rng = np.random.default_rng(1)
    modes = (3, 2, 4)
    x = random_cores(rng, modes, (3, 2), complex_values=True)
    y = random_cores(rng, modes, (2, 5), complex_values=True)
    with stx.use_backend(backend):
        wrap = jnp.asarray if backend == "jax" else np.asarray
        a = ORIENTATIONS[left][0](tensor_train([wrap(core) for core in x]))
        b = ORIENTATIONS[right][0](tensor_train([wrap(core) for core in y]))
        query = stx.trace(stx.tensor_ops.multiply(a, b))
        plan = stx.plan(query, limits=LIMITS)
        assert RULE in {rule.name for rule in plan.rules_used}
        answer = plan.results(query)
        assert answer.ok
        expected = np.sum(
            np.diag(ORIENTATIONS[left][1](dense(x))) * np.diag(ORIENTATIONS[right][1](dense(y)))
        )
        np.testing.assert_allclose(answer.value, expected, rtol=1e-12)


@pytest.mark.parametrize("modes", [(4,), (2, 3), (2, 1, 3, 2, 2)])
def test_real_trains_of_any_length(modes):
    rng = np.random.default_rng(2)
    x = random_cores(rng, modes, (3,) * (len(modes) - 1))
    y = random_cores(rng, modes, (2,) * (len(modes) - 1))
    query = stx.trace(stx.tensor_ops.multiply(tensor_train(x), tensor_train(y)))
    plan = stx.plan(query, limits=LIMITS)
    # The diagonal of a single core is already stored, so its entries are summed directly.
    assert (RULE in {rule.name for rule in plan.rules_used}) is (len(modes) > 1)
    np.testing.assert_allclose(
        plan(query), np.sum(np.diag(dense(x)) * np.diag(dense(y))), rtol=1e-12
    )


def test_mixed_core_dtypes():
    rng = np.random.default_rng(3)
    x = [core.astype(np.float32) for core in random_cores(rng, (2, 3), (2,))]
    y = random_cores(rng, (2, 3), (3,), complex_values=True)
    value = stx.compute(
        stx.trace(stx.tensor_ops.multiply(tensor_train(x), tensor_train(y))), limits=LIMITS
    )
    assert value.dtype == np.complex128
    expected = np.sum(np.diag(dense([c.astype(float) for c in x])) * np.diag(dense(y)))
    np.testing.assert_allclose(value, expected, rtol=1e-12)


def test_an_empty_mode_has_zero_trace():
    x, y = [np.ones((1, 2, 2, 2)), np.ones((2, 0, 0, 1))], [np.ones((1, 2, 2, 1))] * 1
    y.append(np.ones((1, 0, 0, 1)))
    assert stx.compute(stx.trace(stx.tensor_ops.multiply(tensor_train(x), tensor_train(y)))) == 0


def test_the_entrywise_product_is_not_the_matrix_product():
    rng = np.random.default_rng(4)
    x, y = random_cores(rng, (2, 3), (2,)), random_cores(rng, (2, 3), (3,))
    a, b = tensor_train(x), tensor_train(y)
    entrywise, product = stx.compute((stx.trace(stx.tensor_ops.multiply(a, b)), stx.trace(a @ b)))
    np.testing.assert_allclose(entrywise, np.trace(dense(x) * dense(y)), rtol=1e-12)
    np.testing.assert_allclose(product, np.trace(dense(x) @ dense(y)), rtol=1e-12)
    assert abs(entrywise - product) > 1e-3


def test_trains_that_do_not_share_square_modes():
    rng = np.random.default_rng(5)
    a = tensor_train(random_cores(rng, (2, 3), (2,)))
    with pytest.raises(ValueError):
        stx.tensor_ops.multiply(a, tensor_train(random_cores(rng, (2, 2), (2,))))
    wide = tensor_train(random_cores(rng, ((2, 3), (3, 4)), (2,)))
    with pytest.raises(ValueError):
        stx.trace(stx.tensor_ops.multiply(wide, wide))
    # These have one 6 × 6 shape, but their diagonals do not factor over a common grid.
    split = random_cores(rng, ((2, 3), (3, 2)), (2,))
    swapped = random_cores(rng, (3, 2), (2,))
    for other in (split, swapped):
        query = stx.trace(stx.tensor_ops.multiply(a, tensor_train(other)))
        plan = stx.plan(query)
        assert RULE not in {rule.name for rule in plan.rules_used}
        cores = [np.asarray(core) for core in a.cores]
        expected = np.trace(dense(cores) * dense(other))
        np.testing.assert_allclose(plan(query), expected, rtol=1e-12)


def test_the_planned_cost_counts_both_products_at_every_core():
    rng = np.random.default_rng(6)
    for modes, left, right in (
        ((4, 4, 4), (3, 3), (3, 3)),
        ((4, 5, 3), (7, 2), (2, 6)),
        ((3,) * 6, (2,) * 5, (4,) * 5),
    ):
        a = tensor_train(random_cores(rng, modes, left))
        b = tensor_train(random_cores(rng, modes, right))
        plan = stx.plan(stx.trace(stx.tensor_ops.multiply(a, b)), limits=LIMITS)
        products = [ins for ins in plan._program.body if ins.op == "matmul"]
        assert len(products) == 2 * len(modes)
        assert sum(int(ins.work.flops) for ins in products) == core_flops(modes, left, right)
        (work,) = plan.cost().queries.values()
        assert int(work.flops) >= core_flops(modes, left, right)
        bound = sum(
            n * (1 + r * s) ** 2 for n, r, s in zip(modes, (*left, 1), (*right, 1), strict=True)
        )
        assert int(work.flops) <= 4 * bound * max(left + right)


def test_the_cost_is_linear_in_the_number_of_cores():
    flops, largest = [], []
    with stx.use_backend("jax"):
        for d in (6, 24):
            rng = np.random.default_rng(7)
            x = [jnp.asarray(core) for core in random_cores(rng, (3,) * d, (2,) * (d - 1))]
            y = [jnp.asarray(core) for core in random_cores(rng, (3,) * d, (3,) * (d - 1))]

            def f(x, y):
                query = stx.trace(stx.tensor_ops.multiply(tensor_train(x), tensor_train(y)))
                return stx.compute(query, limits=LIMITS)

            graph = jax.make_jaxpr(jax.grad(f, (0, 1)))(x, y).jaxpr
            # A vector of diagonal entries would have 3²⁴ of them.
            largest.append(max(np.prod(o.aval.shape) for eq in graph.eqns for o in eq.outvars))
            compiled = jax.jit(jax.grad(f, (0, 1))).lower(x, y).compile()
            flops.append(compiled.cost_analysis()["flops"])
            plan = stx.plan(stx.trace(stx.tensor_ops.multiply(tensor_train(x), tensor_train(y))))
            assert column_loops(plan._program) == 0
    assert 3 < flops[1] / flops[0] < 6
    assert largest[0] == largest[1]


@pytest.mark.parametrize("complex_values", [False, True])
def test_derivatives_match_the_dense_trace(complex_values):
    rng = np.random.default_rng(8)
    modes, ranks = (2, 3, 2), ((2, 3), (3, 2))
    point = tuple(
        tuple(jnp.asarray(c) for c in random_cores(rng, modes, r, complex_values)) for r in ranks
    )
    direction = tuple(
        tuple(jnp.asarray(c) for c in random_cores(rng, modes, r, complex_values)) for r in ranks
    )

    def structured(x, y):
        query = stx.trace(stx.tensor_ops.multiply(tensor_train(x).H, tensor_train(y)))
        return jnp.real((1 - 2j) * stx.compute(query, limits=LIMITS))

    def reference(x, y):
        return jnp.real(
            (1 - 2j) * jnp.sum(jnp.diag(dense(x, jnp)).conj() * jnp.diag(dense(y, jnp)))
        )

    with stx.use_backend("jax"):
        actual = jax.jit(jax.grad(structured, (0, 1)))(*point)
        expected = jax.grad(reference, (0, 1))(*point)
        for a, b in zip(jax.tree.leaves(actual), jax.tree.leaves(expected), strict=True):
            np.testing.assert_allclose(a, b, rtol=1e-10, atol=1e-11)
        actual, expected = (jax.jvp(f, point, direction)[1] for f in (structured, reference))
        np.testing.assert_allclose(actual, expected, rtol=1e-10)
        with pytest.raises(stx.Unsupported, match="mixed variation"):
            jax.jvp(jax.grad(structured, (0, 1)), point, direction)


def test_a_train_squared_shares_its_cores():
    rng = np.random.default_rng(9)
    cores = [jnp.asarray(core) for core in random_cores(rng, (2, 3), (2,))]

    def structured(cores):
        a = tensor_train(cores)
        return stx.compute(stx.trace(stx.tensor_ops.multiply(a, a)), limits=LIMITS)

    with stx.use_backend("jax"):
        actual = jax.grad(structured)(cores)
        expected = jax.grad(lambda c: jnp.sum(jnp.diag(dense(c, jnp)) ** 2))(cores)
        for a, b in zip(actual, expected, strict=True):
            np.testing.assert_allclose(a, b, rtol=1e-10)


@pytest.mark.torch
def test_torch_values_and_gradients():
    torch = pytest.importorskip("torch")
    rng = np.random.default_rng(10)
    x, y = random_cores(rng, (2, 3), (2,)), random_cores(rng, (2, 3), (3,))
    with stx.use_backend("torch"):
        leaves = [torch.tensor(core, requires_grad=True) for core in x]
        b = tensor_train([torch.tensor(core) for core in y])
        value = stx.compute(
            stx.trace(stx.tensor_ops.multiply(tensor_train(leaves), b)), limits=LIMITS
        )
        np.testing.assert_allclose(value.item(), np.trace(dense(x) * dense(y)), rtol=1e-12)
        gradients = torch.autograd.grad(value, leaves)
    expected = jax.grad(
        lambda c: jnp.sum(jnp.diag(dense(c, jnp)) * jnp.diag(jnp.asarray(dense(y))))
    )([jnp.asarray(core) for core in x])
    for actual, reference in zip(gradients, expected, strict=True):
        np.testing.assert_allclose(actual, reference, rtol=1e-10)
