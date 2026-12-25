"""An invalid stored index reaches the status of every answer, also after algebra removes it."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from support.arrays import assert_close, to_host_array

import structax as stx
from structax.operators import CheckedZero, Zero, guard_operator
from structax.operators.builders import permutation_from_bijection

A = np.array([[4.0, 1.0, 0.5], [1.0, 3.0, 0.25], [0.5, 0.25, 2.0]])
X = np.array([2.0, 3.0, 5.0])
VALID = [2, 0, 1]
# Replacing the 3 of [1, 3, 2] by zero gives a bijection, so only its bound is violated.
INVALID = {
    "duplicate": [0, 0, 1],
    "negative": [-1, 0, 1],
    "above": [0, 1, 3],
    "above completing a bijection": [1, 3, 2],
    "negative completing a bijection": [1, -1, 2],
}
FREE = stx.Limits(max_dense_entries=0)
invalid = pytest.mark.parametrize("indices", INVALID.values(), ids=INVALID.keys())

# Each query takes a permutation, a positive definite operator and a vector.
PERMUTATION_QUERIES = {
    "apply": lambda p, a, x: p @ x,
    "apply_adjoint": lambda p, a, x: p.H @ x,
    "adjoint_pair": lambda p, a, x: (p.H @ p) @ x,
    "reversed_pair": lambda p, a, x: (p @ p.H) @ x,
    "nested": lambda p, a, x: (a @ p.H @ p @ a) @ x,
    "shifted": lambda p, a, x: (p @ p.H + 2 * stx.identity(3)) @ x,
    "kronecker": lambda p, a, x: stx.trace(stx.kron(p.H @ p, a)),
    "quadratic": lambda p, a, x: stx.quadratic_form(p.H @ p, x),
    "solve": lambda p, a, x: stx.solve(p, x),
    "solve_pair": lambda p, a, x: stx.solve(p.H @ p, x),
    "inverse_pair": lambda p, a, x: (stx.inv(p) @ p) @ x,
    "right_hand_side": lambda p, a, x: stx.apply(a, p.H @ p),
    "norm_2": lambda p, a, x: stx.norm(p, 2),
    "norm_fro": lambda p, a, x: stx.norm(p, "fro"),
    "norm_pair": lambda p, a, x: stx.norm(p.H @ p, "fro"),
    "svdvals": lambda p, a, x: stx.svdvals(p),
    "svdvals_pair": lambda p, a, x: stx.svdvals(p @ p.H),
    "eigvals_pair": lambda p, a, x: stx.eigvals(p.H @ p),
    "slogdet": lambda p, a, x: stx.slogdet(p),
    "slogdet_pair": lambda p, a, x: stx.slogdet(p.H @ p),
    "logdet_pair": lambda p, a, x: stx.logdet(p.H @ p),
    "logabsdet": lambda p, a, x: stx.logabsdet(p),
    "logabsdet_pair": lambda p, a, x: stx.logabsdet(p @ p.H),
    "trace_pair": lambda p, a, x: stx.trace(p.H @ p),
    "diagonal_pair": lambda p, a, x: stx.diagonal(p.H @ p),
    "scalar": lambda p, a, x: 2 * stx.trace(p.H @ p) + stx.logdet(p @ p.H),
    "zero_weight": lambda p, a, x: (0 * p + a) @ x,
    "difference": lambda p, a, x: (p - p) @ x,
    "null_space": lambda p, a, x: stx.linalg.null_space(p) @ x,
    "discarded_spectrum": lambda p, a, x: stx.pinv(p, rtol=3.0) @ x,
    "imaginary": lambda p, a, x: p.imag @ x,
    "imaginary_adjoint": lambda p, a, x: p.H.imag @ x,
    "imaginary_pair": lambda p, a, x: (p.H @ p).imag @ x,
    "norm_imaginary": lambda p, a, x: stx.norm(p.imag, 2),
    "norm_imaginary_fro": lambda p, a, x: stx.norm(p.H.imag, "fro"),
    "svdvals_imaginary": lambda p, a, x: stx.svdvals(p.imag),
    "trace_imaginary": lambda p, a, x: stx.trace(p.imag),
    "diagonal_imaginary": lambda p, a, x: stx.diagonal(p.imag),
    "norm_difference": lambda p, a, x: stx.norm(p - p, 2),
    "norm_restored": lambda p, a, x: stx.norm(stx.diag(x) + p - p, 2),
    "logabsdet_restored": lambda p, a, x: stx.logabsdet(0 * p + stx.diag(x)),
    "norm_null_space": lambda p, a, x: stx.norm(stx.linalg.null_space(p), 2),
    "svdvals_discarded_spectrum": lambda p, a, x: stx.svdvals(stx.pinv(p, rtol=3.0)),
}


def parts(value):
    return value if isinstance(value, tuple) else (value,)


def assert_violated(answer):
    assert np.all(to_host_array(answer.status) == int(stx.Status.VIOLATED))
    assert all(np.isnan(to_host_array(v)).all() for v in parts(answer.value))


def reference(name, indices):
    """The answer from the entries of the permutation."""
    p, a, eye = np.eye(3)[indices], A, np.eye(3)
    values = {
        "apply": p @ X,
        "apply_adjoint": p.T @ X,
        "nested": a @ a @ X,
        "shifted": 3 * X,
        "kronecker": 3 * np.trace(a),
        "quadratic": X @ X,
        "solve": p.T @ X,
        "right_hand_side": a,
        "norm_2": 1.0,
        "norm_fro": 3**0.5,
        "norm_pair": 3**0.5,
        "svdvals": np.ones(3),
        "svdvals_pair": np.ones(3),
        "eigvals_pair": np.ones(3),
        "slogdet": tuple(np.linalg.slogdet(p)),
        "slogdet_pair": (1.0, 0.0),
        "logdet_pair": 0.0,
        "logabsdet": 0.0,
        "logabsdet_pair": 0.0,
        "trace_pair": 3.0,
        "diagonal_pair": np.diag(eye),
        "scalar": 6.0,
        "zero_weight": a @ X,
        "difference": 0 * X,
        "null_space": 0 * X,
        "discarded_spectrum": 0 * X,
        "imaginary": 0 * X,
        "imaginary_adjoint": 0 * X,
        "imaginary_pair": 0 * X,
        "norm_imaginary": 0.0,
        "norm_imaginary_fro": 0.0,
        "svdvals_imaginary": 0 * X,
        "trace_imaginary": 0.0,
        "diagonal_imaginary": 0 * X,
        "norm_difference": 0.0,
        "norm_restored": X.max(),
        "logabsdet_restored": np.log(X).sum(),
        "norm_null_space": 0.0,
        "svdvals_discarded_spectrum": 0 * X,
    }
    return values.get(name, X)


@pytest.mark.parametrize("name", PERMUTATION_QUERIES)
def test_rebound_plans_check_the_indices_without_dense_entries(float64_backend, name):
    array = float64_backend.array

    def query(indices):
        a = stx.dense(array(A), stx.positive_definite)
        return PERMUTATION_QUERIES[name](stx.permutation(array(np.array(indices))), a, array(X))

    # The right-hand side is a full 3 x 3 answer. Every other plan forms nothing.
    limits = stx.Limits(max_dense_entries=9) if name == "right_hand_side" else FREE
    plan = stx.plan(query(VALID), limits=limits)
    rebind = [VALID, *INVALID.values(), [0, 2, 1]]
    for indices in rebind:
        answer = plan.results(query(indices))
        if indices in INVALID.values():
            assert_violated(answer)
            assert_violated(stx.results(query(indices), limits=limits))
        else:
            assert np.all(to_host_array(answer.ok))
            assert_close(answer.value, reference(name, indices), rtol=1e-12, atol=1e-12)


DIFFERENTIABLE = {
    "apply": lambda p, x: p @ x,
    "adjoint_pair": lambda p, x: (p.H @ p) @ x,
    "reversed_pair": lambda p, x: (p @ p.H) @ x,
    "solve_pair": lambda p, x: stx.solve(p.H @ p, x),
    "logdet": lambda p, x: stx.logdet(p @ stx.diag(x, stx.positive_definite) @ p.H),
    "logabsdet": lambda p, x: stx.logabsdet(p.H @ p @ stx.diag(x)),
    "svdvals": lambda p, x: stx.svdvals(p @ stx.diag(x)),
    "norm_2": lambda p, x: stx.norm(p @ stx.diag(x), 2),
    "norm_fro": lambda p, x: stx.norm(p @ stx.diag(x), "fro"),
    "trace": lambda p, x: stx.trace(p.H @ p @ stx.diag(x)),
    "imaginary": lambda p, x: p.imag @ x,
    "imaginary_pair": lambda p, x: (p.H @ p).imag @ x,
}
GRADIENTS = {
    "logdet": 1 / X,
    "logabsdet": 1 / X,
    "norm_2": np.array([0.0, 0.0, 1.0]),
    "norm_fro": X / np.linalg.norm(X),
    "imaginary": np.zeros(3),
    "imaginary_pair": np.zeros(3),
}


@pytest.mark.parametrize("name", DIFFERENTIABLE)
def test_jax_transforms_isolate_an_invalid_lane(name):
    query = DIFFERENTIABLE[name]
    expected = GRADIENTS.get(name, np.ones(3))
    lanes = jnp.array([VALID, *INVALID.values()])
    x = jnp.array(X)

    def total(x, indices):
        return jnp.sum(stx.compute(query(stx.permutation(indices), x), limits=FREE))

    def status(indices):
        return jnp.max(stx.results(query(stx.permutation(indices), x), limits=FREE).status)

    codes = [int(stx.Status.OK)] + [int(stx.Status.VIOLATED)] * len(INVALID)
    np.testing.assert_array_equal(jax.jit(jax.vmap(status))(lanes), codes)
    gradient = jax.grad(total)
    for gradients in (
        jax.jit(jax.vmap(gradient, (None, 0)))(x, lanes),
        jnp.stack([gradient(x, indices) for indices in lanes[:2]]),
    ):
        np.testing.assert_allclose(gradients[0], expected, rtol=1e-12, atol=1e-12)
        assert np.isnan(gradients[1:]).all()
    _, tangents = jax.vmap(lambda i: jax.jvp(lambda x: total(x, i), (x,), (x,)))(lanes)
    np.testing.assert_allclose(tangents[0], expected @ X, rtol=1e-12)
    assert np.isnan(tangents[1:]).all()


@pytest.mark.torch
@pytest.mark.parametrize("name", DIFFERENTIABLE)
def test_torch_gradients_follow_the_index_check(name):
    torch = pytest.importorskip("torch")
    for indices in (VALID, *INVALID.values()):
        x = torch.tensor(X, requires_grad=True)
        query = DIFFERENTIABLE[name](stx.permutation(torch.tensor(indices)), x)
        answer = stx.results(query, limits=FREE)
        answer.value.sum().backward()
        if indices is VALID:
            assert_close(x.grad, GRADIENTS.get(name, np.ones(3)), rtol=1e-12, atol=1e-12)
        else:
            assert_violated(answer)
            assert torch.isnan(x.grad).all()


def _recovered(x, indices):
    p = stx.permutation(indices)
    candidate = stx.results((p.H @ p) @ (x * x), limits=FREE)
    fallback = stx.results(stx.identity(3) @ (5 * x), limits=FREE)
    return stx.recover(candidate, fallback)


@invalid
def test_recover_replaces_an_invalid_pair_without_poisoning_gradients(autodiff_backend, indices):
    array = autodiff_backend.array
    for picks, value, slope in ((VALID, X * X, 2 * X), (indices, 5 * X, np.full(3, 5.0))):
        picks = array(np.array(picks))
        x = array(X)
        if autodiff_backend.name == "jax":
            gradient = jax.jit(jax.grad(lambda x: _recovered(x, picks).value.sum()))(x)
            result = _recovered(x, picks)
        else:
            x.requires_grad_()
            result = _recovered(x, picks)
            result.value.sum().backward()
            gradient = x.grad
        assert np.all(to_host_array(result.ok))
        assert_close(result.value, value, rtol=1e-12, atol=0)
        assert_close(gradient, slope, rtol=1e-12, atol=0)


LEAVES = {
    "permutation": lambda array: stx.permutation(array(np.array([1, 3, 2]))),
    "selection": lambda array: stx.selection(array(np.array([0, 1, 3])), 3),
    "distinct selection": lambda array: stx.selection(array(np.array([0, 1, 1])), 3, distinct=True),
    "sparse rows": lambda array: stx.sparse(
        array(np.ones(2)), array(np.array([0, 3])), array(np.array([0, 1])), (3, 3)
    ),
    "sparse columns": lambda array: stx.sparse(
        array(np.ones(2)), array(np.array([0, 1])), array(np.array([0, 3])), (3, 3)
    ),
}
network = stx.tensor_ops.TensorNetwork.from_array
# Its real part is zero and its imaginary part is the identity.
COMPLEX_UNIT = 1j * stx.identity(3, dtype=np.dtype(float))
ERASING = {
    "pair": lambda s, x: (s @ s.H) @ x,
    "gram": lambda s, x: (s.H @ s) @ x,
    "trace": lambda s, x: stx.trace(s @ s.H),
    "norm": lambda s, x: stx.norm(s, "fro"),
    "zero_weight": lambda s, x: (0 * s + stx.identity(3)) @ x,
    "difference": lambda s, x: (s - s) @ x,
    "imaginary": lambda s, x: s.imag @ x,
    "imaginary_adjoint": lambda s, x: s.H.imag @ x,
    "imaginary_pair": lambda s, x: (s.H @ s).imag @ x,
    "imaginary_in_complex_product": lambda s, x: (COMPLEX_UNIT @ s.imag).imag @ x,
    "imaginary_blocks": lambda s, x: stx.norm(stx.block_diag(s, stx.identity(3)).imag, 2),
    "restored": lambda s, x: (stx.diag(x) + s - s) @ x,
    "zero_factor": lambda s, x: (s @ Zero((3, 3), np.dtype(float))) @ x,
    "zero_network": lambda s, x: (0 * network(s)) @ x,
    "zero_contraction": lambda s, x: stx.einsum("ij,jk->ik", s, Zero((3, 3), np.dtype(float))) @ x,
    "promised_network": lambda s, x: (
        (
            network(stx.assume(s, stx.properties.unitary)).H
            @ network(stx.assume(s, stx.properties.unitary))
        )
        @ x
    ),
}


@pytest.mark.parametrize("leaf", LEAVES)
@pytest.mark.parametrize("name", ERASING)
def test_every_index_leaf_reports_its_check_after_erasure(float64_backend, leaf, name):
    array = float64_backend.array
    query = ERASING[name](LEAVES[leaf](array), array(X))
    assert_violated(stx.results(query, limits=stx.Limits(max_dense_entries=9)))


@pytest.mark.parametrize("kind", ["permutation", "selection"])
def test_mapped_blocks_check_every_block(float64_backend, kind):
    array = float64_backend.array

    def query(blocks):
        def block(indices):
            if kind == "permutation":
                return stx.permutation(indices)
            return stx.selection(indices, 3, distinct=True)

        stack = stx.structures.mapped_direct_sum(block, array(np.array(blocks)))
        return stx.trace(stack.H @ stack), (stack.H @ stack) @ array(np.tile(X, 2))

    plan = stx.plan(query([VALID, VALID]), limits=FREE)
    for answer in plan.results(query([VALID, [0, 2, 1]])):
        assert np.all(to_host_array(answer.ok))
    for indices in INVALID.values():
        for answer in plan.results(query([VALID, indices])):
            assert_violated(answer)


def _operations(plan):
    return [str(instruction.op) for instruction in plan._assembled.program.body]


def test_index_checks_stay_linear_and_certified_bijections_need_none():
    from structax.operators import checks_indices, index_statuses

    n = 100_000
    order = np.random.default_rng(0).permutation(n)
    x = np.arange(float(n))
    with stx.use_backend("numpy"):
        certified = permutation_from_bijection(order)
        checked = stx.permutation(order)
        assert not checks_indices(certified) and not tuple(index_statuses(certified))
        assert checks_indices(checked)
        work = []
        for p in (certified, checked):
            pair, norm = (p.H @ p) @ x, stx.norm(p, 2)
            plan = stx.plan((pair, norm), limits=FREE)
            answer, size = plan.results((pair, norm))
            assert answer.ok and size.ok and size.value == 1
            np.testing.assert_array_equal(answer.value, x)
            # Both answers share one check of the stored indices.
            assert _operations(plan).count("scatter_add") == (p is checked)
            work.append(plan._assembled.program.work.flops)
            cancelled = stx.plan(pair, limits=FREE)._assembled.program
            assert cancelled.work.flops < 20 * n
        # The spectral norm sorts its unit singular values with either permutation.
        assert work[1] - work[0] < 20 * n


def test_a_network_that_erases_mapped_blocks_checks_every_block():
    with stx.use_backend("numpy"):
        for last, code in ((VALID, stx.Status.OK), ([1, 3, 2], stx.Status.VIOLATED)):
            stack = stx.structures.mapped_direct_sum(stx.permutation, np.array([VALID, last]))
            answer = stx.results((0 * network(stack)) @ np.ones(6), limits=FREE)
            assert answer.status == code


def test_an_answer_without_entries_does_not_depend_on_the_indices():
    with stx.use_backend("numpy"):
        p = stx.permutation(np.array([0, 0, 1]))
        empty, entries = stx.results((stx.diagonal(p, 3), stx.diagonal(p, 1)), limits=FREE)
    assert empty.ok and empty.value.shape == (0,)
    assert_violated(entries)


def test_a_direct_action_shares_its_index_check():
    with stx.use_backend("numpy"):
        p = stx.permutation(np.array(VALID))
        operations = _operations(stx.plan(p @ X, limits=FREE))
    assert operations.count("scatter_add") == 1


FACTORED = {
    "identity": lambda p, a: p.H @ p + stx.identity(3),
    "dense": lambda p, a: p.H @ p + a,
    "pair": lambda p, a: p.H @ p,
    "zero_weight": lambda p, a: 0 * p + a + stx.identity(3),
    "imaginary": lambda p, a: p.imag + a + stx.identity(3),
}
SHIFTED = {"identity": 2 * np.eye(3), "dense": A + np.eye(3), "pair": np.eye(3)}
SHIFTED["zero_weight"] = SHIFTED["imaginary"] = SHIFTED["dense"]


@invalid
@pytest.mark.parametrize("name", FACTORED)
def test_factor_reports_the_checks_its_forms_do_not_read(float64_backend, name, indices):
    array = float64_backend.array

    def factored(picks):
        a = stx.dense(array(A), stx.positive_definite)
        return stx.factor(FACTORED[name](stx.permutation(array(np.array(picks))), a))

    failed, valid = factored(indices), factored(VALID)
    assert int(failed.status) == stx.Status.VIOLATED and not bool(failed.ok)
    assert int(valid.status) == stx.Status.OK
    assert_violated(stx.results(stx.solve(failed, array(X))))
    for candidate, fallback in ((failed, valid), (valid, failed)):
        recovered = stx.recover(candidate, fallback)
        assert int(recovered.status) == stx.Status.OK
        answer = stx.results(stx.solve(recovered, array(X)))
        assert np.all(to_host_array(answer.ok))
        assert_close(answer.value, np.linalg.solve(SHIFTED[name], X), rtol=1e-12, atol=0)


def test_factor_isolates_an_invalid_jax_lane():
    def status(indices):
        p = stx.permutation(indices)
        return stx.factor(p.H @ p + stx.dense(jnp.array(A), stx.positive_definite)).status

    codes = [int(stx.Status.OK)] + [int(stx.Status.VIOLATED)] * len(INVALID)
    lanes = jnp.array([VALID, *INVALID.values()])
    np.testing.assert_array_equal(jax.jit(jax.vmap(status))(lanes), codes)


def test_erased_factorizations_keep_their_stored_status(float64_backend):
    array = float64_backend.array
    x, a = array(X), stx.dense(array(A), stx.positive_definite)
    p = stx.permutation(array(np.array([0, 0, 1])))
    failed = stx.factor(p.H @ p)
    assert_violated(stx.results(failed.imag @ x))
    assert int(stx.factor(0 * failed + a).status) == stx.Status.VIOLATED


def _mapped_pair(p, x):
    stack = stx.structures.mapped_direct_sum(stx.permutation, p.indices[None])
    return (stack.H @ stack) @ x


COMPILED = {
    "apply": lambda p, x: p @ x,
    "apply_adjoint": lambda p, x: p.H @ x,
    "pair": lambda p, x: (p.H @ p) @ x,
    "stopped_pair": lambda p, x: stx.stop_gradient(p.H @ p) @ x,
    "imaginary": lambda p, x: p.imag @ x,
    "mapped_pair": _mapped_pair,
}


@pytest.mark.parametrize("dtype", ["int64", "int32", "uint8"])
@pytest.mark.parametrize("name", COMPILED)
def test_compiled_plans_check_rebound_indices(float64_backend, name, dtype):
    array = float64_backend.array
    p = np.eye(3)[VALID]
    expected = {"apply": p @ X, "apply_adjoint": p.T @ X, "imaginary": 0 * X}.get(name, X)

    def query(indices):
        # An unsigned index cannot be negative, but it can still repeat or exceed the size.
        indices = np.abs(indices) if dtype == "uint8" else np.array(indices)
        return COMPILED[name](stx.permutation(array(indices.astype(dtype))), array(X))

    options = {"backend": "eager"} if float64_backend.name == "torch" else {}
    compiled = stx.plan(query(VALID), limits=FREE).compile(**options)
    for indices in ([0, 0, 1], [0, 1, 3], [1, 3, 2]):
        for picks, valid in ((VALID, True), (indices, False), (VALID, True)):
            answer = compiled.results(query(picks))
            if valid:
                assert np.all(to_host_array(answer.ok))
                assert_close(answer.value, expected, rtol=1e-12, atol=1e-12)
            else:
                assert_violated(answer)


MODES = ["compiled", "batched", "differentiated", ("compiled", "batched", "differentiated")]


@pytest.mark.parametrize("name", ["pair", "mapped_pair"])
@pytest.mark.parametrize("mode", MODES, ids=str)
def test_a_cancelled_pair_plans_for_every_jax_execution_mode(name, mode):
    rules = stx.api.default_rules
    rules = rules.with_kernels(rules.kernels, mode=mode)

    def total(x, indices):
        query = COMPILED[name](stx.permutation(indices), x)
        return jnp.sum(stx.compute(query, rules=rules, limits=FREE))

    lanes = jnp.array([VALID, *INVALID.values()])
    gradients = jax.jit(jax.vmap(jax.grad(total), (None, 0)))(jnp.array(X), lanes)
    np.testing.assert_array_equal(gradients[0], np.ones(3))
    assert np.isnan(gradients[1:]).all()


@pytest.mark.torch
@pytest.mark.parametrize("name", ["pair", "mapped_pair"])
@pytest.mark.parametrize("mode", ["compiled", "batched", "differentiated"])
def test_a_cancelled_pair_plans_for_every_torch_execution_mode(name, mode):
    torch = pytest.importorskip("torch")
    rules = stx.api.default_rules
    rules = rules.with_kernels(rules.kernels, mode=mode)
    for indices in (VALID, [0, 0, 1]):
        query = COMPILED[name](stx.permutation(torch.tensor(indices)), torch.tensor(X))
        value = stx.compute(query, rules=rules, limits=FREE)
        assert_close(value, X if indices is VALID else np.full(3, np.nan), rtol=0, atol=0)


INDEX_KERNELS = {
    "astype": lambda k, x, i: k["astype"](i, dtype=np.dtype("float64")) * x,
    "ge": lambda k, x, i: k["where"](k["ge"](i, 1), x, 0 * x),
    "lt": lambda k, x, i: k["where"](k["lt"](i, 1), x, 0 * x),
    "maximum": lambda k, x, i: k["maximum"](x, 2.5 + 0 * x),
    "ones": lambda k, x, i: x * k["ones"](x, shape=(3,), dtype=np.dtype("float64")),
    "zeros": lambda k, x, i: x + k["zeros"](x, shape=(3,), dtype=np.dtype("float64")),
    "scatter_add": lambda k, x, i: x * k["scatter_add"](x, i, n=3),
}


@pytest.mark.parametrize("name", INDEX_KERNELS)
def test_index_check_kernels_support_batched_derivatives(autodiff_backend, name):
    from structax.backends import by_name

    kernel = by_name(autodiff_backend.name).kernels
    lanes = autodiff_backend.array(np.array([VALID, [0, 0, 1]]))
    rows = np.stack([X, X[::-1]])

    def total(x, i):
        return INDEX_KERNELS[name](kernel, x, i).sum()

    if autodiff_backend.name == "jax":
        vmap, grad = jax.vmap, jax.grad
    else:
        torch = pytest.importorskip("torch")
        vmap, grad = torch.func.vmap, torch.func.grad
    x = autodiff_backend.array(rows)
    batched = vmap(grad(total))(x, lanes)
    step = 1e-6 * np.eye(3)
    for lane in range(2):

        def value(entries, lane=lane):
            return float(total(autodiff_backend.array(entries), lanes[lane]))

        slopes = [(value(rows[lane] + h) - value(rows[lane] - h)) / 2e-6 for h in step]
        assert_close(batched[lane], np.array(slopes), rtol=1e-7, atol=1e-7)


# The action of each operator overflows, so a discarded term must not be applied.
LARGE = np.array([2.0**126, 1.0], np.float32)
OVERFLOWING = {
    "product": lambda i, d: stx.permutation(i) @ stx.diag(d),
    "sparse": lambda i, d: stx.sparse(d, i, i, (2, 2)),
    "factored": lambda i, d: stx.factor(stx.diag(d)),
}
DISCARDING = {
    "imaginary": lambda a, x: a.imag @ x,
    "difference": lambda a, x: (a - a) @ x,
    "restored": lambda a, x: (stx.identity(2, dtype=np.dtype("float32")) + a - a) @ x,
}


@pytest.mark.parametrize("source", OVERFLOWING)
@pytest.mark.parametrize("name", DISCARDING)
def test_a_discarded_term_is_not_applied(float64_backend, source, name):
    array = float64_backend.array
    x = np.array([4.0, 5.0], np.float32)
    a = OVERFLOWING[source](array(np.array([0, 1])), array(LARGE))
    answer = stx.results(DISCARDING[name](a, array(x)), limits=FREE)
    assert np.all(to_host_array(answer.ok))
    np.testing.assert_array_equal(to_host_array(answer.value), x if name == "restored" else 0 * x)


@pytest.mark.parametrize("source", ["product", "sparse", "factored"])
@pytest.mark.parametrize("name", DISCARDING)
def test_a_discarded_term_has_zero_gradients(autodiff_backend, source, name):
    array = autodiff_backend.array
    x, d, i = array(np.array([4.0, 5.0], np.float32)), array(LARGE), array(np.array([0, 1]))

    def total(x, d):
        a = OVERFLOWING[source](i, d)
        return stx.compute(DISCARDING[name](a, x), limits=FREE).sum()

    if autodiff_backend.name == "jax":
        gradients = jax.jit(jax.grad(total, (0, 1)))(x, d)
    else:
        torch = pytest.importorskip("torch")
        inputs = x.requires_grad_(), d.requires_grad_()
        gradients = torch.autograd.grad(
            total(*inputs), inputs, allow_unused=True, materialize_grads=True
        )
    slope = 1.0 if name == "restored" else 0.0
    np.testing.assert_array_equal(to_host_array(gradients[0]), [slope, slope])
    np.testing.assert_array_equal(to_host_array(gradients[1]), [0, 0])


@pytest.mark.parametrize("mode", MODES, ids=str)
def test_an_imaginary_part_plans_for_every_jax_execution_mode(mode):
    rules = stx.api.default_rules
    rules = rules.with_kernels(rules.kernels, mode=mode)

    def total(x, indices):
        return jnp.sum(stx.compute(stx.permutation(indices).imag @ x, rules=rules, limits=FREE))

    lanes = jnp.array([VALID, *INVALID.values()])
    gradients = jax.jit(jax.vmap(jax.grad(total), (None, 0)))(jnp.array(X), lanes)
    np.testing.assert_array_equal(gradients[0], np.zeros(3))
    assert np.isnan(gradients[1:]).all()


def test_checkpoints_keep_the_checks_of_a_zero_map(float64_backend, tmp_path):
    from structax.serialization import load_operator, save_operator

    array = float64_backend.array
    for indices, valid in ((VALID, True), ([0, 0, 1], False)):
        zero = stx.permutation(array(np.array(indices))).imag
        save_operator(zero, tmp_path / "zero.stx")
        loaded = load_operator(tmp_path / "zero.stx", backend="numpy")
        with stx.use_backend("numpy"):
            answer = stx.results(loaded @ X, limits=FREE)
        assert bool(np.all(to_host_array(answer.ok))) == valid


NONFINITE = {
    "nan": float("nan"),
    "inf": float("inf"),
    "complex nan": complex(float("nan"), 0),
    "complex inf": complex(1, float("inf")),
}
ERASED = {"imaginary": lambda p: p.imag, "difference": lambda p: p - p}


@pytest.mark.parametrize("name", ERASED)
@pytest.mark.parametrize("weight", NONFINITE.values(), ids=NONFINITE.keys())
def test_a_nonfinite_literal_weight_of_a_zero_map_is_not_discarded(float64_backend, name, weight):
    array = float64_backend.array
    x = array(X)
    for zero in (ERASED[name](stx.permutation(array(np.array(VALID)))), stx.dense(array(A)).imag):
        answer = stx.results((weight * zero + stx.diag(x)) @ x)
        assert np.all(to_host_array(answer.status) == int(stx.Status.UNRESOLVED))
        assert np.isnan(to_host_array(answer.value)).all()


@pytest.mark.parametrize("name", ERASED)
@pytest.mark.parametrize("weight", [0, -2.5, 1 + 2j, 10**400], ids=["0", "-2.5", "1+2j", "10**400"])
def test_a_finite_literal_weight_of_a_zero_map_is_discarded(float64_backend, name, weight):
    array = float64_backend.array
    x = array(X)
    for indices, valid in ((VALID, True), ([0, 0, 1], False)):
        zero = ERASED[name](stx.permutation(array(np.array(indices))))
        answer = stx.results((weight * zero + stx.diag(x)) @ x)
        if valid:
            assert np.all(to_host_array(answer.ok))
            assert_close(answer.value, X * X, rtol=1e-15, atol=0)
        else:
            assert_violated(answer)


@invalid
def test_factor_of_an_unshifted_zero_weight_recovers(float64_backend, indices):
    array = float64_backend.array

    def factored(picks):
        p = stx.permutation(array(np.array(picks)))
        return stx.factor(0 * p + stx.dense(array(A), stx.positive_definite))

    failed, valid = factored(indices), factored(VALID)
    assert int(failed.status) == stx.Status.VIOLATED and int(valid.status) == stx.Status.OK
    recovered = stx.recover(failed, valid)
    assert int(recovered.status) == stx.Status.OK
    # The first entry of the solution is exactly zero.
    answer = stx.compute(stx.solve(recovered, array(X)))
    assert_close(answer, np.linalg.solve(A, X), rtol=1e-12, atol=1e-14)


def test_a_discarded_inverse_still_checks_its_domain():
    with stx.use_backend("numpy"):
        singular = stx.dense(np.diag([1.0, 0.0]))
        assert not stx.results(stx.inv(singular).imag @ np.ones(2)).ok


def test_an_unchecked_operator_leaves_the_plain_zero_map():
    a = stx.dense(A)
    for zero in (a.imag, stx.identity(3).imag, stx.diag(X).imag):
        assert type(zero) is Zero


def test_a_zero_map_keeps_only_the_parts_with_checks():
    p = stx.permutation(np.array(VALID))
    zero = (p @ stx.linear(lambda v: v, (3, 3), np.dtype(float)) @ stx.dense(A)).imag
    (part,) = zero.source
    assert isinstance(zero, Zero) and type(part) is type(p) and part.indices is p.indices


@pytest.mark.parametrize("limits", [FREE, stx.Limits()])
def test_checked_zero_preserves_structured_solves(float64_backend, limits):
    from structax import curvature

    array = float64_backend.array
    x = array(np.arange(1.0, 5.0))
    d, e = stx.diag(x), stx.diag(x + 1)
    u, eye = x[:, None], array(np.eye(2))
    small = stx.diag(x[:2])
    for indices, valid in (([1, 0, 3, 2], True), ([1, 0, 3, 3], False)):
        p = stx.permutation(array(np.array(indices)))
        zero = p - p
        for operator, expected in (
            (2 * d + zero, np.full(4, 0.5)),
            (d + e + zero, x / (2 * x + 1)),
            (d + e + 0 * p, x / (2 * x + 1)),
            (d + e + p.imag, x / (2 * x + 1)),
            (2 * stx.circulant(x) + zero, [0.5, 0, 0, 0]),
            (d + stx.low_rank(u, u) + zero, np.full(4, 1 / 11)),
            (stx.kron_sum(small, small) + zero, [0.5, 2 / 3, 1, 1]),
            (curvature.kfac(eye, eye, damping=1) + zero, x / 2),
            (d + zero + stx.stop_gradient(d), np.full(4, 0.5)),
        ):
            answer = stx.results(stx.solve(operator, x), limits=limits)
            if valid:
                assert answer.ok
                assert_close(answer.value, expected, rtol=1e-12, atol=1e-12)
            else:
                assert_violated(answer)


def test_checked_zero_keeps_wider_dtype_and_stored_status(float64_backend):
    array = float64_backend.array
    x = array(X.astype(np.float32))
    i = array(np.array(VALID))
    sparse = stx.sparse(array(X), i, i, (3, 3))
    zero = sparse - sparse
    assert stx.kron(stx.diag(x), zero).dtype == np.dtype(np.float64)
    answer = stx.results((2 * stx.diag(x) + zero) @ x, limits=FREE)
    assert to_host_array(answer.value).dtype == np.float64
    assert_close(answer.value, 2 * X**2, rtol=0, atol=0)
    failed = guard_operator(stx.identity(3), array(np.int32(stx.Status.VIOLATED)))
    for extra in (failed.imag, failed - failed):
        assert_violated(stx.results(stx.solve(2 * stx.diag(x) + extra, x), limits=FREE))


def test_checked_zero_kronecker_preserves_both_factors(float64_backend):
    array = float64_backend.array
    p = stx.permutation(array(np.array(VALID)))
    bad = stx.permutation(array(np.array(INVALID["above"])))
    guarded = guard_operator(stx.identity(3), array(np.int32(stx.Status.UNRESOLVED)))
    for left, right, code in (
        (p - p, stx.identity(4), stx.Status.OK),
        (stx.identity(4), bad - bad, stx.Status.VIOLATED),
        (p - p, bad, stx.Status.VIOLATED),
        (guarded, p - p, stx.Status.UNRESOLVED),
    ):
        zero = stx.kron(left, right)
        assert isinstance(zero, CheckedZero)
        answer = stx.results(zero @ array(np.ones(zero.shape[1])), limits=FREE)
        assert int(answer.status) == code
        if code == stx.Status.OK:
            np.testing.assert_array_equal(to_host_array(answer.value), 0)


def test_checked_zero_kronecker_still_checks_inverse_domain():
    with stx.use_backend("numpy"):
        p = stx.permutation(np.array(VALID))
        inverse = stx.inv(stx.diag(np.array([1.0, 0.0])))
        assert not stx.results(stx.kron(p - p, inverse) @ np.ones(6)).ok


@pytest.mark.parametrize("limits", [FREE, stx.Limits()])
def test_checked_zero_woodbury_gradient(limits):
    def loss(x):
        p = stx.permutation(jnp.array(VALID, dtype=jnp.int32))
        a = stx.diag(x) + stx.low_rank(x[:, None], x[:, None]) + (p - p)
        return stx.compute(stx.solve(a, x), limits=limits).sum()

    x = jnp.array(X)
    expected = -len(x) / (1 + x.sum()) ** 2
    np.testing.assert_allclose(jax.grad(loss)(x), jnp.full_like(x, expected))
    np.testing.assert_allclose(jax.jvp(loss, (x,), (x,))[1], expected * x.sum())


@pytest.mark.parametrize("case", ["nan", "inf", "logm", "sqrtm", "inv_sqrtm"])
def test_checked_zero_kronecker_checks_partner(float64_backend, case):
    array = float64_backend.array
    p = stx.permutation(array(np.array([1, 0])))
    if case in ("nan", "inf"):
        partner = stx.diag(array(np.array([float(case), 1.0])))
        expected = stx.Status.UNRESOLVED
    else:
        partner = getattr(stx.linalg, case)(stx.diag(array(np.array([-1.0, 1.0]))))
        expected = stx.Status.VIOLATED
    for factors in ((p - p, partner), (partner, p - p)):
        answer = stx.results(stx.kron(*factors) @ array(np.ones(4)))
        assert int(answer.status) == expected


@pytest.mark.parametrize("limits", [FREE, stx.Limits()])
@pytest.mark.parametrize(
    "diagonal,power,reverse",
    [
        ([1 + 0.3j, 0.2 + 1j], 3, False),
        ([1 + 1j, 2 - 1j, 3], 3, False),
        (X, 4, False),
        (X, 4, True),
    ],
)
def test_checked_zero_kronecker_powers(float64_backend, limits, diagonal, power, reverse):
    array = float64_backend.array
    p = stx.permutation(array(np.array([1, 0, 2][: len(diagonal)])))

    def slogdet(d):
        eye = stx.identity(4)
        if reverse:
            a = stx.kron(eye, stx.diag(d)) + stx.kron(eye, p - p)
        else:
            a = stx.kron(stx.diag(d), eye) + stx.kron(p - p, eye)
        product = a @ a @ a
        return stx.compute(stx.slogdet(product @ a if power == 4 else product), limits=limits)

    d = array(np.array(diagonal))
    sign, logabs = np.linalg.slogdet(np.diag(diagonal))
    expected = sign ** (4 * power), 4 * power * logabs
    assert_close(slogdet(d), expected, rtol=1e-12, atol=1e-12)
    if float64_backend.name == "jax":
        np.testing.assert_allclose(jax.grad(lambda x: slogdet(x)[1])(d), 4 * power / d)


def test_checked_zero_kronecker_cubed_logdet_gradient():
    def logdet(d):
        p = stx.permutation(jnp.array(VALID))
        eye = stx.identity(4)
        a = stx.kron(stx.diag(d), eye) + stx.kron(p - p, eye)
        return stx.compute(stx.slogdet(a @ a @ a), limits=FREE)[1]

    d = jnp.array(X)
    np.testing.assert_allclose(logdet(d), 12 * jnp.log(d).sum())
    np.testing.assert_allclose(jax.grad(logdet)(d), 12 / d)
