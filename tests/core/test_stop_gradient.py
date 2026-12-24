"""A stopped tree keeps its structure and values and carries no derivative."""

import subprocess
import sys
from collections import OrderedDict, UserDict
from types import MappingProxyType
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from support.arrays import to_host_array

import structax as stx
from structax.fields import array_leaves
from structax.result import worst_status

PD = stx.positive_definite
D, B = np.array([2.0, 3.0]), np.array([1.0, 1.0])


class Pair(NamedTuple):
    first: object
    second: object


def _system(x):
    return stx.diag(x, PD)


def _handle(x):
    xp = jnp if isinstance(x, jax.Array) else pytest.importorskip("torch")
    return stx.factor(stx.dense(xp.diag(x), PD), for_queries=(stx.solve, stx.logdet))


def _online(x):
    xp = jnp if isinstance(x, jax.Array) else pytest.importorskip("torch")
    covariance = stx.dense(xp.diag(0 * x + 1), PD)
    return stx.distributions.Gaussian.from_covariance(covariance, mean=x).online()


# Build from the coefficient, then read something that depends on it.
CASES = {
    "array": (lambda x: x**2, lambda x: x),
    "operator": (_system, lambda K: stx.compute(stx.logdet(K))),
    "factored": (_handle, lambda F: stx.compute(stx.logdet(F))),
    "result": (lambda x: stx.results(stx.solve(_system(x), x**2)), lambda r: r.value),
    "gaussian": (
        lambda x: stx.distributions.Gaussian.from_covariance(_system(x), mean=x),
        lambda g: g.mean() + g.variance(),
    ),
    "online": (_online, lambda s: s.mean()),
    "nested": (
        lambda x: {"a": [x**2, None, 3], "b": (_system(x), Pair(x, "name"))},
        lambda t: t["a"][0] + stx.compute(stx.logdet(t["b"][0])) + t["b"][1].first,
    ),
}


def _gradient(backend, function, x):
    if backend.name == "jax":
        return jax.grad(function)(x)
    import torch

    return torch.func.grad(function)(x)


@pytest.mark.parametrize("name", CASES)
def test_reverse_derivative_is_cut_and_values_are_kept(autodiff_backend, name):
    build, read = CASES[name]
    x = autodiff_backend.array(D)

    def live(x):
        return read(build(x)).sum()

    def stopped(x):
        return (read(stx.stop_gradient(build(x))) * x).sum()

    assert np.abs(to_host_array(_gradient(autodiff_backend, live, x))).max() > 0.1
    value = to_host_array(read(build(x)))
    np.testing.assert_allclose(
        to_host_array(_gradient(autodiff_backend, stopped, x)), np.broadcast_to(value, 2)
    )


@pytest.mark.parametrize("name", CASES)
def test_forward_tangents_are_cut(autodiff_backend, name):
    build, read = CASES[name]
    x = autodiff_backend.array(D)

    def run(x):
        return read(stx.stop_gradient(build(x))).sum() + x.sum()

    if autodiff_backend.name == "jax":
        tangent = jax.jvp(run, (x,), (jnp.ones(2),))[1]
    else:
        import torch

        tangent = torch.func.jvp(run, (x,), (torch.ones_like(x),))[1]
    np.testing.assert_allclose(to_host_array(tangent), 2.0)


def test_every_nesting_level_is_cut(autodiff_backend):
    x = autodiff_backend.array(D)

    def loss(x):
        K = stx.stop_gradient(_system(x))
        return (stx.compute(stx.logdet(K)) * x**2).sum()

    if autodiff_backend.name == "jax":
        hessian = jax.hessian(loss)(x)
        mapped = jax.vmap(jax.grad(loss))(jnp.stack([x, 2 * x]))
        compiled = jax.jit(jax.grad(loss))(x)
    else:
        import torch

        hessian = torch.func.jacfwd(torch.func.grad(loss))(x)
        mapped = torch.func.vmap(torch.func.grad(loss))(torch.stack([x, 2 * x]))
        compiled = torch.func.grad(loss)(x)
    logdet = np.log(D).sum()
    np.testing.assert_allclose(to_host_array(hessian), 2 * logdet * np.eye(2), atol=1e-12)
    expected = [2 * D * logdet, 4 * D * np.log(2 * D).sum()]
    np.testing.assert_allclose(to_host_array(mapped), expected)
    np.testing.assert_allclose(to_host_array(compiled), expected[0])


def test_only_the_stopped_occurrence_is_constant(autodiff_backend):
    d = autodiff_backend.array(D)

    def run(d):
        return stx.compute(stx.solve(stx.stop_gradient(stx.diag(d)), d)).sum()

    np.testing.assert_allclose(to_host_array(run(d)), 2.0)
    np.testing.assert_allclose(to_host_array(_gradient(autodiff_backend, run, d)), 1 / D)

    def both(d):
        stopped, live = stx.stop_gradient(d), d
        return (stopped * live).sum()

    np.testing.assert_allclose(to_host_array(_gradient(autodiff_backend, both, d)), D)


def test_aliases_pass_one_barrier(autodiff_backend):
    x = autodiff_backend.array(np.eye(2))
    K = stx.dense(x, PD)
    first, second, array = stx.stop_gradient((K, stx.kron(K, K), x))
    assert array_leaves((first, second, array)) == (first.matrix,)
    assert array is first.matrix

    F = _handle(autodiff_backend.array(D))
    kept = stx.stop_gradient(F)
    before, after = array_leaves(F), array_leaves(kept)
    assert type(kept) is type(F) and len(before) == len(after)
    assert kept.properties == F.properties
    plan = stx.plan((stx.solve(kept, autodiff_backend.array(B)), stx.logdet(kept)))
    assert not plan.factorizations


def test_a_factor_handle_stops_one_use_without_a_second_cholesky(autodiff_backend):
    a = autodiff_backend.array(np.array([[3.0, 0.5], [0.5, 2.0]]))
    b = autodiff_backend.array(B)

    def loss(a):
        F = stx.factor(stx.dense(a, PD), for_queries=(stx.solve, stx.logdet))
        x, logdet = stx.compute((stx.solve(F, b), stx.logdet(stx.stop_gradient(F))))
        return (b * x).sum() + logdet

    with stx.api.record_plans() as recording:
        gradient = _gradient(autodiff_backend, loss, a)
    x = np.linalg.solve(to_host_array(a), B)
    np.testing.assert_allclose(to_host_array(gradient), -np.outer(x, x), atol=1e-12)
    assert not recording.duplicate_factorizations


def test_structure_statuses_literals_and_nans_are_kept(backend):
    value = backend.array(np.array([np.nan, 2.0]))
    status = backend.array(np.array([3, 0]))
    answer = stx.Result(
        value, status, stx.Diagnostics(iterations=status, origin="here"), status_axes=("batch",)
    )
    tree = OrderedDict(z=answer, a=[None, True, 2, 1.5, 2j, "x", b"y", stx.Status.VIOLATED])
    stopped = stx.stop_gradient(tree)
    assert type(stopped) is OrderedDict and list(stopped) == ["z", "a"]
    assert stopped["a"] == tree["a"]
    kept = stopped["z"]
    assert kept.status is status and kept.diagnostics.iterations is status
    assert kept.status_axes == ("batch",) and kept.diagnostics.origin == "here"
    np.testing.assert_array_equal(to_host_array(kept.value), [np.nan, 2.0])
    assert int(worst_status(stopped)) == stx.Status.VIOLATED


def test_numpy_trees_are_returned_unchanged():
    with stx.use_backend("numpy"):
        tree = {"K": stx.dense(np.eye(2), PD), "x": [np.ones(2), np.float32(1)]}
        assert stx.stop_gradient(tree) is tree


def test_native_tree_definition_is_kept(autodiff_backend):
    if autodiff_backend.name == "jax":
        flatten, unflatten = jax.tree.flatten, jax.tree.unflatten
    else:
        torch = pytest.importorskip("torch")
        flatten = torch.utils._pytree.tree_flatten

        def unflatten(tree, leaves):
            return tree.unflatten(leaves)

    x = autodiff_backend.array(D)
    for build, _ in CASES.values():
        node = build(x)
        leaves, tree = flatten(node)
        assert flatten(stx.stop_gradient(node))[1] == tree
        # A native reconstruction records its slots. An emptied slot must stay one.
        rebuilt = unflatten(tree, leaves)
        assert flatten(stx.stop_gradient(rebuilt))[1] == tree
    leaves, tree = flatten(CASES["online"][0](x))
    partial = unflatten(tree, [leaves[0], *[None] * (len(leaves) - 1)])
    assert flatten(stx.stop_gradient(partial))[1] == flatten(partial)[1]


def test_online_state_keeps_its_carry_type_across_a_scan():
    h = jnp.array([[1.0, 2.0], [0.3, -1.0], [0.4, 0.2]])
    y = jnp.array([1.0, 2.0, 3.0])
    prior = stx.distributions.Gaussian.from_covariance(stx.dense(jnp.eye(2)), mean=jnp.zeros(2))

    def run(scale, stop):
        def step(state, data):
            row, value = data
            if stop:
                state = stx.stop_gradient(state)
            state = state.condition(stx.dense(row[None]), (scale * value)[None], noise=1.0)
            return state, state.mean()

        return jax.lax.scan(step, prior.online(), (h, y))[1][-1].sum()

    np.testing.assert_allclose(run(1.0, True), run(1.0, False))
    # The last observation alone still moves the final mean.
    before = prior.online()
    for row, value in zip(h[:2], y[:2]):
        before = before.condition(stx.dense(row[None]), value[None], noise=1.0)

    def last(scale):
        return before.condition(stx.dense(h[2:]), scale * y[2:], noise=1.0).mean().sum()

    np.testing.assert_allclose(jax.grad(run)(1.0, True), jax.grad(last)(1.0), rtol=1e-6)
    assert abs(jax.grad(run)(1.0, False) - jax.grad(run)(1.0, True)) > 0.1


def test_typed_jax_keys_and_integers_pass_through():
    key, index = jax.random.key(0), jnp.arange(3)
    assert stx.stop_gradient((key, index))[0] is key
    assert stx.stop_gradient((key, index))[1] is index


@pytest.mark.parametrize("whole", [False, True])
def test_pending_questions_are_refused(autodiff_backend, whole):
    d = autodiff_backend.array(D)
    query = stx.solve(stx.diag(d), d)
    with pytest.raises(TypeError, match=r"solve\(stop_gradient\(K\), b\)"):
        stx.stop_gradient(query if whole else [query])
    batch = stx.batch(lambda d: stx.logdet(stx.diag(d)), autodiff_backend.array(np.ones((2, 2))))
    with pytest.raises(TypeError, match="arrays before stx.batch"):
        stx.stop_gradient(batch if whole else {"q": batch})


@pytest.mark.parametrize("wrap", [lambda d: d, stx.diag], ids=["slice", "operator"])
def test_batch_slices_are_refused(autodiff_backend, wrap):
    rows = autodiff_backend.array(np.ones((3, 2)))

    def build(d):
        stx.stop_gradient(wrap(d))
        return stx.logdet(stx.diag(d))

    with pytest.raises(TypeError, match="arrays before stx.batch"):
        stx.batch(build, rows)
    stopped = stx.batch(lambda d: stx.logdet(stx.diag(d)), stx.stop_gradient(rows))
    np.testing.assert_allclose(to_host_array(stx.compute(stopped)), np.zeros(3))


@pytest.mark.parametrize(
    "leaf", [object(), lambda x: x, np.array([None])], ids=["object", "function", "object-array"]
)
def test_opaque_leaves_are_refused(leaf):
    with pytest.raises(TypeError, match="cannot see the arrays inside"):
        stx.stop_gradient([jnp.ones(2), leaf])


@pytest.mark.torch
def test_mixed_frameworks_and_modules_are_refused():
    torch = pytest.importorskip("torch")
    with pytest.raises(TypeError, match="mix JAX and PyTorch"):
        stx.stop_gradient((jnp.ones(2), torch.ones(2)))
    with pytest.raises(TypeError, match="inside a Linear"):
        stx.stop_gradient({"model": torch.nn.Linear(2, 2)})


@pytest.mark.torch
@pytest.mark.parametrize("order", ["torch-first", "structax-first", "backend-first"])
@pytest.mark.parametrize("jax_loaded", [False, True])
def test_first_torch_record_of_a_process_is_a_container(order, jax_loaded):
    pytest.importorskip("torch")
    imports = {
        "torch-first": "import torch\nimport structax as stx",
        "structax-first": "import structax as stx\nimport torch",
        "backend-first": """
import numpy as np
import structax as stx
with stx.use_backend("numpy"):
    stx.diag(np.ones(2))
import torch""",
    }[order]
    source = f"""
import sys
{"import jax" if jax_loaded else ""}
{imports}
from torch.utils import _pytree as pt

a = torch.eye(2, requires_grad=True)
answer = stx.Result(a, stx.Status.OK, stx.Diagnostics())
assert pt.tree_leaves(answer)[0] is a
K = stx.dense(a, stx.positive_definite)
assert len(pt.tree_leaves(K)) == 1 and pt.tree_leaves(K)[0] is a
detached = pt.tree_map_only(torch.Tensor, torch.Tensor.detach, K)
assert not detached.matrix.requires_grad
stopped = stx.stop_gradient(K)
assert type(stopped) is type(K) and stopped.properties == K.properties
assert a.requires_grad and not stopped.matrix.requires_grad
# A family loaded later joins the registry before any computation.
wave = stx.structures.wavelet(4)
assert pt.tree_leaves(wave) == []
assert ("jax" in sys.modules) is {jax_loaded}
"""
    subprocess.run([sys.executable, "-c", source], check=True, timeout=120)


def test_cold_import_loads_no_framework():
    source = """
import sys
import structax as stx
stx.stop_gradient
assert not {"jax", "torch", "structax.backends"} & sys.modules.keys()
"""
    subprocess.run([sys.executable, "-c", source], check=True, timeout=120)


class _Tuple(tuple):
    pass


class _Dict(dict):
    pass


UNREGISTERED = {
    "mappingproxy": lambda x: MappingProxyType({"d": x}),
    "userdict": lambda x: UserDict(d=x),
    "dict-subclass": lambda x: _Dict(d=x),
    "tuple-subclass": lambda x: _Tuple((x,)),
    "nested": lambda x: (x, _Tuple(([x],))),
}


@pytest.mark.parametrize("name", UNREGISTERED)
@pytest.mark.parametrize("backend", ["jax", pytest.param("torch", marks=pytest.mark.torch)])
def test_unregistered_containers_of_arrays_are_refused(backend, name):
    """Nothing can rebuild them, so returning one would keep its live arrays."""
    build = UNREGISTERED[name]

    def total(x):
        tree = stx.stop_gradient(build(x))
        while not hasattr(tree, "dtype"):
            tree = tree["d"] if hasattr(tree, "keys") else tree[-1]
        return tree.sum()

    if backend == "jax":
        x = jnp.ones(2)
        runs = (
            lambda: jax.grad(total)(x),
            lambda: jax.jvp(total, (x,), (x,)),
            lambda: total(x),
        )
    else:
        torch = pytest.importorskip("torch")
        x = torch.ones(2, dtype=torch.float64)
        runs = (
            lambda: total(x.clone().requires_grad_()).backward(),
            lambda: torch.func.grad(total)(x),
            lambda: torch.func.jvp(total, (x,), (x,)),
            lambda: total(x),
        )
    for run in runs:
        with pytest.raises(TypeError, match="register it as a PyTree"):
            run()


@pytest.mark.parametrize("name", UNREGISTERED)
def test_unregistered_containers_of_constants_are_unchanged(name):
    tree = UNREGISTERED[name](np.ones(2))
    assert stx.stop_gradient(tree) is tree
