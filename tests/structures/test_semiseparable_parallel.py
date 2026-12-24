"""Device-aware diagonal recurrences against explicit dense matrices."""

import importlib
import subprocess
import sys

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from support.arrays import assert_close
from support.cases import representative_cases

import structax as stx
from structax.backends import jax_parallel, use_backend

scans_backend = importlib.import_module("structax.backends.scans")

LIMITS = stx.Limits(max_dense_entries=0)


@pytest.fixture(autouse=True)
def jax_cpu_device():
    with jax.default_device(jax.devices("cpu")[0]):
        yield


@pytest.fixture
def scans(monkeypatch):
    lengths = []
    original = jax.lax.associative_scan

    def record(combine, arrays, *args, **kwargs):
        lengths.append(jax.tree.leaves(arrays)[0].shape[0])
        return original(combine, arrays, *args, **kwargs)

    monkeypatch.setattr(jax.lax, "associative_scan", record)
    return lengths


def _entries(n, rank, dtype, diagonal=True, seed=17):
    rng = np.random.default_rng(seed)

    def array(shape):
        values = rng.normal(size=shape)
        if np.dtype(dtype).kind == "c":
            values = values + 0.5j * rng.normal(size=shape)
        return values.astype(dtype)

    d = 2 + array((n,)) / 10
    u, v = (array((n, rank)) / 6 for _ in range(2))
    a = 0.5 + array((max(n - 1, 0), rank)) / 8 if diagonal else None
    if a is not None:
        a[::5, ::2] = 0
    return d, u, v, a, array((n, 3))


def _strict(u, v, a, *, lower):
    n = u.shape[0]
    result = np.zeros((n, n), dtype=u.dtype)
    for j in range(n):
        state = v[j]
        rows = range(j + 1, n) if lower else range(j - 1, -1, -1)
        for i in rows:
            if a is not None:
                state = a[i - 1 if lower else i] * state
            result[i, j] = u[i] @ state
    return result


def _operator(kind, entries, chunk_size, array=jnp.asarray):
    d, u, v, a, _ = entries
    lower = kind != "upper"
    side = _strict(u, v, a, lower=lower)
    kwargs = {"chunk_size": chunk_size}

    def convert(*values):
        return tuple(array(x) if x is not None else None for x in values)

    if kind == "causal":
        operator = stx.state_space.causal_state_space(*convert(a, v, u, d), **kwargs)
        side += np.diag(np.sum(u * v, axis=1))
    elif kind in ("lower", "upper"):
        operator = stx.state_space.semiseparable_triangular(
            *convert(d, u, v, a), lower=lower, **kwargs
        )
    elif kind == "mirrored":
        d = d.real.astype(d.dtype)
        operator = stx.state_space.semiseparable(
            *convert(d, u, v), transitions=None if a is None else array(a), **kwargs
        )
        side += side.conj().T
    else:
        _, p, q, t, _ = _entries(len(d), u.shape[1] + 1, d.dtype, a is not None, seed=18)
        upper_u, upper_v, upper_transitions = convert(p, q, t)
        operator = stx.state_space.semiseparable(
            *convert(d, u, v),
            transitions=None if a is None else array(a),
            upper_u=upper_u,
            upper_v=upper_v,
            upper_transitions=upper_transitions,
            **kwargs,
        )
        side += _strict(p, q, t, lower=False)
    return operator, np.diag(d) + side


@pytest.mark.slow
@pytest.mark.parametrize("chunk_size", [None, 3])
@pytest.mark.parametrize(
    "kind,dtype,diagonal",
    [
        ("causal", np.float64, True),
        ("lower", np.complex128, False),
        ("upper", np.float32, True),
        ("mirrored", np.complex64, True),
        ("asymmetric", np.complex128, True),
        ("asymmetric", np.float64, False),
    ],
)
def test_actions_match_sequential_and_dense(kind, dtype, diagonal, chunk_size, monkeypatch, scans):
    tolerance = 32 * np.finfo(dtype).eps
    entries = _entries(11, 4, dtype, diagonal)
    op, matrix = _operator(kind, entries, chunk_size)
    rhs = jnp.asarray(entries[-1])

    def actions(op, rhs):
        return tuple(
            leaf.matvec(x) for leaf in (op, op.T, op.H, op.conj()) for x in (rhs[:, 0], rhs)
        )

    monkeypatch.setattr(scans_backend, "use_parallel_scan", lambda *_: False)
    sequential = jax.jit(lambda a, b: actions(a, b))(op, rhs)
    assert not scans
    monkeypatch.setattr(scans_backend, "use_parallel_scan", lambda *_: True)
    parallel = jax.jit(lambda a, b: actions(a, b))(op, rhs)
    expected = (
        a @ x
        for a in (matrix, matrix.T, matrix.conj().T, matrix.conj())
        for x in (entries[-1][:, 0], entries[-1])
    )
    for actual, serial, dense in zip(parallel, sequential, expected, strict=True):
        assert_close(actual, dense, rtol=tolerance, atol=tolerance)
        assert_close(actual, serial, rtol=tolerance, atol=tolerance)
    assert set(scans) == {11 if chunk_size is None else 4}


@pytest.mark.slow
@pytest.mark.parametrize(
    "n,rank,chunk_size,diagonal",
    [
        (0, 0, None, True),
        (0, 4, 3, False),
        (1, 4, None, True),
        (2, 1, None, False),
        (63, 1, 3, True),
        (64, 0, None, True),
        (64, 4, None, True),
        (65, 1, None, False),
        (130, 4, 3, True),
    ],
)
def test_edge_sizes(n, rank, chunk_size, diagonal, monkeypatch, scans):
    tolerance = 32 * np.finfo(np.float64).eps
    entries = _entries(n, rank, np.float64, diagonal)
    op, matrix = _operator("causal", entries, chunk_size)
    rhs = jnp.asarray(entries[-1])
    monkeypatch.setattr(scans_backend, "use_parallel_scan", lambda *_: False)
    sequential = op.matvec(rhs)
    monkeypatch.setattr(scans_backend, "use_parallel_scan", lambda *_: True)
    parallel = op.matvec(rhs)
    assert_close(parallel, matrix @ entries[-1], rtol=tolerance, atol=tolerance)
    assert_close(parallel, sequential, rtol=tolerance, atol=tolerance)
    assert bool(scans) == (n > 1 and rank > 0)


@pytest.mark.slow
@pytest.mark.parametrize("chunk_size", [None, 2])
def test_device_gating(chunk_size, monkeypatch, scans):
    tolerance = 32 * np.finfo(np.float64).eps
    threshold = jax_parallel._MIN_PARALLEL_SIZE
    multiplier = chunk_size or 1
    for on_accelerator in (False, True):
        if on_accelerator:
            monkeypatch.setattr(jax_parallel, "_on_cpu", lambda _: False)
        for count in (threshold - 1, threshold):
            entries = _entries(count * multiplier, 1, np.float64)
            op, matrix = _operator("causal", entries, chunk_size)
            rhs = entries[-1][:, 0]
            assert_close(op.matvec(jnp.asarray(rhs)), matrix @ rhs, rtol=tolerance, atol=tolerance)
            assert set(scans) == ({threshold} if on_accelerator and count == threshold else set())


@pytest.mark.parametrize("step,state", [(1e200, 0.0), (1e-200, 1e200)])
def test_reassociated_products_outside_working_range(step, state, monkeypatch, scans):
    a = jnp.array([[1.0], [1.0], [step], [step], [0.0], [0.5], [0.5]])
    u = jnp.ones((8, 1))
    v = jnp.zeros_like(u).at[1, 0].set(state)
    op = stx.state_space.semiseparable_triangular(jnp.zeros(8), u, v, a)
    rhs = jnp.ones(8)
    monkeypatch.setattr(scans_backend, "use_parallel_scan", lambda *_: False)
    sequential = op.matvec(rhs)
    monkeypatch.setattr(scans_backend, "use_parallel_scan", lambda *_: True)
    result = jax.jit(lambda vector: op.matvec(vector))(rhs)
    assert scans
    assert np.all(np.isfinite(result))
    np.testing.assert_allclose(result, sequential, rtol=1e-15, atol=0)


@pytest.mark.slow
@pytest.mark.parametrize("parallel", [False, True])
@pytest.mark.parametrize("dtype,chunk_size", [(np.float64, None), (np.complex128, 3)])
def test_jax_transformations(dtype, chunk_size, parallel, monkeypatch, scans):
    tolerance = 32 * np.finfo(dtype).eps
    n = 9
    d, c, b, a, x = _entries(n, 2, dtype)
    args = tuple(map(jnp.asarray, (a, b, c, d, x)))
    rows = np.arange(n)
    between = (rows[:-1] >= rows[None, :, None]) & (rows[:-1] < rows[:, None, None])

    def dense(a, b, c, d, x):
        products = jnp.prod(jnp.where(between[..., None], a, 1), axis=2)
        entries = jnp.sum(c[:, None] * products * b[None, :], axis=2)
        g = jnp.tril(entries, k=-1) + jnp.diag(d + jnp.sum(c * b, axis=1))
        return g @ x

    def structured(a, b, c, d, x):
        op = stx.state_space.causal_state_space(a, b, c, d, chunk_size=chunk_size)
        return stx.compute(stx.apply(op, x), limits=LIMITS)

    if parallel:
        monkeypatch.setattr(scans_backend, "use_parallel_scan", lambda *_: True)
    else:
        monkeypatch.setattr(jax_parallel, "_on_cpu", lambda _: True)
    direction = tuple(jnp.full_like(x, 0.03) for x in args)
    for actual, expected in zip(
        jax.jvp(structured, args, direction), jax.jvp(dense, args, direction), strict=True
    ):
        assert_close(actual, expected, rtol=tolerance, atol=tolerance)
    assert_close(jax.jit(structured)(*args), dense(*args), rtol=tolerance, atol=tolerance)

    def gradient(function):
        def loss(*args):
            return jnp.real(jnp.vdot(x, function(*args)))

        return jax.grad(loss, argnums=tuple(range(len(args))))(*args)

    for actual, expected in zip(gradient(structured), gradient(dense), strict=True):
        assert_close(actual, expected, rtol=tolerance, atol=tolerance)
    batch = tuple(jnp.stack((value, value + delta)) for value, delta in zip(args, direction))
    assert_close(
        jax.vmap(structured)(*batch), jax.vmap(dense)(*batch), rtol=tolerance, atol=tolerance
    )
    assert bool(scans) == parallel


@pytest.mark.slow
@pytest.mark.parametrize("chunk_size", [None, 3])
def test_triangular_solve_and_cg_normal_equations(chunk_size, monkeypatch, scans):
    tolerance = 32 * np.finfo(np.float64).eps
    entries = _entries(17, 3, np.complex128)
    op, matrix = _operator("causal", entries, chunk_size)
    y = entries[-1][:, 0]
    monkeypatch.setattr(scans_backend, "use_parallel_scan", lambda *_: True)

    solved = stx.results(stx.solve(op, jnp.asarray(y)), limits=LIMITS)
    assert solved.ok and scans
    assert_close(solved.value, np.linalg.solve(matrix, y), rtol=tolerance, atol=tolerance)

    scans.clear()
    reg = 0.25
    normal = stx.assume(op.H @ op + reg * stx.identity(len(y)), stx.positive_definite)
    rhs = stx.results(stx.apply(op.H, jnp.asarray(y)), limits=LIMITS)
    assert rhs.ok
    scans.clear()
    method = stx.methods.CG(rtol=1e-13, max_iterations=50, preconditioner=None)
    solved = stx.results(stx.solve(normal, rhs.value, method=method), limits=LIMITS)
    assert solved.ok and scans
    gram = matrix.conj().T @ matrix + reg * np.eye(len(y))
    reference = np.linalg.solve(gram, matrix.conj().T @ y)
    np.testing.assert_allclose(solved.value, reference, rtol=2e-13, atol=2e-13)


def test_proof_is_attached_to_diagonal_apply():
    tolerance = 32 * np.finfo(np.float64).eps
    from structax.families.semiseparable.rules import apply_semiseparable_diagonal

    rule = apply_semiseparable_diagonal
    assert rule in stx.api.default_rules
    assert rule.proof == "Structax.Semiseparable.affine_scan_assoc"
    entries = _entries(5, 2, np.float64)
    operator, matrix = _operator("causal", entries, None)
    rhs = entries[-1][:, 0]
    rules = stx.api.default_rules.without("apply_leaf")
    query = stx.apply(operator, rhs)
    plan = stx.plan(query, limits=LIMITS, rules=rules)
    assert rule in plan.rules_used
    assert_close(plan(query), matrix @ rhs, rtol=tolerance, atol=tolerance)


@pytest.mark.parametrize("backend", ["numpy", "torch"])
@pytest.mark.parametrize("chunk_size,diagonal", [(None, True), (3, False)])
def test_other_cpu_backends(backend, chunk_size, diagonal, monkeypatch):
    tolerance = 32 * np.finfo(np.float64).eps

    def unavailable(*_):
        pytest.fail("non-JAX backend consulted the JAX device gate")

    monkeypatch.setattr(scans_backend, "use_parallel_scan", unavailable)
    if backend == "torch":
        array = pytest.importorskip("torch").from_numpy
    else:
        array = np.asarray
    with use_backend(backend):
        entries = _entries(65, 2, np.complex128, diagonal)
        op, matrix = _operator("asymmetric", entries, chunk_size, array)
        rhs = entries[-1]
        result = stx.results(stx.apply(op.H, array(rhs)), limits=LIMITS)
        assert result.ok
        assert_close(result.value, matrix.conj().T @ rhs, rtol=tolerance, atol=tolerance)


def test_numpy_scan_without_jax():
    completed = subprocess.run(
        [
            sys.executable,
            "-c",
            """
import sys

class WithoutJax:
    def find_spec(self, name, path=None, target=None):
        if name in ("jax", "jaxlib"):
            raise ModuleNotFoundError(name=name)

sys.meta_path.insert(0, WithoutJax())
import numpy as np
import structax as stx
from structax.backends import use_backend

with use_backend("numpy"):
    a = np.full((64, 1), 0.5)
    b = c = np.ones((65, 1))
    x = np.ones(65)
    expected = 2 - 0.5 ** np.arange(65)
    for block in (None, 3):
        op = stx.state_space.causal_state_space(a, b, c, chunk_size=block)
        result = stx.results(stx.apply(op, x))
        assert result.ok and isinstance(result.value, np.ndarray)
        np.testing.assert_allclose(result.value, expected, rtol=0, atol=2e-15)
assert "jax" not in sys.modules
""",
        ],
        capture_output=True,
        text=True,
    )
    assert completed.returncode == 0, completed.stderr


@pytest.mark.parametrize(
    *representative_cases(
        (
            "kind,dtype,diagonal",
            [
                ("causal", np.float64, True),
                ("lower", np.complex128, False),
                ("upper", np.float32, True),
                ("mirrored", np.complex64, True),
                ("asymmetric", np.complex128, True),
                ("asymmetric", np.float64, False),
            ],
        ),
        ("chunk_size", [None, 3]),
    )
)
def test_actions_match_sequential_and_dense_smoke(
    kind, dtype, diagonal, chunk_size, monkeypatch, scans
):
    test_actions_match_sequential_and_dense(kind, dtype, diagonal, chunk_size, monkeypatch, scans)


@pytest.mark.parametrize(
    *representative_cases(
        ("dtype,chunk_size", [(np.float64, None), (np.complex128, 3)]), ("parallel", [False, True])
    )
)
def test_jax_transformations_smoke(dtype, chunk_size, parallel, monkeypatch, scans):
    test_jax_transformations(dtype, chunk_size, parallel, monkeypatch, scans)


@pytest.mark.parametrize(
    *representative_cases(
        (
            "n,rank,chunk_size,diagonal",
            [
                (0, 0, None, True),
                (0, 4, 3, False),
                (1, 4, None, True),
                (2, 1, None, False),
                (63, 1, 3, True),
                (64, 0, None, True),
                (64, 4, None, True),
                (65, 1, None, False),
                (130, 4, 3, True),
            ],
        )
    )
)
def test_edge_sizes_smoke(n, rank, chunk_size, diagonal, monkeypatch, scans):
    test_edge_sizes(n, rank, chunk_size, diagonal, monkeypatch, scans)


@pytest.mark.parametrize(*representative_cases(("chunk_size", [None, 2])))
def test_device_gating_smoke(chunk_size, monkeypatch, scans):
    test_device_gating(chunk_size, monkeypatch, scans)


@pytest.mark.parametrize(*representative_cases(("chunk_size", [None, 3])))
def test_triangular_solve_and_cg_normal_equations_smoke(chunk_size, monkeypatch, scans):
    test_triangular_solve_and_cg_normal_equations(chunk_size, monkeypatch, scans)
