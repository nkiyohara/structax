import importlib

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from scipy.linalg import expm, toeplitz
from support.arrays import assert_close
from support.cases import representative_cases

import structax as stx
from structax.backends import use_backend
from structax.families.lti_state_space import (
    LTIStateSpace,
    bilinear_step,
    lti_state_space,
    zoh_step,
)
from structax.families.semiseparable import causal_state_space
from structax.operators import Diagonal, Sum, bounded, operators_in

RULES = stx.api.default_rules

FFT_RULES = RULES.without("apply_lti_scan", "lti_impulse_to_toeplitz")

LIMITS = stx.Limits(max_dense_entries=0)

ORIENTATIONS = {
    "plain": lambda a: a,
    "transpose": lambda a: a.T,
    "adjoint": lambda a: a.conj().T,
    "conjugate": lambda a: a.conj(),
}


def apply(query, rules=RULES):
    result = stx.results(query, rules=rules, limits=LIMITS)
    assert np.all(np.asarray(result.status) == stx.Status.OK)
    return result.value


def data(dtype, rank=0):
    rng = np.random.default_rng(403)

    def draw(shape):
        values = rng.normal(size=shape)
        if np.dtype(dtype).kind == "c":
            values = values + 1j * rng.normal(size=shape)
        return values.astype(dtype)

    n = 5
    lam = draw(n) / 8
    b, c = draw(n), draw(n) / 2
    u, v = draw((n, rank)) / 8, draw((n, rank)) / 8
    return lam, b, c, u, v


def standard_matrix(a, b, c, d, length):
    column = np.array([c @ np.linalg.matrix_power(a, t) @ b for t in range(length)])
    if length:
        column[0] += d
    return toeplitz(column, np.pad(column[:1], (0, max(0, length - 1))))


def spectrum_matrix(a, b, c_tilde, d, length):
    omega = np.exp(-2j * np.pi * np.arange(length) / length)
    unit = np.eye(a.shape[0])
    column = np.fft.ifft([d + c_tilde @ np.linalg.solve(unit - w * a, b) for w in omega])
    if not np.iscomplexobj(a) and not np.iscomplexobj(c_tilde):
        column = column.real
    return toeplitz(column, np.pad(column[:1], (0, max(0, length - 1))))


def orient(a, name):
    if name == "transpose":
        return a.T
    if name == "adjoint":
        return a.H
    if name == "conjugate":
        return a.conj()
    return a


@pytest.mark.slow
@pytest.mark.parametrize("dtype", [np.float64, np.complex128])
@pytest.mark.parametrize(
    "orientation",
    [
        pytest.param(name, marks=() if name in ("plain", "adjoint") else pytest.mark.slow)
        for name in ORIENTATIONS
    ],
)
def test_diagonal_scan_fft_and_causal_ssm(dtype, orientation):
    lam, b, c, _, _ = data(dtype)
    length, d = 11, 0.5
    t = lti_state_space(stx.diag(lam), b, c, length=length, d=d)
    truncated = lti_state_space(stx.diag(lam), b, c_tilde=c * (1 - lam**length), length=length, d=d)
    dense = ORIENTATIONS[orientation](standard_matrix(np.diag(lam), b, c, d, length))
    causal = causal_state_space(
        np.broadcast_to(lam, (length - 1, len(b))),
        np.broadcast_to(b, (length, len(b))),
        np.broadcast_to(c, (length, len(c))),
        d,
    )
    assert t.shape == dense.shape and t.dtype == np.dtype(dtype)
    assert t.norm_bound() >= np.linalg.norm(dense, ord=2)
    assert any(isinstance(part, Diagonal) for part in operators_in(t))
    t, truncated, causal = (orient(a, orientation) for a in (t, truncated, causal))
    for rhs in (
        jnp.arange(length, dtype=dtype),
        jnp.arange(2 * length, dtype=dtype).reshape(-1, 2),
    ):
        expected = dense @ rhs
        assert_close(t.matvec(rhs), expected, rtol=5e-13, atol=5e-13)
        assert_close(truncated.matvec(rhs), expected, rtol=5e-13, atol=5e-13)
        assert_close(causal.matvec(rhs), expected, rtol=5e-13, atol=5e-13)
        assert_close(
            apply(t @ rhs, RULES.without("query_lti_toeplitz")), expected, rtol=5e-13, atol=5e-13
        )
        assert_close(apply(t @ rhs, FFT_RULES), expected, rtol=5e-13, atol=5e-13)
        assert_close(apply(truncated @ rhs), expected, rtol=5e-13, atol=5e-13)
    assert_close(apply(stx.diagonal(t)), np.diag(dense), rtol=5e-13, atol=5e-13)
    assert_close(apply(stx.diagonal(t, 2)), np.diag(dense, 2), rtol=5e-13, atol=5e-13)
    assert_close(apply(stx.trace(truncated)), np.trace(dense), rtol=5e-13, atol=5e-13)


@pytest.mark.slow
@pytest.mark.parametrize("dtype", [np.float64, np.complex128])
@pytest.mark.parametrize(
    "rank", [1, pytest.param(2, marks=pytest.mark.slow), pytest.param(3, marks=pytest.mark.slow)]
)
def test_dplr_both_modes(dtype, rank):
    lam, b, c, u, v = data(dtype, rank)
    length, d = 8, 0.3
    a = stx.diag(lam) - stx.low_rank(u, v)
    full = np.diag(lam) - u @ v.conj().T
    exact = lti_state_space(a, b, c, length=length, d=d)
    corrected = c - np.linalg.matrix_power(full.T, length) @ c
    equivalent = lti_state_space(a, b, c_tilde=corrected, length=length, d=d)
    periodized = lti_state_space(a, b, c_tilde=c, length=length, d=d)
    expected = standard_matrix(full, b, c, d, length)
    periodized_expected = spectrum_matrix(full, b, c, d, length)
    assert np.max(np.abs(expected - periodized_expected)) > 1e-12
    rhs = jnp.arange(length * 2, dtype=dtype).reshape(length, 2)
    for t, matrix in ((exact, expected), (equivalent, expected), (periodized, periodized_expected)):
        query = (t @ rhs, t.H @ rhs)
        plan = stx.plan(query, rules=FFT_RULES, limits=LIMITS)
        names = {rule.name for rule in plan.rules_used}
        assert "lti_dplr_to_toeplitz" in names
        assert "materialize_dense" not in names
        forward, reverse = plan.results(query)
        assert np.all(np.asarray(forward.status) == stx.Status.OK)
        assert_close(forward.value, matrix @ rhs, rtol=5e-13, atol=5e-13)
        assert_close(reverse.value, matrix.conj().T @ rhs, rtol=5e-13, atol=5e-13)


def test_weighted_dplr_centers_and_multiple_updates():
    lam, b, c, u, v = data(np.complex128, 2)
    middle = np.array([[1, 0.2j], [0.3, -1j]])
    weight = jnp.array(0.9 + 0.2j)
    a = stx.diag(lam).H * weight + (stx.dense(u) @ stx.dense(middle) @ stx.dense(v).H) * weight
    a = a - stx.low_rank(u[:, :1], v[:, :1])
    full = np.diag(lam.conj()) * weight + weight * (u @ middle @ v.conj().T)
    full -= u[:, :1] @ v[:, :1].conj().T
    length = 9
    t = lti_state_space(a, b, c, length=length)
    rhs = jnp.arange(length, dtype=jnp.float64)
    assert_close(
        apply(t @ rhs, FFT_RULES),
        standard_matrix(full, b, c, 0, length) @ rhs,
        rtol=5e-13,
        atol=5e-13,
    )


@pytest.mark.parametrize("kind", ["dense", "banded", "kron", "block", "inverse"])
def test_general_transition_scan(kind):
    shift = np.diag([0.2, -0.2], 1)
    dense = np.diag([0.25, 0.3, 0.4]) + shift
    if kind == "dense":
        a = stx.dense(dense)
    elif kind == "banded":
        a = stx.banded((np.diag(dense), np.diag(dense, 1)), (0, 1))
    elif kind == "kron":
        a = stx.kron(stx.dense(dense), stx.diag(np.array([0.5, 0.9])))
        dense = np.kron(dense, np.diag([0.5, 0.9]))
    elif kind == "block":
        a = stx.block_diag(stx.dense(dense), stx.identity(2))
        dense = np.block([[dense, np.zeros((3, 2))], [np.zeros((2, 3)), np.eye(2)]])
    else:
        a = stx.inv(stx.diag(np.diag(dense)))
        dense = np.diag(1 / np.diag(dense))
    n, length = len(dense), 10
    b, c, d = np.arange(n) / n, np.linspace(1, 0.5, n), 0.3
    t = lti_state_space(a, b, c, length=length, d=d)
    matrix = standard_matrix(dense, b, c, d, length)
    rhs = jnp.arange(length * 2, dtype=jnp.float64).reshape(length, 2)
    scan = RULES.without("query_lti_toeplitz")
    assert_close(apply(t @ rhs, scan), matrix @ rhs, rtol=5e-13, atol=5e-13)
    assert_close(apply(t.T @ rhs, scan), matrix.T @ rhs, rtol=5e-13, atol=5e-13)
    if kind != "inverse":
        assert_close(t.matvec(rhs), matrix @ rhs, rtol=5e-13, atol=5e-13)
    if kind == "dense":
        causal = causal_state_space(
            np.broadcast_to(dense, (length - 1, n, n)),
            np.broadcast_to(b, (length, n)),
            np.broadcast_to(c, (length, n)),
            d,
        )
        assert_close(t.matvec(rhs), causal.matvec(rhs), rtol=5e-13, atol=5e-13)


@pytest.mark.slow
@pytest.mark.parametrize("rank", [0, 1, pytest.param(2, marks=pytest.mark.slow)])
def test_discretization(rank):
    lam, b, _, u, v = data(np.complex128, rank)
    transition = stx.diag(lam) - stx.low_rank(u, v) if rank else stx.diag(lam)
    full = np.diag(lam) - u @ v.conj().T
    dt = 0.13
    actual, actual_b = bilinear_step(transition, b, dt)
    assert isinstance(actual, Sum if rank else Diagonal)
    unit = np.eye(len(b))
    assert_close(
        actual.matvec(jnp.eye(len(b))),
        np.linalg.solve(unit - dt / 2 * full, unit + dt / 2 * full),
        rtol=5e-13,
        atol=5e-13,
    )
    assert_close(actual_b, dt * np.linalg.solve(unit - dt / 2 * full, b), rtol=5e-13, atol=5e-13)
    if rank:
        actual, actual_b = zoh_step(transition, b, dt)
        augmented = np.zeros((len(b) + 1, len(b) + 1), dtype=full.dtype)
        augmented[:-1, :-1], augmented[:-1, -1] = full, b
        expected = expm(dt * augmented)
        assert_close(actual.matvec(jnp.eye(len(b))), expected[:-1, :-1], rtol=5e-13, atol=5e-13)
        assert_close(actual_b, expected[:-1, -1], rtol=5e-13, atol=5e-13)
        return
    lam[:2] = [0, 1e-20]
    actual, actual_b = zoh_step(stx.diag(lam), b, dt)
    assert isinstance(actual, Diagonal)
    augmented = np.zeros((len(b) + 1, len(b) + 1), dtype=lam.dtype)
    augmented[:-1, :-1], augmented[:-1, -1] = np.diag(lam), b
    expected = expm(dt * augmented)
    assert_close(actual.values, np.diag(expected)[:-1], rtol=5e-13, atol=5e-13)
    assert_close(actual_b, expected[:-1, -1], rtol=5e-13, atol=5e-13)


@pytest.mark.parametrize("size", [0, 5])
def test_dense_bilinear_step(size):
    lam, b, _, u, v = data(np.complex128 if size else np.float64, 2)
    b = b[:size]
    full = (np.diag(lam) - u @ v.conj().T)[:size, :size]
    dt = 0.1
    unit, rhs = np.eye(size), np.ones(size)
    with use_backend("numpy"):
        dense_actual, dense_b = bilinear_step(stx.dense(full), b, dt)
        result = stx.results(dense_actual @ rhs)
    assert dense_actual.shape == (size, size)
    assert dense_b.shape == (size,)
    assert result.ok
    assert_close(
        result.value,
        np.linalg.solve(unit - dt / 2 * full, (unit + dt / 2 * full) @ rhs),
        rtol=5e-13,
        atol=5e-13,
    )
    assert_close(dense_b, dt * np.linalg.solve(unit - dt / 2 * full, b), rtol=5e-13, atol=5e-13)


@pytest.mark.parametrize("legacy_version", [1, 2, 3])
def test_lti_checkpoint_rejects_the_old_core_solve_contract(tmp_path, legacy_version):
    from structax import kernels
    from structax.families.lti_state_space import operators
    from structax.ir.program import instructions
    from structax.serialization import load_plan, save_plan

    # Keep the source, rules and all other declarations fixed across the two saves.
    current = operators._core_solve
    legacy = kernels.kernel(
        version=legacy_version, result=current.result, flops=current.flops, memory=current.memory
    )(current)
    specs = RULES.kernels.specs.values()
    old_table = kernels.Kernels(*(legacy if s is current.spec else s.declaration for s in specs))
    assert old_table.fingerprint != RULES.kernels.fingerprint
    old_rules = RULES.with_kernels(old_table)
    lam, b, c, u, v = data(np.float64, rank=1)
    a = stx.diag(lam) - stx.low_rank(u, v)
    rhs = np.arange(4.0)
    query = lti_state_space(a, b, c_tilde=c, length=len(rhs)) @ rhs
    expected = spectrum_matrix(np.diag(lam) - u @ v.T, b, c, 0, len(rhs)) @ rhs
    path = tmp_path / "lti.json"

    def round_trip(rules, version):
        save_plan(stx.plan(query, rules=rules, limits=LIMITS), path)
        restored = load_plan(path, rules=rules)
        body = instructions(restored._program.body)
        assert {i.op.spec.version for i in body if i.op == "_core_solve"} == {version}
        assert_close(restored(query, errors="raise"), expected, rtol=5e-13, atol=5e-13)

    with use_backend("numpy"):
        with pytest.MonkeyPatch.context() as patch:
            patch.setattr(operators, "_core_solve", legacy)
            round_trip(old_rules, legacy_version)
        with pytest.raises(ValueError, match="Incompatible plan rule-set fingerprint"):
            load_plan(path)
        round_trip(RULES, 4)


def test_dplr_residual_rejects_lost_solutions_and_cancelling_scales():
    from structax.families.lti_state_space.operators import _dplr_resolved

    with use_backend("numpy"):
        d = np.ones(128, np.float16)
        u = np.zeros((128, 1), np.float16)
        assert _dplr_resolved(d, u, u.T, d, d)
        assert not _dplr_resolved(d, u, u.T, np.zeros_like(d), d)

        # D − U Uᵀ = diag(0, 1). The separate terms can mask a unit residual.
        d = np.array([2.0**60, 1.0])
        u = np.array([[2.0**30], [0.0]])
        rhs = np.array([0.0, 1.0])
        assert _dplr_resolved(d, u, u.T, np.ones(2), rhs)
        assert not _dplr_resolved(d, u, u.T, np.array([1.0, 0.0]), rhs)


@pytest.mark.parametrize("rank", [1, 2])
def test_dplr_removable_base_poles(rank):
    with use_backend("numpy"), np.errstate(divide="raise", invalid="raise"):
        u = np.eye(rank + 1)[:, :rank]
        lam = np.r_[np.ones(rank), 0.0]
        a = stx.diag(lam) - stx.low_rank(u)
        b = np.ones(rank + 1)
        x = np.array([1.0, 2.0, 3.0])
        discrete, discrete_b = bilinear_step(a, b, 2.0)
        assert_close(discrete.matvec(b), b, rtol=5e-13, atol=5e-13)
        assert_close(discrete_b, 2 * b, rtol=5e-13, atol=5e-13)
        query = lti_state_space(a, b, c_tilde=b, length=3) @ x
        plan = stx.plan(query, limits=LIMITS)
        result = plan.results(query)
        assert result.ok
        assert_close(result.value, b.size * x, rtol=5e-13, atol=5e-13)

        lam[-1] = 1
        singular = stx.diag(lam) - stx.low_rank(u)
        query = lti_state_space(singular, b, c_tilde=b, length=3) @ x
        assert stx.plan(query, limits=LIMITS) is plan
        result = plan.results(query)
        assert result.status == stx.Status.UNRESOLVED
        assert np.isnan(result.value).all()


def test_bordered_discretization_composes_with_truncated_lti():
    with use_backend("numpy"):
        u = np.array([[np.sqrt(1.5)], [0.0]])
        a = stx.diag(np.array([1.0, -0.25])) - stx.low_rank(u)
        b = np.ones(2)
        discrete, discrete_b = bilinear_step(a, b, 2.0)
        x = np.array([1.0, 2.0, 3.0])
        system = lti_state_space(discrete, discrete_b, c_tilde=b, length=3)
        result = stx.results(system @ x, limits=LIMITS)
        expected = spectrum_matrix(np.diag([1 / 3, 3 / 5]), [4 / 3, 8 / 5], b, 0, 3)
        assert result.ok
        assert_close(result.value, expected @ x, rtol=5e-13, atol=5e-13)


@pytest.mark.slow
@pytest.mark.parametrize("kind", ["diagonal", "core", "complex_root"])
def test_poles_are_guarded_only_in_the_resolvent_problem(kind):
    length = 8
    lam = np.array([0.0, 0.2, 0.3], dtype=np.complex128)
    if kind == "core":
        u = np.array([[1.0], [0.0], [0.0]])
        a = stx.diag(lam) + stx.low_rank(u)
        full = np.diag(lam) + u @ u.T
    else:
        lam[0] = 1 if kind == "diagonal" else np.exp(2j * np.pi * 3 / length)
        a = stx.diag(lam)
        full = np.diag(lam)
    b, c = jnp.ones(len(lam)), jnp.arange(len(lam)) + 1.0
    x = jnp.arange(length, dtype=lam.dtype)
    truncated = lti_state_space(a, b, c_tilde=c, length=length)
    result = stx.results(truncated @ x, rules=RULES, limits=LIMITS)
    assert result.status == stx.Status.UNRESOLVED
    assert np.isnan(np.asarray(result.value)).all()
    exact = lti_state_space(a, b, c, length=length)
    assert_close(
        apply(exact @ x, FFT_RULES),
        standard_matrix(full, b, c, 0, length) @ x,
        rtol=5e-13,
        atol=5e-13,
    )


@pytest.mark.slow
def test_solves_and_shared_spectral_kernel():
    _check_solves_and_shared_spectral_kernel(13, 2)


def test_shared_spectral_kernel_smoke():
    _check_solves_and_shared_spectral_kernel(3, 1)


def _check_solves_and_shared_spectral_kernel(length, rank):
    lam, b, c, u, v = data(np.float64, rank)
    a = stx.diag(lam) - stx.low_rank(u, v)
    d = 2.0
    full = np.diag(lam) - u @ v.T
    c_tilde = c - np.linalg.matrix_power(full.T, length) @ c
    t = lti_state_space(a, b, c_tilde=c_tilde, length=length, d=d)
    dense = standard_matrix(full, b, c, d, length)
    y = jnp.arange(length) / length
    rhs = (t @ y, t @ (2 * y), t.H @ y)
    plan = stx.plan(rhs, rules=RULES, limits=LIMITS)
    assert "shared by" in plan.explain()
    assert (
        sum(
            ins.op == "fft"
            and dict(ins.static).get("inverse", False)
            and ins.inputs[0].shape == (length,)
            for ins in plan._program.body
        )
        == 1
    )
    for value, expected in zip(
        plan.results(rhs), (dense @ y, 2 * dense @ y, dense.T @ y), strict=True
    ):
        assert value.status == stx.Status.OK
        assert_close(value.value, expected, rtol=5e-13, atol=5e-13)
    assert_close(apply(stx.solve(t, y)), np.linalg.solve(dense, y), rtol=5e-13, atol=5e-13)
    standard = lti_state_space(a, b, c, length=length, d=d)
    assert_close(
        apply(stx.solve(standard.H, y)), np.linalg.solve(dense.T, y), rtol=5e-13, atol=5e-13
    )
    for operator in (standard, t):
        phase, logabs = apply(stx.slogdet(operator))
        expected_phase, expected_logabs = np.linalg.slogdet(dense)
        assert_close(phase, expected_phase, rtol=5e-13, atol=5e-13)
        assert_close(logabs, expected_logabs, rtol=5e-13, atol=5e-13)
    assert_close(
        apply(stx.lstsq(t, y, method=stx.methods.LSMR(rtol=1e-13))),
        np.linalg.solve(dense, y),
        rtol=5e-13,
        atol=5e-13,
    )
    regularization = 0.1
    system = t.H @ t + regularization * stx.identity(length)
    recovered = apply(stx.solve(system, apply(t.H @ y), method=stx.methods.CG(rtol=1e-13)))
    assert_close(
        recovered,
        np.linalg.solve(dense.T @ dense + regularization * np.eye(length), dense.T @ y),
        rtol=5e-13,
        atol=5e-13,
    )


@pytest.mark.slow
@pytest.mark.parametrize("rank", [0, 1, pytest.param(2, marks=pytest.mark.slow)])
@pytest.mark.parametrize("truncated", [False, True])
def test_jax_transformations(rank, truncated):
    lam, b, c, u, v = map(jnp.asarray, data(np.complex128, rank))
    length, d = 6, 0.8
    x = jnp.arange(length) + 0.2j
    index = jnp.arange(length)
    offsets = index[:, None] - index
    roots = jnp.exp(-2j * jnp.pi * index / length)

    def actual(lam, b, c, u, v, x):
        a = stx.diag(lam) - stx.low_rank(u, v) if rank else stx.diag(lam)
        t = (
            lti_state_space(a, b, c_tilde=c, length=length, d=d)
            if truncated
            else lti_state_space(
                a,
                b,
                c,
                length=length,
                d=d,
            )
        )
        return stx.compute(t.H @ x, rules=RULES, limits=LIMITS)

    def expected(lam, b, c, u, v, x):
        a = jnp.diag(lam) - u @ v.conj().T
        if truncated:
            unit = jnp.eye(a.shape[0], dtype=lam.dtype)
            frequency = jax.vmap(lambda w: c @ jnp.linalg.solve(unit - w * a, b) + d)(roots)
            column = jnp.fft.ifft(frequency)
        else:
            column = jnp.stack([c @ jnp.linalg.matrix_power(a, i) @ b for i in range(length)])
            column = column.at[0].add(d)
        dense = jnp.where(offsets >= 0, column[offsets], 0)
        return dense.conj().T @ x

    points = (lam, b, c, u, v, x)
    directions = tuple(value * (0.23 + 0.1j) for value in points)
    assert_close(jax.jit(actual)(*points), expected(*points), rtol=5e-13, atol=5e-13)
    assert_close(
        jax.jvp(actual, points, directions)[1],
        jax.jvp(expected, points, directions)[1],
        rtol=5e-13,
        atol=5e-13,
    )
    actual_grad = jax.grad(lambda *args: jnp.sum(jnp.abs(actual(*args)) ** 2), argnums=(0, 1, 2, 3))
    expected_grad = jax.grad(
        lambda *args: jnp.sum(jnp.abs(expected(*args)) ** 2),
        argnums=(0, 1, 2, 3),
    )
    for actual_bar, expected_bar in zip(actual_grad(*points), expected_grad(*points), strict=True):
        assert_close(actual_bar, expected_bar, rtol=5e-13, atol=5e-13)
    assert_close(
        jax.vmap(lambda z: actual(*points[:-1], z))(jnp.stack((x, x * 2))),
        jnp.stack((expected(*points), 2 * expected(*points))),
        rtol=5e-13,
        atol=5e-13,
    )
    nodes = jnp.stack((lam, 1.1 * lam))
    assert_close(
        jax.vmap(lambda z: actual(z, *points[1:]))(nodes),
        jax.vmap(lambda z: expected(z, *points[1:]))(nodes),
        rtol=5e-13,
        atol=5e-13,
    )


@pytest.mark.slow
@pytest.mark.parametrize("base_pole", [False, True])
def test_rank_three_truncated_dplr_differentials(base_pole):
    u = jnp.arange(15.0).reshape(5, 3) / 100
    b = jnp.ones(5)
    lam = jnp.arange(5.0) / 30
    if base_pole:
        lam = lam.at[0].set(1)
        u = u.at[0].add(0.15)
    offsets = jnp.arange(3)[:, None] - jnp.arange(3)
    roots = jnp.exp(-2j * jnp.pi * jnp.arange(3) / 3)

    def loss(u):
        a = stx.diag(lam) - stx.low_rank(u)
        system = lti_state_space(a, b, c_tilde=b, length=3)
        return jnp.sum(stx.compute(system @ jnp.ones(3), limits=LIMITS))

    def expected(u):
        a = jnp.diag(lam) - u @ u.T
        frequency = jax.vmap(lambda w: b @ jnp.linalg.solve(jnp.eye(5) - w * a, b))(roots)
        column = jnp.fft.ifft(frequency).real
        return jnp.sum(jnp.where(offsets >= 0, column[offsets], 0))

    assert_close(jax.jvp(loss, (u,), (u,)), jax.jvp(expected, (u,), (u,)), rtol=5e-13, atol=5e-13)
    assert_close(jax.grad(loss)(u), jax.grad(expected)(u), rtol=5e-13, atol=5e-13)


def test_lti_norm_bound_availability():
    with use_backend("numpy"):
        b = np.ones(2)
        linear = stx.linear(lambda x: x, (2, 2), b.dtype)
        one_step = lti_state_space(linear, b, b, length=1)
        assert bounded(one_step)
        assert_close(one_step.norm_bound(), 2, rtol=5e-13, atol=5e-13)

        dense = stx.dense(0.1 * np.eye(2))
        unavailable = (
            lti_state_space(linear, b, b, length=2),
            lti_state_space(dense, b, c_tilde=b, length=2),
        )
        for operator in unavailable:
            assert not bounded(operator)
            assert operator.norm_bound() is None


def test_boundary_and_validation():
    b = jnp.ones(2)
    a = stx.identity(2)
    for kwargs in ({}, {"c": b, "c_tilde": b}):
        with pytest.raises(ValueError, match="exactly one"):
            lti_state_space(a, b, length=1, **kwargs)
    with pytest.raises(ValueError, match="match|shape"):
        lti_state_space(a, b[:1], b, length=2)
    with pytest.raises(ValueError, match="square"):
        lti_state_space(stx.dense(jnp.ones((2, 3))), b, b, length=2)
    with pytest.raises(ValueError):
        lti_state_space(a, b, b, length=-1)
    with pytest.raises(TypeError):
        lti_state_space(a, b, b, length=True)
    with pytest.raises(ValueError):
        lti_state_space(a, b, b, length=2, d=b)
    t = lti_state_space(a, b, c_tilde=b, length=0)
    assert isinstance(t, LTIStateSpace)
    assert_close(apply(t @ jnp.empty((0, 2))), np.empty((0, 2)), rtol=5e-13, atol=5e-13)
    t = lti_state_space(stx.diag(np.empty(0)), np.empty(0), np.empty(0), length=3, d=2)
    assert_close(apply(t @ b[:1].repeat(3)), np.full(3, 2.0), rtol=5e-13, atol=5e-13)


@pytest.mark.parametrize("backend", ["numpy", "torch"])
def test_cpu_backends(backend):
    if backend == "torch":
        torch = pytest.importorskip("torch")
        array = torch.as_tensor
    else:
        array = np.asarray
    lam, b, c, u, v = data(np.complex128, 2)
    full = np.diag(lam) - u @ v.conj().T
    length, d = 7, 0.8
    rhs = np.arange(length * 2, dtype=float).reshape(length, 2) + 0.2j
    dense = standard_matrix(full, b, c, d, length)
    with use_backend(backend):
        a = stx.diag(array(lam)) - stx.low_rank(array(u), array(v))
        t = lti_state_space(a, array(b), array(c), length=length, d=d)
        truncated = lti_state_space(
            a,
            array(b),
            c_tilde=array(c - np.linalg.matrix_power(full.T, length) @ c),
            length=length,
            d=d,
        )
        assert_close(t.H.matvec(array(rhs)), dense.conj().T @ rhs, rtol=5e-13, atol=5e-13)
        assert_close(
            apply(t.H @ array(rhs), RULES.without("query_lti_toeplitz")),
            dense.conj().T @ rhs,
            rtol=5e-13,
            atol=5e-13,
        )
        assert_close(apply(truncated.H @ array(rhs)), dense.conj().T @ rhs, rtol=5e-13, atol=5e-13)
        assert_close(truncated.H.matvec(array(rhs)), dense.conj().T @ rhs, rtol=5e-13, atol=5e-13)
        discrete, actual_b = zoh_step(stx.diag(array(lam)), array(b), 0.1)
        assert_close(discrete.values, np.exp(0.1 * lam), rtol=5e-13, atol=5e-13)
        assert_close(actual_b, b * np.expm1(0.1 * lam) / lam, rtol=5e-13, atol=5e-13)


@pytest.mark.slow
@pytest.mark.parametrize("kind", ("diagonal", "dense", "scalar"))
def test_parallel_scan_matches_sequential_and_dense(kind, monkeypatch):
    scans_backend = importlib.import_module("structax.backends.scans")
    lengths = []
    original = jax.lax.associative_scan

    def record(combine, arrays, *args, **kwargs):
        lengths.append(jax.tree.leaves(arrays)[0].shape[0])
        return original(combine, arrays, *args, **kwargs)

    monkeypatch.setattr(jax.lax, "associative_scan", record)
    lam, b, c, _, _ = map(jnp.asarray, data(np.complex128))
    transition = (
        stx.diag(lam)
        if kind == "diagonal"
        else (stx.dense(jnp.diag(lam) + 0.03j) if kind == "dense" else 0.4 * stx.identity(len(b)))
    )
    length = 11
    operator = lti_state_space(transition, b, c, length=length, d=0.7)
    rhs = jnp.arange(2 * length).reshape(length, 2) / 5 + 0.1j
    matrix = standard_matrix(np.asarray(transition.matvec(jnp.eye(len(b)))), b, c, 0.7, length)

    def actions(operator, rhs):
        return tuple(
            a.matvec(x)
            for a in (operator, operator.T, operator.H, operator.conj())
            for x in (rhs[:, 0], rhs)
        )

    monkeypatch.setattr(scans_backend, "use_parallel_scan", lambda *_: False)
    sequential = jax.jit(lambda a, x: actions(a, x))(operator, rhs)
    assert not lengths
    monkeypatch.setattr(scans_backend, "use_parallel_scan", lambda *_: True)
    parallel = jax.jit(lambda a, x: actions(a, x))(operator, rhs)
    expected = tuple(
        a @ x for a in (matrix, matrix.T, matrix.conj().T, matrix.conj()) for x in (rhs[:, 0], rhs)
    )
    for result, serial, dense in zip(parallel, sequential, expected, strict=True):
        assert_close(result, serial, rtol=5e-13, atol=5e-13)
        assert_close(result, dense, rtol=5e-13, atol=5e-13)
    assert set(lengths) == {length}
    result = stx.results(operator @ rhs, rules=RULES.without("query_lti_toeplitz"), limits=LIMITS)
    assert result.ok
    assert_close(result.value, matrix @ rhs, rtol=5e-13, atol=5e-13)


@pytest.mark.slow
@pytest.mark.parametrize("dense", (False, True))
def test_parallel_scan_transformations(dense, monkeypatch):
    scans_backend = importlib.import_module("structax.backends.scans")
    lam, b, c, _, _ = map(jnp.asarray, data(np.float64))
    transition = jnp.diag(lam) + 0.02 if dense else lam
    rhs = jnp.cos(jnp.arange(9.0))

    def actual(transition, rhs):
        a = stx.dense(transition) if dense else stx.diag(transition)
        operator = lti_state_space(a, b, c, length=9, d=0.3)
        return stx.compute(operator @ rhs, rules=RULES.without("query_lti_toeplitz"), limits=LIMITS)

    points = (transition, rhs)
    directions = tuple(jnp.ones_like(x) / 5 for x in points)
    monkeypatch.setattr(scans_backend, "use_parallel_scan", lambda *_: False)
    sequential = jax.jit(lambda *xs: actual(*xs))(*points)
    tangent = jax.jvp(actual, points, directions)[1]
    grad = jax.grad(lambda *xs: jnp.sum(actual(*xs) ** 2), argnums=(0, 1))(*points)
    monkeypatch.setattr(scans_backend, "use_parallel_scan", lambda *_: True)
    assert_close(jax.jit(lambda *xs: actual(*xs))(*points), sequential, rtol=5e-13, atol=5e-13)
    assert_close(jax.jvp(actual, points, directions)[1], tangent, rtol=5e-13, atol=5e-13)
    for result, expected in zip(
        jax.grad(lambda *xs: jnp.sum(actual(*xs) ** 2), argnums=(0, 1))(*points), grad, strict=True
    ):
        assert_close(result, expected, rtol=5e-13, atol=5e-13)
    assert_close(
        jax.vmap(lambda x: actual(transition, x))(jnp.stack((rhs, 2 * rhs))),
        jnp.stack((sequential, 2 * sequential)),
        rtol=5e-13,
        atol=5e-13,
    )


@pytest.mark.parametrize("backend", ("numpy", "torch"))
@pytest.mark.parametrize("dense", (False, True))
def test_affine_scan_backend_parity(backend, dense):
    array = pytest.importorskip("torch").as_tensor if backend == "torch" else np.asarray
    lam, b, c, _, _ = data(np.float64)
    matrix = np.diag(lam) + (0.02 if dense else 0)
    transition = stx.dense(array(matrix)) if dense else stx.diag(array(lam))
    rhs = np.cos(np.arange(11.0))
    with use_backend(backend):
        operator = lti_state_space(transition, array(b), array(c), length=11, d=0.3)
        result = stx.results(
            operator @ array(rhs),
            rules=RULES.without("query_lti_toeplitz"),
            limits=LIMITS,
        )
        assert result.ok
        assert_close(
            result.value, standard_matrix(matrix, b, c, 0.3, 11) @ rhs, rtol=5e-13, atol=5e-13
        )


@pytest.mark.parametrize(
    *representative_cases(
        (
            "orientation",
            [
                pytest.param(name, marks=() if name in ("plain", "adjoint") else pytest.mark.slow)
                for name in ORIENTATIONS
            ],
        ),
        ("dtype", [np.float64, np.complex128]),
    )
)
def test_diagonal_scan_fft_and_causal_ssm_smoke(dtype, orientation):
    test_diagonal_scan_fft_and_causal_ssm(dtype, orientation)


@pytest.mark.parametrize(
    *representative_cases(
        (
            "rank",
            [1, pytest.param(2, marks=pytest.mark.slow), pytest.param(3, marks=pytest.mark.slow)],
        ),
        ("dtype", [np.float64, np.complex128]),
    )
)
def test_dplr_both_modes_smoke(dtype, rank):
    test_dplr_both_modes(dtype, rank)


@pytest.mark.parametrize(
    *representative_cases(
        ("truncated", [False, True]), ("rank", [0, 1, pytest.param(2, marks=pytest.mark.slow)])
    )
)
def test_jax_transformations_smoke(rank, truncated):
    test_jax_transformations(rank, truncated)


@pytest.mark.parametrize(
    *representative_cases(("rank", [0, 1, pytest.param(2, marks=pytest.mark.slow)]))
)
def test_discretization_smoke(rank):
    test_discretization(rank)


@pytest.mark.parametrize(*representative_cases(("kind", ["diagonal", "core", "complex_root"])))
def test_poles_are_guarded_only_in_the_resolvent_problem_smoke(kind):
    test_poles_are_guarded_only_in_the_resolvent_problem(kind)


@pytest.mark.parametrize(*representative_cases(("base_pole", [False, True])))
def test_rank_three_truncated_dplr_differentials_smoke(base_pole):
    test_rank_three_truncated_dplr_differentials(base_pole)


@pytest.mark.parametrize(*representative_cases(("kind", ("diagonal", "dense", "scalar"))))
def test_parallel_scan_matches_sequential_and_dense_smoke(kind, monkeypatch):
    test_parallel_scan_matches_sequential_and_dense(kind, monkeypatch)


@pytest.mark.parametrize(*representative_cases(("dense", (False, True))))
def test_parallel_scan_transformations_smoke(dense, monkeypatch):
    test_parallel_scan_transformations(dense, monkeypatch)
