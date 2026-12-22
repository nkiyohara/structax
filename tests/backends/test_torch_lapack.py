"""Check eager LAPACK dispatch.

Time it with `uv run python tests/backends/test_torch_lapack.py`.
"""

import builtins
import subprocess
import sys
from statistics import median
from time import perf_counter
from unittest.mock import patch

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import structax as stx
from structax.backends import by_name
from structax.planner.structure import separate_inputs
from structax.queries import logabsdet

pytestmark = pytest.mark.torch
torch = pytest.importorskip("torch")

lapack = pytest.importorskip("scipy.linalg.lapack")

DTYPES = (np.float32, np.float64, np.complex64, np.complex128)

ORIENTATIONS = ("plain", "transpose", "adjoint", "conjugate")


@pytest.fixture
def lapack_calls(monkeypatch):
    calls = []
    lookup = lapack.get_lapack_funcs

    def get(name, **options):
        calls.append(name)
        return lookup(name, **options)

    monkeypatch.setattr(lapack, "get_lapack_funcs", get)
    return calls


def _recurrences():
    from structax.backends import torch_lapack

    return patch.object(torch_lapack, "_eager_cpu", return_value=False)


def _assert_close(actual, expected, dtype):
    if isinstance(actual, torch.Tensor):
        actual = actual.numpy(force=True)
    if isinstance(expected, torch.Tensor):
        expected = expected.numpy(force=True)
    rtol, atol = (2e-5, 2e-6) if np.finfo(dtype).bits == 32 else (1e-12, 1e-13)
    np.testing.assert_allclose(actual, expected, rtol=rtol, atol=atol)


def _matrix(n, lower, upper, dtype, *, spd=False):
    rng = np.random.default_rng(31)
    x = rng.uniform(-0.3, 0.3, size=(n, n))
    if np.issubdtype(dtype, np.complexfloating):
        x = x + 1j * rng.uniform(-0.3, 0.3, size=(n, n))
    x = np.triu(np.tril(x, upper), -lower)
    if spd:
        x = np.tril(x, -1) + np.tril(x, -1).conj().T
    np.fill_diagonal(x, np.linspace(3, 4, n))
    if n > 1 and lower and upper and not spd:
        x[0, 0], x[1, 0], x[0, 1] = 0.1, 2, -1  # Exercise a pivot swap and fill.
    return x.astype(dtype)


def _pack(matrix, lower, upper):
    n = len(matrix)
    # Use nonzero padding to check that the factor's unused corners are zero.
    bands = np.full((lower + upper + 1, n), 99, dtype=matrix.dtype)
    for d in range(-lower, upper + 1):
        bands[upper - d, max(0, d) : min(n, n + d)] = matrix.diagonal(d)
    return bands


def _rhs(n, dtype):
    rhs = np.arange(2 * n, dtype=dtype).reshape(2, n).T / 7 - 1
    return rhs + 0.25j if np.issubdtype(dtype, np.complexfloating) else rhs


def _orient(matrix, orientation):
    if orientation in ("conjugate", "adjoint"):
        matrix = matrix.conj()
    return matrix.T if orientation in ("transpose", "adjoint") else matrix


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("kind", ["cholesky", "lu"])
def test_factor_layout_and_oriented_solves(dtype, kind, lapack_calls):
    spd = kind == "cholesky"
    n, lower, upper = 7, 2, 0 if spd else 1
    matrix = _matrix(n, lower, upper, dtype, spd=spd)
    packed = _pack(matrix, lower, upper)
    bands = torch.from_numpy(packed.copy())
    if bands.is_complex():
        bands = bands.conj_physical().conj()  # A lazy conjugate view.
    factor_op = f"banded_{kind}"
    options = {"width": lower} if spd else {"lower": lower, "upper": upper}
    solve_op = "banded_substitution" if spd else "banded_lu_solve"
    kernels, jax_kernels = by_name("torch").kernels, by_name("jax").kernels

    def factor(kernel, x):
        result = kernel[factor_op](x, **options)
        return (result,) if spd else result

    actual = factor(kernels, bands)
    assert lapack_calls == ["pbtrf" if spd else "gbtrf"]
    with _recurrences():
        reference = factor(kernels, bands)
    with jax.enable_x64():
        expected = factor(jax_kernels, jnp.asarray(packed))
    for want in (reference, expected):
        _assert_close(actual[0], want[0], dtype)
        if not spd:
            np.testing.assert_array_equal(actual[1], want[1])
    assert actual[0].dtype == bands.dtype and actual[0].device == bands.device
    dense = np.linalg.cholesky(matrix) if spd else matrix
    if not spd:
        assert actual[1].dtype == torch.int32 and actual[1][0] == 1

    rhs = _rhs(n, dtype)
    for b in (rhs[:, 0], rhs):
        for orientation in ORIENTATIONS:
            opts = dict(options, orientation=orientation)
            x = kernels[solve_op](*actual, torch.from_numpy(b), **opts)
            with _recurrences():
                ref = kernels[solve_op](*actual, torch.from_numpy(b), **opts)
            with jax.enable_x64():
                jax_x = jax_kernels[solve_op](*expected, jnp.asarray(b), **opts)
            for want in (ref, jax_x, np.linalg.solve(_orient(dense, orientation), b)):
                _assert_close(x, want, dtype)
            assert x.dtype == bands.dtype and x.shape == b.shape
    assert lapack_calls[1:] == ["tbtrs" if spd else "gbtrs"] * 8
    np.testing.assert_array_equal(bands.resolve_conj(), packed)
    np.testing.assert_array_equal(rhs, _rhs(n, dtype))


@pytest.mark.parametrize("kind", ["cholesky", "lu"])
@pytest.mark.parametrize("n,lower,upper", [(0, 0, 0), (1, 0, 0), (5, 0, 0), (5, 2, 0), (5, 0, 2)])
def test_empty_singleton_and_one_sided_bands(kind, n, lower, upper):
    kernels = by_name("torch").kernels
    spd = kind == "cholesky"
    if spd:
        lower, upper = max(lower, upper), 0
    matrix = _matrix(n, lower, upper, np.complex128, spd=spd)
    bands = torch.from_numpy(_pack(matrix, lower, upper))

    def run():
        if spd:
            factors = (kernels["banded_cholesky"](bands, width=lower),)
            solve = kernels["banded_substitution"]
            options = {"width": lower}
        else:
            options = {"lower": lower, "upper": upper}
            factors = kernels["banded_lu"](bands, **options)
            solve = kernels["banded_lu_solve"]
        b = torch.from_numpy(_rhs(n, np.complex128))
        values = tuple(solve(*factors, b, orientation=o, **options) for o in ORIENTATIONS)
        empty = solve(*factors, b[:, :0], **options)
        assert empty.shape == (n, 0) and empty.dtype == bands.dtype
        return *factors, *values

    actual = run()
    with _recurrences():
        reference = run()
    for result, expected in zip(actual, reference, strict=True):
        _assert_close(result, expected, np.complex128)


def _banded(matrix, convert, lower, upper, *properties):
    offsets = tuple(range(-lower, upper + 1))
    return stx.banded(
        tuple(convert(matrix.diagonal(d).copy()) for d in offsets), offsets, *properties
    )


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("spd", [False, True])
def test_plan_consumers(dtype, spd, lapack_calls):
    lower, upper = 2, 2 if spd else 1
    matrix = _matrix(7, lower, upper, dtype, spd=spd)
    rhs = _rhs(len(matrix), dtype)

    def queries(convert):
        props = (stx.positive_definite,) if spd else ()
        a = _banded(matrix, convert, lower, upper, *props)
        if spd:
            return stx.solve(a, convert(rhs)), stx.logdet(a), stx.diagonal(stx.inv(a))
        oriented = (a, a.T, a.H, a.H.T)
        return (
            *(stx.solve(op, convert(rhs)) for op in oriented),
            *(stx.slogdet(op) for op in oriented),
            logabsdet(a),
        )

    def answer(convert):
        request = queries(convert)
        plan = stx.plan(request, limits=stx.Limits(max_dense_entries=0))
        if spd:
            assert any(ins.op == "banded_inverse_diagonal" for ins in plan._program.body)
        results = plan.results(request)
        assert all(np.all(np.asarray(r.status) == stx.Status.OK) for r in results)
        return tuple(r.value for r in results)

    actual = answer(torch.from_numpy)
    assert set(lapack_calls) == ({"pbtrf", "tbtrs"} if spd else {"gbtrf", "gbtrs"})
    with _recurrences():
        reference = answer(torch.from_numpy)
    with jax.enable_x64():
        expected = answer(jnp.asarray)
    for want in (reference, expected):
        for result, value in zip(actual, want, strict=True):
            parts = result if isinstance(result, tuple) else (result,)
            targets = value if isinstance(result, tuple) else (value,)
            for part, target in zip(parts, targets, strict=True):
                _assert_close(part, target, dtype)


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("inverse", [False, True])
def test_sample_and_gradient(dtype, inverse, lapack_calls):
    n, count, seed = 5, 2, 43
    matrix = _matrix(n, 1, 1, dtype, spd=True)
    diagonal, below = matrix.diagonal().real.copy(), matrix.diagonal(-1).copy()

    def sample(d, off, key):
        a = stx.banded((off, d, off.conj()), (-1, 0, 1), stx.positive_definite)
        query = stx.sample(stx.inv(a) if inverse else a, key, num_samples=count)
        return stx.plan(query, limits=stx.Limits(max_dense_entries=0)).results(query)

    d, off = (torch.from_numpy(x).requires_grad_() for x in (diagonal, below))
    noise = torch.randn((n, count), dtype=off.dtype, generator=torch.Generator().manual_seed(seed))
    key = torch.tensor(seed)
    result = sample(d, off, key)
    assert result.status == stx.Status.OK
    assert lapack_calls == (["pbtrf", "tbtrs"] if inverse else ["pbtrf"])
    bars = torch.autograd.grad(result.value.abs().square().sum(), (d, off))
    # The sample pullback differentiates the recurrence for its chosen root.
    assert lapack_calls == (["pbtrf", "tbtrs"] if inverse else ["pbtrf"])
    with _recurrences():
        reference = sample(d, off, key).value
        ref_grad = torch.autograd.grad(reference.abs().square().sum(), (d, off))
    _assert_close(result.value, reference, dtype)
    root = torch.linalg.cholesky(d.to(off.dtype).diag() + off.diag(-1) + off.conj().diag(1))
    dense = torch.linalg.solve_triangular(root.mH, noise, upper=True) if inverse else root @ noise
    _assert_close(result.value, dense, dtype)
    for bar, ref, exact in zip(
        bars, ref_grad, torch.autograd.grad(dense.abs().square().sum(), (d, off)), strict=True
    ):
        _assert_close(bar, ref, dtype)
        _assert_close(bar, exact, dtype)

    # Each backend uses its own keyed RNG. Compare JAX with its own dense draw.
    with jax.enable_x64():
        jax_key = jax.random.key(seed)
        jax_noise = jax.random.normal(jax_key, noise.shape, dtype)

        def dense_sample(d, off):
            root = jnp.linalg.cholesky(jnp.diag(d) + jnp.diag(off, -1) + jnp.diag(off.conj(), 1))
            return jnp.linalg.solve(root.T.conj(), jax_noise) if inverse else root @ jax_noise

        def loss(function):
            def squared_norm(d, off):
                draws = function(d, off)
                return jnp.sum(jnp.abs(draws) ** 2), draws

            return jax.value_and_grad(squared_norm, argnums=(0, 1), has_aux=True)(
                jnp.asarray(diagonal), jnp.asarray(below)
            )

        (_, jax_sample), jax_grad = loss(lambda d, off: sample(d, off, jax_key).value)
        (_, jax_dense), jax_dense_grad = loss(dense_sample)
        _assert_close(jax_sample, jax_dense, dtype)
        for bar, exact in zip(jax_grad, jax_dense_grad, strict=True):
            _assert_close(bar, exact, dtype)


@pytest.mark.parametrize(
    "problem,status,routine",
    [
        ("non_spd", stx.Status.VIOLATED, "pbtrf"),
        ("nonreal_diagonal", stx.Status.VIOLATED, None),
        ("nan", stx.Status.VIOLATED, None),
        ("singular", stx.Status.UNRESOLVED, "gbtrf"),
        ("infinite", stx.Status.UNRESOLVED, None),
    ],
)
def test_breakdown_preserves_factors_status_and_nan(problem, status, routine, lapack_calls):
    spd = status == stx.Status.VIOLATED
    matrix = _matrix(5, 1, 1, np.complex128, spd=spd)
    if problem == "singular":
        matrix[-1, :] = 0
    else:
        matrix[1, 1] = {
            "non_spd": -2,
            "nonreal_diagonal": 2 + 1j,
            "nan": np.nan,
            "infinite": np.inf,
        }[problem]
    bands = torch.from_numpy(_pack(matrix, 1, 0 if spd else 1))
    kernels = by_name("torch").kernels

    def run(convert):
        a = _banded(matrix, convert, 1, 1, *((stx.positive_definite,) if spd else ()))
        determinant = stx.logdet(a) if spd else stx.slogdet(a)
        request = stx.solve(a, convert(_rhs(len(matrix), np.complex128))), determinant
        return stx.plan(request, limits=stx.Limits(max_dense_entries=0)).results(request)

    def factor():
        if spd:
            return (kernels["banded_cholesky"](bands, width=1),)
        return kernels["banded_lu"](bands, lower=1, upper=1)

    actual = factor()
    assert lapack_calls == ([routine] if routine else [])
    with _recurrences():
        reference = factor()
        fallback = run(torch.from_numpy)
    for result, expected in zip(actual, reference, strict=True):
        torch.testing.assert_close(result, expected, rtol=0, atol=0, equal_nan=True)
    with jax.enable_x64():
        jax_results = run(jnp.asarray)
    for results in (run(torch.from_numpy), fallback, jax_results):
        for result in results:
            assert np.all(np.asarray(result.status) == status)
            parts = result.value if isinstance(result.value, tuple) else (result.value,)
            assert all(np.isnan(np.asarray(part)).all() for part in parts)


@pytest.mark.parametrize("dtype", DTYPES)
def test_gbtrf_cannot_hide_a_small_multiplier(lapack_calls, dtype):
    tiny = np.finfo(dtype).tiny
    phase = 1j if np.dtype(dtype).kind == "c" else 1
    # The first column swaps. The old diagonal becomes the numerator.
    for entry, expected in ((0, 0), (2 * tiny, tiny), (tiny, None)):
        matrix = np.array([[phase * entry, 2], [2, 0]], dtype=dtype)
        bands = torch.from_numpy(_pack(matrix, 1, 1))
        factors, pivots = by_name("torch").kernels["banded_lu"](bands, lower=1, upper=1)
        assert pivots[0] == 1
        if expected is None:
            assert torch.isnan(factors).all()
        else:
            assert factors[3, 0].item() == phase * expected
    assert lapack_calls == ["gbtrf"] * 3


@pytest.mark.parametrize("failure", ["singular", "nonfinite_rhs"])
def test_triangular_and_lu_solve_breakdown(failure, lapack_calls):
    kernels = by_name("torch").kernels
    factor = torch.tensor([[1.0, 1.0, 2.0], [0.5, 0.5, 0.0]])
    b = torch.tensor([1.0, 0.0, 3.0])
    if failure == "singular":
        factor[0, 1] = 0
    else:
        b[1] = float("inf")

    def solves():
        factors, pivots = kernels["banded_lu"](factor, lower=1, upper=0)
        return (
            kernels["banded_substitution"](factor, b, width=1),
            kernels["banded_lu_solve"](factors, pivots, b, lower=1, upper=0),
        )

    actual = solves()
    assert lapack_calls == (["gbtrf", "tbtrs"] if failure == "singular" else ["gbtrf"])
    with _recurrences():
        reference = solves()
    for result, expected in zip(actual, reference, strict=True):
        torch.testing.assert_close(result, expected, rtol=0, atol=0, equal_nan=True)


def test_compile_vmap_and_grad_use_recurrences(lapack_calls):
    kernels = by_name("torch").kernels
    bands = torch.tensor([[3.0, 4.0, 5.0], [0.5, -0.5, 0.0]])
    b = torch.arange(3, dtype=bands.dtype)

    def solve(a, rhs):
        factor = kernels["banded_cholesky"](a, width=1)
        lower = kernels["banded_substitution"](factor, rhs, width=1)
        return kernels["banded_substitution"](factor, lower, width=1, orientation="adjoint")

    expected = solve(bands, b)
    assert lapack_calls == ["pbtrf", "tbtrs", "tbtrs"]
    lapack_calls.clear()
    torch.testing.assert_close(
        torch.compile(solve, fullgraph=True, backend="eager")(bands, b), expected
    )
    # The bands are closed over, and only the right-hand side is a batched tensor.
    batched = torch.func.vmap(lambda rhs: solve(bands, rhs))(torch.stack((b, 2 * b)))
    torch.testing.assert_close(batched, torch.stack((expected, 2 * expected)))
    wanted = torch.linalg.solve(
        bands[0].diag() + bands[1, :-1].diag(-1) + bands[1, :-1].diag(1), torch.ones_like(b)
    )
    for inputs in (b.requires_grad_(), b.detach()):
        if inputs.requires_grad:
            grad = torch.autograd.grad(solve(bands, inputs).sum(), inputs)[0]
        else:
            grad = torch.func.grad(lambda rhs: solve(bands, rhs).sum())(inputs)
        torch.testing.assert_close(grad, wanted)
    assert lapack_calls == ["pbtrf"]  # Only the independent eager factor in ordinary autograd.


def test_scipy_is_optional_and_imported_lazily(monkeypatch, lapack_calls):
    subprocess.run(
        [
            sys.executable,
            "-c",
            """
import sys
import structax
from structax.backends import by_name
by_name('torch')
assert 'scipy.linalg.lapack' not in sys.modules
""",
        ],
        check=True,
    )
    bands = torch.tensor([[3.0, 4.0], [0.5, 0.0]])
    factor = by_name("torch").kernels["banded_cholesky"]
    expected = factor(bands, width=1)
    lapack_calls.clear()
    original = builtins.__import__

    def import_without_lapack(name, *args, **kwargs):
        if name == "scipy.linalg.lapack":
            raise ImportError("optional SciPy unavailable")
        return original(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", import_without_lapack)
    torch.testing.assert_close(factor(bands, width=1), expected)
    assert not lapack_calls


def test_cuda_uses_recurrences(lapack_calls):
    if not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    bands = torch.tensor([[3.0, 4.0], [0.5, 0.0]])
    factor = by_name("torch").kernels["banded_cholesky"]
    expected = factor(bands, width=1)
    lapack_calls.clear()
    actual = factor(bands.cuda(), width=1)
    assert actual.device.type == "cuda" and not lapack_calls
    torch.testing.assert_close(actual.cpu(), expected)


def _benchmark():
    n = 2000
    torch.set_num_threads(1)

    def prepare(convert, width):
        bands = tuple(
            convert(np.full(n - abs(k), 4.0 if k == 0 else -0.4 / abs(k)))
            for k in range(-width, width + 1)
        )
        a = stx.banded(bands, tuple(range(-width, width + 1)), stx.positive_definite)
        query = stx.solve(a, convert(np.linspace(-1, 1, n))), stx.logdet(a)
        return stx.plan(query, limits=stx.Limits(max_dense_entries=0)).call, separate_inputs(query)[
            1
        ]

    def time(call, args, *, sync=lambda result: result):
        records, _ = sync(call(*args))
        assert all(status == stx.Status.OK for _, status, _ in records)
        durations = []
        for _ in range(7):
            start = perf_counter()
            sync(call(*args))
            durations.append((perf_counter() - start) * 1000)
        return median(durations)

    with jax.enable_x64():
        for width in (1, 2):
            eager, args = prepare(torch.from_numpy, width)
            native = time(eager, args)
            with _recurrences():
                reference = time(eager, args)
            jax_call, jax_args = prepare(jnp.asarray, width)
            compiled = time(jax.jit(jax_call), jax_args, sync=jax.block_until_ready)
            print(
                f"n={n}, width={width}, float64 solve + logdet: Torch recurrence {reference:.3f} "
                f"ms, LAPACK {native:.3f} ms ({reference / native:.1f}x), JAX jit {compiled:.3f} ms"
            )


if __name__ == "__main__":
    _benchmark()
