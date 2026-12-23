"""Rule-based PyTorch JVPs, checked against dense differences and pullbacks."""

import pytest

import structax as stx
from structax.backends import by_name

pytestmark = pytest.mark.torch
torch = pytest.importorskip("torch")

forward_ad = torch.autograd.forward_ad


@pytest.fixture(params=["float32", "float64", "complex64", "complex128"])
def dtype(request):
    return getattr(torch, request.param)


@pytest.fixture(params=["func", "dual"])
def mode(request):
    return request.param


def _random(shape, dtype, seed):
    return torch.randn(shape, dtype=dtype, generator=torch.Generator().manual_seed(seed))


def _jvp(function, inputs, directions, mode):
    if mode == "func":
        return torch.func.jvp(function, inputs, directions)
    with forward_ad.dual_level():
        outputs = function(
            *(
                x if dx is None else forward_ad.make_dual(x, dx)
                for x, dx in zip(inputs, directions, strict=True)
            )
        )
        values, spec = torch.utils._pytree.tree_flatten(outputs)
        primals, tangents = zip(*(forward_ad.unpack_dual(v) for v in values), strict=True)
    return spec.unflatten(primals), spec.unflatten(tangents)


def _outputs(value):
    return value if isinstance(value, tuple) else (value,)


def _pair(left, right):
    return torch.vdot(left.reshape(-1), right.reshape(-1)).real


def _transpose(run, inputs, directions, tangent, tolerance):
    variables = tuple(x.detach().requires_grad_() for x in inputs)
    values = _outputs(run(*variables))
    weights = tuple(_random(v.shape, v.dtype, i + 21) for i, v in enumerate(values))
    loss = sum(_pair(w, v) for w, v in zip(weights, values, strict=True))
    cotangents = torch.autograd.grad(loss, variables)
    forward = sum(_pair(w, dy) for w, dy in zip(weights, _outputs(tangent), strict=True))
    reverse = sum(_pair(bar, dx) for bar, dx in zip(cotangents, directions, strict=True))
    torch.testing.assert_close(forward, reverse, atol=tolerance, rtol=tolerance)


def _check(run, dense, inputs, directions, mode):
    value, tangent = _jvp(run, inputs, directions, mode)
    wide = tuple(x.to(torch.complex128 if x.is_complex() else torch.float64) for x in inputs)
    step = 1e-5
    above, below = (
        _outputs(dense(*(x + sign * step * dx for x, dx in zip(wide, directions, strict=True))))
        for sign in (1, -1)
    )
    tolerance = 3e-5 if inputs[0].real.dtype == torch.float32 else 2e-9
    for y, dy, ref, plus, minus in zip(
        _outputs(value), _outputs(tangent), _outputs(dense(*wide)), above, below, strict=True
    ):
        assert dy.shape == y.shape and dy.dtype == y.dtype and dy.device == y.device
        torch.testing.assert_close(y, ref.to(y), atol=tolerance, rtol=tolerance)
        torch.testing.assert_close(
            dy, ((plus - minus) / (2 * step)).to(dy), atol=tolerance, rtol=tolerance
        )
    _transpose(run, inputs, directions, tangent, tolerance)


def hermitian_part(x):
    return (x + x.mH) / 2


def _checked(result):
    assert bool(result.ok)
    return result.value


def _planned(query, inputs, *, form):
    plan = stx.plan(query(*inputs), limits=stx.Limits(max_dense_entries=form))

    def run(*arrays):
        return _checked(plan.results(query(*arrays)))

    return plan, run


def _solve_case(case, dtype):
    raw = _random((4, 4), dtype, 1) / 4
    diagonal = torch.arange(4, 8, dtype=raw.real.dtype).to(dtype)
    general = raw + torch.diag(diagonal)
    hermitian = hermitian_part(general)
    spd = stx.positive_definite
    form = 0
    if case == "dense_cholesky":
        data, operator, dense, prepare = (
            hermitian,
            lambda x: stx.dense(x, spd),
            lambda x: x,
            hermitian_part,
        )
    elif case == "dense_lu":
        data, operator, dense, prepare = general, stx.dense, lambda x: x, None
    elif case == "diagonal":
        data, operator, dense, prepare = diagonal, stx.diag, torch.diag, None
    elif case == "triangular":
        data, operator, dense, prepare = general, stx.triangular, torch.tril, None
    elif case in ("banded_cholesky", "banded_lu"):
        positive = case == "banded_cholesky"
        data = hermitian if positive else general
        prepare = hermitian_part if positive else None

        def operator(x):
            return stx.banded(
                (x.diagonal(-1), x.diagonal(), x.diagonal(1)),
                (-1, 0, 1),
                *((spd,) if positive else ()),
            )

        def dense(x):
            return torch.tril(torch.triu(x, -1), 1)

    elif case == "toeplitz":
        data = hermitian[:, 0]
        offsets = torch.arange(4)[:, None] - torch.arange(4)

        def operator(x):
            return stx.toeplitz(x, spd)

        def dense(x):
            return torch.where(offsets < 0, x[offsets.abs()].conj(), x[offsets])

        def prepare(dx):
            return torch.cat((dx[:1].real.to(dx), dx[1:]))

    elif case in ("circulant", "kronecker_sum"):
        data, prepare = general[:, 0], None
        offsets = (torch.arange(4)[:, None] - torch.arange(4)) % 4
        if case == "circulant":
            operator, dense = stx.circulant, lambda x: x[offsets]
        else:
            # Two commuting factors have the DFT basis in common.
            fixed = diagonal

            def operator(x):
                return stx.kron(stx.circulant(x), stx.identity(4)) + stx.kron(
                    stx.identity(4), stx.diag(fixed)
                )

            def dense(x):
                return torch.kron(x[offsets], torch.eye(4, dtype=x.dtype)) + torch.kron(
                    torch.eye(4, dtype=x.dtype), torch.diag(fixed.to(x))
                )

            form = 4
    elif case == "woodbury":
        data, prepare = raw[:, :1], None

        def operator(x):
            return stx.diag(diagonal, spd) + stx.low_rank(x)

        def dense(x):
            return torch.diag(diagonal.to(x)) + x @ x.mH

        form = 1
    elif case == "block_diagonal":
        data, prepare = general, None

        def operator(x):
            return stx.block_diag(stx.diag(x.diagonal()), stx.triangular(x))

        def dense(x):
            return torch.block_diag(torch.diag(x.diagonal()), torch.tril(x))
    else:
        assert case == "stack"
        data, prepare = torch.stack((general, 2 * general.mT)), None

        def operator(x):
            return stx.structures.mapped_direct_sum(stx.dense, x)

        def dense(x):
            return torch.block_diag(*x.unbind())

    direction = _random(data.shape, dtype, 2)
    return operator, dense, data, prepare(direction) if prepare else direction, form


@pytest.mark.parametrize(
    ("case", "rule"),
    [
        ("dense_cholesky", "cholesky"),
        ("dense_lu", "lu"),
        ("diagonal", "solve_diagonal"),
        ("triangular", "solve_triangular"),
        ("banded_cholesky", "banded_cholesky"),
        ("banded_lu", "banded_lu"),
        ("toeplitz", "solve_toeplitz"),
        ("circulant", "diagonalize_circulant"),
        ("kronecker_sum", "diagonalize_circulant"),
        ("woodbury", "woodbury"),
        ("block_diagonal", "apply_block_diagonal"),
        ("stack", "blockwise"),
    ],
)
def test_direct_solves(mode, dtype, case, rule):
    operator, dense, data, direction, form = _solve_case(case, dtype)
    size = len(dense(data))
    b = _random((size, 2), dtype, 3)
    db = _random(b.shape, dtype, 4)
    plan, run = _planned(lambda a, b: stx.solve(operator(a), b), (data, b), form=form)
    assert rule in {r.name for r in plan.rules_used}
    _check(run, lambda a, b: torch.linalg.solve(dense(a), b), (data, b), (direction, db), mode)


@pytest.mark.parametrize(
    "quantity",
    [
        "apply",
        "logdet",
        "slogdet",
        "diagonal",
        "inverse_diagonal",
        "trace",
        "quad",
        "eigvals",
        "svdvals",
        "least_squares",
        "sample",
    ],
)
def test_queries(mode, dtype, quantity):
    raw = _random((4, 4), dtype, 5) / 3
    a = hermitian_part(raw) + torch.diag(torch.arange(3, 7).to(dtype))
    da = hermitian_part(_random(a.shape, dtype, 6))
    b, db = (_random((4,), dtype, i) for i in (7, 8))

    def positive_definite_matrix(x):
        return stx.dense(x, stx.positive_definite)

    dense = stx.dense
    key = torch.tensor(23)
    noise = _random((4, 2), dtype, 23)
    queries = {
        "apply": (lambda a, b: dense(a) @ b, torch.matmul, True),
        "logdet": (
            lambda a: stx.logdet(positive_definite_matrix(a)),
            lambda a: torch.linalg.slogdet(a)[1],
            False,
        ),
        "slogdet": (lambda a: stx.slogdet(dense(a)), torch.linalg.slogdet, False),
        "diagonal": (lambda a: stx.diagonal(dense(a)), torch.diagonal, False),
        "inverse_diagonal": (
            lambda a: stx.diagonal(stx.inv(positive_definite_matrix(a))),
            lambda a: torch.linalg.inv(a).diagonal(),
            False,
        ),
        "trace": (lambda a: stx.trace(dense(a)), torch.trace, False),
        "quad": (
            lambda a, b: stx.quadratic_form(stx.inv(positive_definite_matrix(a)), b),
            lambda a, b: torch.vdot(b, torch.linalg.solve(a, b)),
            True,
        ),
        "eigvals": (
            lambda a: stx.eigvals(positive_definite_matrix(a)),
            torch.linalg.eigvalsh,
            False,
        ),
        "svdvals": (lambda a: stx.svdvals(dense(a)), torch.linalg.svdvals, False),
        "least_squares": (
            lambda a, b: stx.lstsq(dense(a), b),
            lambda a, b: torch.linalg.lstsq(a, b).solution,
            True,
        ),
        "sample": (
            lambda a: stx.sample(positive_definite_matrix(a), key, num_samples=2),
            lambda a: torch.linalg.cholesky(a) @ noise.to(a),
            False,
        ),
    }
    query, reference, has_rhs = queries[quantity]
    if quantity in ("least_squares", "svdvals"):
        a, da = a[:, :3], da[:, :3]
    if quantity in ("apply", "slogdet", "diagonal", "trace", "least_squares", "svdvals"):
        da = _random(a.shape, dtype, 6)
    if quantity == "slogdet":
        # Make the phase nontrivial and vary it along complex directions.
        a = a.clone()
        a[0, 0] *= (-1 + 0.25j) if a.is_complex() else -1
    inputs, tangents = ((a, b), (da, db)) if has_rhs else ((a,), (da,))
    plan = stx.plan(query(*inputs))
    if quantity == "sample":
        assert "cholesky" in {r.name for r in plan.rules_used}
    _check(lambda *x: _checked(plan.results(query(*x))), reference, inputs, tangents, mode)


def _action(x, a):
    return a @ x


@pytest.mark.parametrize("method", ["cg", "gmres", "lsmr"])
def test_krylov_jvp(mode, dtype, method, monkeypatch):
    raw = _random((5, 5), dtype, 12) / 4
    a = raw + 3 * torch.eye(5, dtype=dtype)
    da = _random(a.shape, dtype, 13)
    b, db = (_random((5,), dtype, i) for i in (14, 15))
    rtol = 16 * torch.finfo(a.real.dtype).eps
    if method == "cg":
        a, da = hermitian_part(a), hermitian_part(da)
        options, kernel = stx.methods.CG(rtol=rtol, max_iterations=30), "conjugate_gradient"
    elif method == "gmres":
        options = stx.methods.GMRES(rtol=rtol, max_iterations=30, restart=5, preconditioner=None)
        kernel = "gmres"
    else:
        a, da = a[:, :3], da[:, :3]
        options, kernel = stx.methods.LSMR(rtol=rtol, max_iterations=30), "lsmr"

    def query(a, b):
        properties = (stx.positive_definite,) if method == "cg" else ()
        operator = stx.linear(_action, a.shape, a.dtype, *properties, inputs=(a,))
        request = stx.lstsq if method == "lsmr" else stx.solve
        return request(operator, b, method=options)

    table = by_name("torch").kernels
    iteration = table[kernel]
    iterations = []

    def observed(*args, **kwargs):
        rhs = args[2 if method == "lsmr" else 1]
        assert forward_ad.unpack_dual(rhs).tangent is None
        iterations.append(None)
        return iteration(*args, **kwargs)

    monkeypatch.setattr(by_name("torch"), "kernels", {**table, kernel: observed})
    plan, run = _planned(query, (a, b), form=0)
    assert plan.limits.max_dense_entries == 0
    dense = (
        (lambda a, b: torch.linalg.lstsq(a, b).solution) if method == "lsmr" else torch.linalg.solve
    )
    _check(run, dense, (a, b), (da, db), mode)
    assert len(iterations) > 1


def test_sample_differentiates_its_factor_and_solve_and_logdet_hold_theirs(mode, monkeypatch):
    a = torch.tensor([[4.0, 0.5], [0.5, 3.0]])
    da = torch.tensor([[0.5, 0.25], [0.25, -1.0]])
    b = torch.tensor([1.0, 2.0])
    key = torch.tensor(3)
    table = by_name("torch").kernels
    cholesky = table["cholesky"]
    calls = []

    def observed(matrix):
        calls.append(forward_ad.unpack_dual(matrix).tangent is not None)
        return cholesky(matrix)

    monkeypatch.setattr(by_name("torch"), "kernels", {**table, "cholesky": observed})

    def queries(a):
        op = stx.dense(a, stx.positive_definite)
        return stx.solve(op, b), stx.logdet(op)

    def sample(a):
        return _checked(stx.results(stx.sample(stx.dense(a, stx.positive_definite), key)))

    def value(a):
        return tuple(map(_checked, stx.results(queries(a))))

    _jvp(value, (a,), (da,), mode)
    assert calls == [False]
    calls.clear()
    _jvp(sample, (a,), (da,), mode)
    assert calls == [False, True]


@pytest.mark.parametrize("active", ["rhs", "matrix"])
def test_partial_tangents(mode, dtype, active):
    a = _random((3, 3), dtype, 31) / 4 + 3 * torch.eye(3, dtype=dtype)
    b = _random((3,), dtype, 32)
    dx = _random((b if active == "rhs" else a).shape, dtype, 33)
    _, run = _planned(lambda a, b: stx.solve(stx.dense(a), b), (a, b), form=0)

    if mode == "func":
        function = (lambda x: run(a, x)) if active == "rhs" else (lambda x: run(x, b))
        _, tangent = _jvp(function, (b if active == "rhs" else a,), (dx,), mode)
    else:
        deltas = (None, dx) if active == "rhs" else (dx, None)
        _, tangent = _jvp(run, (a, b), deltas, mode)
    rhs = dx if active == "rhs" else -(dx @ torch.linalg.solve(a, b))
    torch.testing.assert_close(tangent, torch.linalg.solve(a, rhs))


def test_joint_exact_results_and_diagnostics(mode):
    def values(x):
        floating, exact = stx.results((stx.identity(2) @ x, stx.identity(2) @ x.to(torch.int32)))
        return floating.value, exact.value, floating.status

    b = torch.tensor([1.5, -2.5])
    db = torch.tensor([-0.5, 3.0])
    (y, exact, status), (dy, de, ds) = _jvp(values, (b,), (db,), mode)
    torch.testing.assert_close(y, b)
    torch.testing.assert_close(dy, db)
    torch.testing.assert_close(exact, b.to(torch.int32))
    assert status == stx.Status.OK
    if mode == "dual":
        assert de is None and ds is None
    else:
        torch.testing.assert_close(de, torch.zeros_like(exact))
        torch.testing.assert_close(ds, torch.zeros_like(status))

    def solve(b):
        result = stx.results(stx.solve(stx.diag(torch.tensor([2.0, 3.0])), b))
        return result.value, result.diagnostics.backward_error

    _, (_, error_tangent) = _jvp(solve, (b,), (db,), mode)
    assert error_tangent == 0


@pytest.mark.parametrize(
    ("failure", "status"),
    [
        ("singular", stx.Status.UNRESOLVED),
        ("not_positive", stx.Status.VIOLATED),
        ("no_iterations", stx.Status.NOT_CONVERGED),
        ("repeated_eigenvalues", stx.Status.OK),
    ],
)
def test_failure_masks_tangents(mode, dtype, failure, status):
    b = _random((2, 2), dtype, 40)
    a = torch.eye(2, dtype=dtype)
    if failure == "singular":
        a[-1, -1] = 0
    elif failure == "not_positive":
        a[-1, -1] = -1

    def result(a):
        props = (
            (stx.positive_definite,) if failure in ("not_positive", "repeated_eigenvalues") else ()
        )
        op = stx.dense(a, *props)
        if failure == "repeated_eigenvalues":
            return stx.results(stx.eigvals(op))
        method = (
            stx.methods.GMRES(max_iterations=0, preconditioner=None)
            if failure == "no_iterations"
            else None
        )
        return stx.results(stx.solve(op, b, method=method))

    plain = result(a)
    assert (plain.status == status).all()
    value, tangent = _jvp(lambda x: result(x).value, (a,), (torch.ones_like(a),), mode)
    if status == stx.Status.OK:
        # The eigenvalues exist, but the tangent rule cannot separate them.
        torch.testing.assert_close(value, torch.ones_like(value))
    else:
        assert torch.isnan(value).all()
    assert torch.isnan(tangent).all()


def test_transpose_along_directions_outside_the_promise(mode, dtype):
    a = hermitian_part(_random((3, 3), dtype, 45)) / 3 + 3 * torch.eye(3, dtype=dtype)
    da = _random(a.shape, dtype, 46)
    assert not torch.equal(da, da.mH)
    b = _random((3,), dtype, 47)

    def run(a):
        op = stx.dense(a, stx.positive_definite)
        queries = stx.solve(op, b), stx.logdet(op), stx.quadratic_form(stx.inv(op), b)
        return tuple(map(_checked, stx.results(queries)))

    _, tangent = _jvp(run, (a,), (da,), mode)
    _transpose(run, (a,), (da,), tangent, 3e-6 if a.real.dtype == torch.float32 else 1e-12)


@pytest.mark.parametrize("kind", ["cholesky", "lu"])
def test_band_kernels_fall_back_on_duals(mode, kind, monkeypatch):
    from structax.backends import torch_lapack

    pytest.importorskip("scipy")
    backend = by_name("torch")
    factor = backend.kernels["banded_" + kind]
    bands = torch.tensor([[4.0, 5.0, 6.0], [0.5, 0.25, 0.0]])
    if kind == "cholesky":
        options = dict(width=1)
    else:
        bands = torch.cat((torch.tensor([[0.0, 0.1, 0.5]]), bands))
        options = dict(lower=1, upper=1)
    fallback_calls = []
    eligible = torch_lapack._eager_cpu

    def observed(x):
        result = eligible(x)
        fallback_calls.append(result)
        return result

    monkeypatch.setattr(torch_lapack, "_eager_cpu", observed)

    def run(bands):
        result = factor(bands, **options)
        return result[0] if kind == "lu" else result

    direction = torch.ones_like(bands)
    primal, tangent = _jvp(run, (bands,), (direction,), mode)
    assert fallback_calls == ([False] if mode == "dual" else [])
    assert torch.isfinite(tangent).all() and torch.any(tangent != 0)
    torch.testing.assert_close(primal, run(bands))
    assert fallback_calls[-1]


@pytest.mark.parametrize("mode", ["func", "dual"])
def test_forward_holds_the_hutchpp_sketch_basis(mode):
    key = torch.tensor(12)
    a = _random((6, 6), torch.float64, 48)

    def run(a):
        return stx.compute(stx.trace(stx.dense(a), method=stx.methods.HutchPP(9), key=key))

    direction = torch.ones_like(a)
    value, tangent = _jvp(run, (a,), (direction,), mode)
    assert torch.isfinite(value) and torch.isfinite(tangent)
    _transpose(run, (a,), (direction,), tangent, 1e-10)


@pytest.mark.parametrize("transform", ["jvp_of_jvp", "vjp_of_jvp", "jvp_of_vjp", "native_backward"])
def test_second_order_transforms_are_refused(transform):
    d = torch.tensor([2.0, 3.0], requires_grad=True)
    dd = torch.ones_like(d)
    b = torch.tensor([1.0, -1.0])

    def run(d):
        return stx.compute(stx.solve(stx.diag(d), b))

    def tangent(d):
        return torch.func.jvp(run, (d,), (dd,))[1]

    with pytest.raises(stx.Unsupported, match="second derivatives of a Structax plan"):
        if transform == "jvp_of_jvp":
            torch.func.jvp(tangent, (d,), (dd,))
        elif transform == "vjp_of_jvp":
            _, transpose = torch.func.vjp(tangent, d)
            transpose(b)
        elif transform == "jvp_of_vjp":
            torch.func.jvp(torch.func.grad(lambda x: run(x).sum()), (d,), (dd,))
        else:
            _, derivative = _jvp(run, (d,), (dd,), "dual")
            torch.autograd.grad(derivative.sum(), d)


def test_a_compiled_forward_derivative_uses_the_given_tangent():
    """A compiled graph cannot differentiate the algorithm of a function with its own rule."""
    function = by_name("torch").implicit(
        lambda x: x.clone(),
        jvp=lambda arguments, directions, result: 3 * directions[0],
        vjp=lambda arguments, result, cotangent: (3 * cotangent,),
    )
    x, dx = torch.tensor([1.0, 2.0]), torch.tensor([1.0, -1.0])

    def forward(x, dx):
        return torch.func.jvp(function, (x,), (dx,))

    for call in (forward, torch.compile(forward, backend="eager")):
        value, change = call(x, dx)
        torch.testing.assert_close(value, x)
        torch.testing.assert_close(change, 3 * dx)


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_compiled_exponents_equal_those_of_an_eager_graph(dtype):
    info, frexp = torch.finfo(dtype), by_name("torch").kernels["frexp"]
    small = [0.0, -0.0, info.smallest_normal, info.smallest_normal / 8, -info.smallest_normal / 3]
    x = torch.tensor([*small, 1.0, -0.5, 3.0, info.max, info.min, torch.inf], dtype=dtype)
    mantissa, exponent = torch.compile(frexp, backend="eager")(x)
    torch.testing.assert_close(mantissa, torch.frexp(x).mantissa, rtol=0, atol=0)
    torch.testing.assert_close(exponent, torch.frexp(x).exponent, rtol=0, atol=0)


def test_vmap_reads_the_components_of_a_conjugate_view():
    kernels = by_name("torch").kernels
    x = torch.tensor([[1 + 2j, -3 - 4j], [5j, 6.0]])
    for name, expected in (
        ("imag", -x.imag),
        ("component_abs", x.real.abs().maximum(x.imag.abs())),
    ):
        torch.testing.assert_close(torch.vmap(lambda y, f=kernels[name]: f(y.conj()))(x), expected)


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_scaling_crosses_the_whole_exponent_range(dtype):
    """The power of two itself need not be representable."""
    info, ldexp = torch.finfo(dtype), by_name("torch").kernels["ldexp"]
    least, largest = info.smallest_normal, 2 / info.smallest_normal
    width = int(torch.log2(torch.tensor(largest / 2, dtype=torch.float64))) * 2 + 1
    x = torch.tensor([least, largest, 0.0, 0.0, 1.0, 1.0], dtype=dtype)
    exponent = torch.tensor([width, -width, width, -width, 4 * width, -4 * width])
    expected = torch.tensor([largest, least, 0.0, 0.0, torch.inf, 0.0], dtype=dtype)
    value, pullback = torch.func.vjp(lambda y: ldexp(y, exponent), x)
    _, change = torch.func.jvp(lambda y: ldexp(y, exponent), (x,), (x,))
    for result in (value, change, *pullback(x)):
        torch.testing.assert_close(result, expected, rtol=0, atol=0)
