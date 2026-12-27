"""The dyadic checker against `Fraction`, which takes no part in its decisions."""

import copy
import ctypes
import math
import pickle
import platform
import subprocess
import sys
from contextlib import contextmanager
from fractions import Fraction
from pathlib import Path

import numpy as np
import pytest

import structax as stx
from structax.errors import Unsupported
from structax.interop import lean
from structax.interop.lean import (
    Budget,
    Dyadic,
    DyadicCertificate,
    KernelReplay,
    TcbTier,
    Verdict,
    _bounds,
    _checked,
    _dyadic,
    theorems,
)

F = Fraction
ROOT = Path(__file__).resolve().parents[2] / "lean"
FLOATS = {"float32": (np.uint32, 23, 8), "float64": (np.uint64, 52, 11)}
# Proposed bounds keep 64 bits. Two roundings leave a relative gap below this.
SHARP = F(1, 2**61)
# The first import of Mathlib can take minutes on a cold file system.
TIMEOUT = 600


def _value(bits, dtype):
    return np.array([bits], FLOATS[dtype][0]).view(dtype)[0]


def _assert_root(enclosure, square, gap=SHARP):
    """The enclosure holds the square root of an exact fraction and is nearly a point."""
    assert 0 <= enclosure.lower <= enclosure.upper
    assert enclosure.lower**2 <= square <= enclosure.upper**2
    assert enclosure.upper - enclosure.lower <= gap * enclosure.upper


def _residual_square(a, b, y):
    rows = [_bounds._fractions(r) for r in a]
    x = _bounds._fractions(y)
    return sum(
        (
            (v - sum((u * w for u, w in zip(r, x, strict=True)), F())) ** 2
            for r, v in zip(rows, _bounds._fractions(b), strict=True)
        ),
        F(),
    )


def _solve_exactly(a, b):
    """Gauss-Jordan elimination on fractions, for a matrix with nonzero leading minors."""
    n = len(b)
    rows = [[F(float(x)) for x in r] + [F(float(v))] for r, v in zip(a, b, strict=True)]
    for k in range(n):
        rows[k] = [x / rows[k][k] for x in rows[k]]
        for i in set(range(n)) - {k}:
            rows[i] = [x - rows[i][k] * p for x, p in zip(rows[i], rows[k], strict=True)]
    return [r[-1] for r in rows]


def _band(a, width):
    n = len(a)
    band = np.full((width + 1, n), np.nan, a.dtype)
    for p in range(width + 1):
        band[p, : n - p] = np.diag(a, -p)
    return band


def _spd(seed, n, width, dtype=np.float64):
    rng = np.random.default_rng(seed)
    a = np.tril(np.triu(rng.uniform(-1, 1, (n, n)), -width), -1)
    # Row sums put every eigenvalue above four.
    a = a + a.T + np.diag(2 * width + 4 + rng.uniform(size=n))
    return a.astype(dtype)


def _shifted(a, shift):
    return np.linalg.cholesky(a - np.asarray(shift, a.dtype) * np.eye(len(a), dtype=a.dtype))


@contextmanager
def _flushing():
    """Treat subnormal numbers as zero in SSE arithmetic, as torch.set_flush_denormal does."""
    if platform.machine() != "x86_64" or not sys.platform.startswith("linux"):
        pytest.skip("needs the MXCSR register of x86-64 Linux")
    libm = ctypes.CDLL("libm.so.6")
    saved, changed = (ctypes.c_uint32 * 8)(), (ctypes.c_uint32 * 8)()
    assert libm.fegetenv(saved) == libm.fegetenv(changed) == 0
    changed[7] |= 1 << 15 | 1 << 6  # The last word is MXCSR. Set flush-to-zero and DAZ.
    assert libm.fesetenv(changed) == 0
    try:
        yield
    finally:
        assert libm.fesetenv(saved) == 0


@pytest.fixture(params=["gradual", "flushed"])
def subnormals(request):
    """Both modes of the processor. The stored bits have one meaning in each."""
    if request.param == "gradual":
        yield
        return
    with _flushing():
        for dtype in FLOATS:
            tiny = np.array([np.finfo(dtype).smallest_subnormal])
            assert np.array_equal(tiny, np.zeros(1, dtype)), "the processor did not flush"
        yield


# Decoding and arithmetic.


@pytest.mark.parametrize("dtype", FLOATS)
def test_every_exponent_decodes_to_the_value_of_the_float(dtype):
    _, fraction, exponent = FLOATS[dtype]
    rng = np.random.default_rng(1)
    for biased in range(2**exponent - 1):
        for significand in (0, 1, 2**fraction - 1, int(rng.integers(2**fraction))):
            for sign in (0, 1):
                bits = (sign << fraction + exponent) | (biased << fraction) | significand
                number = Dyadic.from_bits(bits, dtype)
                assert number.fraction == F(float(_value(bits, dtype)))
                assert Dyadic.of(_value(bits, dtype)) == number


@pytest.mark.parametrize("dtype", FLOATS)
def test_bits_without_a_finite_value_are_refused(dtype):
    _, fraction, exponent = FLOATS[dtype]
    top = (2**exponent - 1) << fraction
    sign = 1 << fraction + exponent
    for bits in (top, top | sign, top | 1, top | 1 << fraction - 1, sign << 1, -1):
        with pytest.raises(ValueError, match="not a finite"):
            Dyadic.from_bits(bits, dtype)
    assert Dyadic.from_bits(top - 1, dtype).fraction == F(float(np.finfo(dtype).max))
    for bits in (1.0, True, np.uint32(1)):
        with pytest.raises(TypeError, match="Python integer"):
            Dyadic.from_bits(bits, dtype)
    with pytest.raises(TypeError, match="float32 or float64"):
        Dyadic.from_bits(1, np.float16)


def test_arithmetic_agrees_with_fractions():
    rng = np.random.default_rng(2)
    numbers = [Dyadic(0, 0), Dyadic(0, 900), Dyadic(6, -1), Dyadic(3, 0), Dyadic(-1, -1074)]
    numbers += [
        Dyadic(int(m), int(e))
        for m, e in zip(
            rng.integers(-(2**53), 2**53, 25), rng.integers(-1074, 971, 25), strict=True
        )
    ]
    for x in numbers:
        assert ((-x).fraction, abs(x).fraction) == (-x.fraction, abs(x.fraction))
        for y in numbers:
            u, v = x.fraction, y.fraction
            assert (x + y).fraction == u + v
            assert (x - y).fraction == u - v
            assert (x * y).fraction == u * v
            assert (x <= y, x < y, x == y) == (u <= v, u < v, u == v)
    assert Dyadic(6, -1) == Dyadic(3, 0) and hash(Dyadic(6, -1)) == hash(Dyadic(3, 0))


def test_only_exact_values_become_dyadic():
    for value in (3, 0.1, np.float32(0.1), F(-7, 8), Dyadic(5, -2)):
        exact = F(float(value)) if isinstance(value, np.float32) else value
        exact = exact.fraction if isinstance(exact, Dyadic) else F(exact)
        assert Dyadic.of(value).fraction == exact
    with pytest.raises(ValueError, match="power of two"):
        Dyadic.of(F(1, 3))
    for value in (math.nan, math.inf):
        with pytest.raises((ValueError, OverflowError)):
            Dyadic.of(value)
    for value in (True, "1", np.int64(1)):
        with pytest.raises(TypeError):
            Dyadic.of(value)
    for fields in ((np.int64(1), 0), (True, 0), (1, 0.0)):
        with pytest.raises(TypeError, match="two Python integers"):
            Dyadic(*fields)


@pytest.mark.parametrize(("dtype", "exponent"), [("float32", -149), ("float64", -1074)])
def test_subnormal_scalars_keep_their_value(subnormals, dtype, exponent):
    for bits in (1, 5, 2 ** FLOATS[dtype][1] - 1):
        number = Dyadic.of(_value(bits, dtype))
        assert (number.man, number.exp) == (bits, exponent)
        negative = Dyadic.of(_value(bits | 1 << np.dtype(dtype).itemsize * 8 - 1, dtype))
        assert (negative.man, negative.exp) == (-bits, exponent)
    if dtype == "float64":
        # Parsing a literal can flush it, so take a Python float from its bits.
        number = Dyadic.of(_value(1, dtype).item())
        assert (number.man, number.exp) == (1, exponent)


@pytest.mark.parametrize("dtype", FLOATS)
def test_a_subnormal_entry_breaks_symmetry(subnormals, dtype):
    tiny = np.finfo(dtype).smallest_subnormal
    eye = np.eye(2, dtype=dtype)
    symmetric = 2 * eye
    # A defect of zero would pass here if the entry counted as zero.
    for i, j, entry in ((0, 1, tiny), (1, 0, tiny), (0, 1, -tiny)):
        matrix = symmetric.copy()
        matrix[i, j] = entry
        with pytest.raises(ValueError, match="symmetric"):
            DyadicCertificate.shifted_cholesky(matrix, eye, 1.0, defect=0.0)
        with pytest.raises(ValueError, match="symmetric"):
            DyadicCertificate.shifted_cholesky(symmetric, eye, 1.0).verify(matrix)
    opposite = symmetric.copy()
    opposite[0, 1], opposite[1, 0] = tiny, -tiny
    with pytest.raises(ValueError, match="symmetric"):
        DyadicCertificate.shifted_cholesky(opposite, eye, 1.0)


@pytest.mark.parametrize("dtype", FLOATS)
def test_a_symmetric_subnormal_entry_counts(subnormals, dtype):
    tiny = np.finfo(dtype).smallest_subnormal
    exact = F(1, 2 ** (149 if dtype == "float32" else 1074))
    eye = np.eye(2, dtype=dtype)
    matrix = 2 * eye
    matrix[0, 1] = matrix[1, 0] = tiny
    with pytest.raises(ValueError, match="check rejected"):
        DyadicCertificate.shifted_cholesky(matrix, eye, 1.0, defect=0.0)
    certificate = DyadicCertificate.shifted_cholesky(matrix, eye, 1.0, defect=tiny)
    assert certificate.enclosures[0].upper == exact
    with pytest.raises(ValueError, match="Array 0 differs"):
        certificate.verify(2 * eye)
    b, y = np.array([0, 2], dtype), np.array([0, 1], dtype)
    (column,) = certificate.solve_errors(b, y)
    assert column.enclosures[0].lower == column.enclosures[0].upper == exact
    column.verify(matrix, b, y)


def test_zeros_of_both_signs_are_symmetric(subnormals):
    matrix = np.array([[2.0, -0.0], [0.0, 2.0]])
    certificate = DyadicCertificate.shifted_cholesky(matrix, np.eye(2), 1.0, defect=0.0)
    assert certificate.enclosures[0].upper == 0
    certificate.verify(matrix)


def test_proposed_quotients_and_roots_are_outward_and_sharp():
    rng = np.random.default_rng(3)
    for _ in range(200):
        x = Dyadic(int(rng.integers(0, 2**62)), int(rng.integers(-200, 200)))
        y = Dyadic(int(rng.integers(1, 2**62)), int(rng.integers(-200, 200)))
        low, high = (_dyadic._quotient(x, y, up).fraction for up in (False, True))
        assert low <= x.fraction / y.fraction <= high
        assert high - low <= SHARP * high
        low, high = (side.fraction for side in _dyadic._root(x))
        assert low**2 <= x.fraction <= high**2
        assert high - low <= SHARP * high
    assert _dyadic._quotient(Dyadic(1, 0), Dyadic(4, 0), True) == Dyadic(1, -2)
    assert _dyadic._root(Dyadic(9, -2)) == (Dyadic(3, -1), Dyadic(3, -1))


# Differential tests of each check.


@pytest.mark.parametrize("dtype", FLOATS)
@pytest.mark.parametrize("scale", ["one", "subnormal", "tiny", "huge", "mixed"])
def test_residual_agrees_with_fractions(dtype, scale):
    rng = np.random.default_rng(4)
    info = np.finfo(dtype)
    unit = {
        "one": np.ones(3),
        "subnormal": np.full(3, info.smallest_subnormal * 5),
        "tiny": np.full(3, info.tiny),
        "huge": np.full(3, info.max / 4),
        "mixed": np.array([info.smallest_subnormal, 1, info.max / 4]),
    }[scale]
    a = (rng.uniform(-1, 1, (4, 3)) * unit).astype(dtype)
    b, y = (rng.uniform(-1, 1, (k, 2)).astype(dtype) for k in (4, 3))
    a[0, 0], b[0, 0], y[0, 0] = -0.0, 0.0, -0.0
    for j, certificate in enumerate(DyadicCertificate.residual(a, b, y)):
        (enclosure,) = certificate.enclosures
        assert certificate.kind == "residual" and certificate.stability is None
        _assert_root(enclosure, _residual_square(a, b[:, j], y[:, j]))
        certificate.verify(a, b[:, j], y[:, j])


@pytest.mark.parametrize("dtype", FLOATS)
@pytest.mark.parametrize("spread", [0, 8, 30])
def test_diagonal_solve_agrees_with_the_rational_checker(dtype, spread):
    rng = np.random.default_rng(spread)
    n = 6
    d = (rng.choice([-1, 1], n) * 2.0 ** rng.uniform(-spread, spread, n)).astype(dtype)
    d[0] = 3
    b = rng.normal(size=(n, 3)).astype(dtype)
    y = b / d[:, None]
    rational = _bounds.Diagonal.products((d,), {(0,)})[(0,)]
    budgets = Budget.diagonal(d).solve_errors((d,), b, y)
    certificates = DyadicCertificate.diagonal_solve(d, b, y)
    for j, (certificate, budget) in enumerate(zip(certificates, budgets, strict=True)):
        reference = rational.check(1, j, b[:, j], y[:, j])
        residual, forward = certificate.enclosures
        _assert_root(residual, reference.residual_squared)
        # The reciprocal of three and of most entries is not dyadic.
        _assert_root(forward, reference.forward_squared_exact, 2 * SHARP)
        assert forward.upper**2 <= reference.forward_squared * (1 + 4 * SHARP)
        for ours, theirs in ((residual, budget.residual), (forward, budget.forward)):
            assert max(ours.lower, theirs.lower) <= min(ours.upper, theirs.upper)


def test_row_errors_do_not_pay_for_the_condition_number():
    d, b = np.array([1.0, 2.0**-40]), np.ones(2)
    y = np.array([1 + 2.0**-52, 2.0**40])
    (certificate,) = DyadicCertificate.diagonal_solve(d, b, y)
    forward = certificate.enclosures[1]
    assert forward.lower == forward.upper == F(1, 2**52)
    (budget,) = Budget.diagonal(d).solve_errors((d,), b, y)
    assert budget.forward.upper == 2**40 * forward.upper


@pytest.mark.parametrize("dtype", FLOATS)
def test_diagonal_solve_of_extreme_entries(dtype):
    info = np.finfo(dtype)
    tiny, huge = info.smallest_subnormal, info.max
    d = np.array([3 * tiny, huge, 1, -info.tiny], dtype)
    b = np.array([tiny, huge, -0.0, tiny], dtype)
    y = np.array([0.25, 1, 0.0, 0], dtype)
    (certificate,) = DyadicCertificate.diagonal_solve(d, b, y)
    exact = [F(float(v)) - F(float(u)) / F(float(w)) for v, u, w in zip(y, b, d, strict=True)]
    _assert_root(certificate.enclosures[1], sum(e * e for e in exact), 2 * SHARP)


@pytest.mark.parametrize("dtype", FLOATS)
@pytest.mark.parametrize("width", [0, 1, 3, 6])
def test_shifted_defect_agrees_with_fractions(dtype, width):
    n, shift = 7, 1.5
    a = _spd(width, n, width, dtype)
    factor = _shifted(a, shift)
    entries, lower = ([_bounds._fractions(r) for r in m] for m in (a, np.tril(factor)))
    defect = [
        [
            entries[i][j]
            - (F(shift) if i == j else 0)
            - sum(lower[i][k] * lower[j][k] for k in range(n))
            for j in range(n)
        ]
        for i in range(n)
    ]
    largest = max(sum(map(abs, r)) for r in defect)
    banded = DyadicCertificate.shifted_cholesky(
        _band(a, width), _band(factor, width), shift, banded=True
    )
    dense = DyadicCertificate.shifted_cholesky(a, factor, shift)
    for certificate in (banded, dense):
        bound, eigenvalue = certificate.enclosures
        assert bound.lower is None and eigenvalue.upper is None
        assert largest <= bound.upper <= largest * (1 + SHARP)
        assert certificate.stability.coercivity == eigenvalue.lower == F(shift) - bound.upper
    assert banded.enclosures == dense.enclosures
    least = np.linalg.eigvalsh(a.astype(float))[0]
    assert 1 < float(eigenvalue.lower) <= least
    assert float(bound.upper) >= np.linalg.norm(np.array(defect, float), 2) * (1 - 1e-9)


@pytest.mark.parametrize("dtype", FLOATS)
@pytest.mark.parametrize("banded", [False, True])
def test_solution_errors_enclose_the_exact_distance(dtype, banded):
    n, width = 6, 2
    a = _spd(11, n, width, dtype)
    factor = _shifted(a, 3.0)
    stored = (_band(a, width), _band(factor, width)) if banded else (a, factor)
    certificate = DyadicCertificate.shifted_cholesky(*stored, 3.0, banded=banded)
    b = np.random.default_rng(5).normal(size=(n, 3)).astype(dtype)
    y = np.linalg.solve(a, b).astype(dtype)
    y[0, 2] += 1
    for j, column in enumerate(certificate.solve_errors(b, y)):
        residual, forward = column.enclosures
        _assert_root(residual, _residual_square(a, b[:, j], y[:, j]))
        exact = _solve_exactly(a, b[:, j])
        square = sum((F(float(v)) - x) ** 2 for v, x in zip(y[:, j], exact, strict=True))
        assert 0 < forward.lower**2 <= square <= forward.upper**2
        assert column.kind == "cholesky_solve"
        column.verify(stored[0], b[:, j], y[:, j])
        tolerance = F(1, 1000)
        assert forward.decide(tolerance) is (Verdict.FAIL if j == 2 else Verdict.PASS)


def test_an_exact_answer_has_no_error():
    a, factor = np.array([[5.0, 2.0], [2.0, 6.0]]), np.array([[2.0, 0.0], [1.0, 2.0]])
    certificate = DyadicCertificate.shifted_cholesky(a, factor, 1.0)
    (column,) = certificate.solve_errors(np.array([7.0, 8.0]), np.ones(2))
    assert all(e.lower == e.upper == 0 for e in column.enclosures)


def test_enclosures_enter_a_budget():
    d, u = np.array([2.0, 3.0]), np.array([[0.1], [0.3]])
    (certificate,) = DyadicCertificate.residual(u, u[:, 0], np.array([0.75]))
    budget = Budget.diagonal(d).observe(certificate.enclosures[0])
    assert budget.error.upper == certificate.enclosures[0].upper > 0


# Refusals.


def test_failed_columns_stay_separate():
    d = np.array([2.0, 4.0])
    b = np.array([[1.0, np.inf, 1.0], [1.0, 1.0, 1.0]])
    y = np.array([[0.5, 1.0, np.nan], [0.25, 1.0, 1.0]])
    solved, *failed = DyadicCertificate.diagonal_solve(d, b, y)
    assert failed == [None, None]
    assert solved.enclosures[1].upper == 0
    assert DyadicCertificate.residual(np.diag(d), b, y)[1:] == (None, None)
    shifted = DyadicCertificate.shifted_cholesky(np.diag(d), np.eye(2), 1.0, defect=2.0)
    with pytest.raises(ValueError, match="not smaller than the shift"):
        shifted.solve_errors(b, y)
    shifted = DyadicCertificate.shifted_cholesky(np.diag(d), np.diag([1.0, 1.75]), 1.0)
    good, *failed = shifted.solve_errors(b, y)
    assert failed == [None, None] and good.enclosures[0].upper == 0


@pytest.mark.parametrize("bad", [np.nan, np.inf, -np.inf])
def test_a_matrix_that_is_not_finite_is_refused(bad):
    b = np.ones(2)
    matrix = np.array([[2.0, 0.0], [0.0, bad]])
    with pytest.raises(ValueError, match="not finite"):
        DyadicCertificate.residual(matrix, b, b)
    with pytest.raises(ValueError, match="finite nonzero"):
        DyadicCertificate.diagonal_solve(np.diag(matrix), b, b)
    with pytest.raises(ValueError, match="finite"):
        DyadicCertificate.shifted_cholesky(matrix, np.eye(2), 1.0)
    with pytest.raises(ValueError, match="matrix has an entry"):
        DyadicCertificate.shifted_cholesky(np.array([[1.0, bad]]), b[None], 1.0, banded=True)
    with pytest.raises(ValueError, match="factor has an entry"):
        DyadicCertificate.shifted_cholesky(np.eye(2), matrix, 1.0)


def test_inputs_outside_the_contract_are_refused():
    b = np.ones(2)
    eye = np.eye(2)
    for zero in (0.0, -0.0):
        with pytest.raises(ValueError, match="nonzero"):
            DyadicCertificate.diagonal_solve(np.array([1.0, zero]), b, b)
    with pytest.raises(TypeError, match="same dtype"):
        DyadicCertificate.residual(eye, b, b.astype(np.float32))
    for dtype in (np.complex128, np.int64, np.float16, np.dtype(">f8")):
        with pytest.raises(TypeError, match="float32 or float64"):
            DyadicCertificate.residual(eye.astype(dtype), b, b)
    with pytest.raises(ValueError, match="rows with equal columns"):
        DyadicCertificate.residual(eye, b, np.ones((2, 1)))
    with pytest.raises(ValueError, match="symmetric"):
        DyadicCertificate.shifted_cholesky(np.array([[1.0, 0.0], [0.5, 1.0]]), eye, 0.5)
    with pytest.raises(ValueError, match="factor of shape"):
        DyadicCertificate.shifted_cholesky(eye, np.eye(3), 0.5)
    with pytest.raises(ValueError, match="more rows"):
        DyadicCertificate.shifted_cholesky(np.ones((3, 2)), np.ones((3, 2)), 0.5, banded=True)
    with pytest.raises(ValueError, match="shifted_cholesky certificate"):
        DyadicCertificate.residual(eye, b, b)[0].solve_errors(b, b)


def test_a_success_flag_proves_nothing():
    # This factorization succeeds on the wrong matrix. Its defect is as large as the shift.
    a = np.array([[1.0, 2.0], [2.0, 1.0]])
    factor = np.linalg.cholesky(np.array([[1.0, 0.0], [0.0, 1.0]]))
    certificate = DyadicCertificate.shifted_cholesky(a, factor, 1.0)
    assert certificate.stability.coercivity == -2 <= np.linalg.eigvalsh(a)[0]
    with pytest.raises(ValueError, match="not smaller than the shift"):
        certificate.solve_errors(np.ones(2), np.ones(2))


@pytest.mark.parametrize("banded", [False, True])
def test_a_defect_one_unit_too_small_is_rejected(banded):
    a = _spd(3, 5, 1)
    factor = _shifted(a, 2.0)
    stored = (_band(a, 1), _band(factor, 1)) if banded else (a, factor)

    def claim(defect):
        return DyadicCertificate.shifted_cholesky(*stored, 2.0, defect=defect, banded=banded)

    witness = claim(None)._witness
    exact = _dyadic._largest(witness._row_sums(claim(None)._arrays[0].values()))
    assert claim(exact).enclosures[0].upper == exact.fraction > 0
    with pytest.raises(ValueError, match="shifted_cholesky check rejected"):
        claim(Dyadic(exact.man - 1, exact.exp))
    with pytest.raises(ValueError, match="rejected"):
        claim(-1.0)
    with pytest.raises(ValueError, match="power of two"):
        claim(F(1, 3))


# Forgery.


def _certificates():
    rng = np.random.default_rng(9)
    a = _spd(8, 3, 1)
    b = rng.normal(size=3)
    y = np.linalg.solve(a, b)
    d = np.array([3.0, -7.0, 0.3])
    shifted = DyadicCertificate.shifted_cholesky(a, _shifted(a, 2.5), 2.5)
    band = DyadicCertificate.shifted_cholesky(
        _band(a, 1), _band(_shifted(a, 2.5), 1), 2.5, banded=True
    )
    return {
        "residual": (DyadicCertificate.residual(a, b, y)[0], (a, b, y)),
        "diagonal_solve": (DyadicCertificate.diagonal_solve(d, b, b / d)[0], (d, b, b / d)),
        "shifted_cholesky": (shifted, (a,)),
        "cholesky_solve": (band.solve_errors(b, y)[0], (_band(a, 1), b, y)),
    }


CERTIFICATES = _certificates()


def _forge(certificate, name, value):
    forged = copy.copy(certificate)
    object.__setattr__(forged, name, value)
    return forged


def _tightened(kind):
    """Every claimed number of a witness, moved inward by one unit in its last place."""
    witness = CERTIFICATES[kind][0]._witness

    def nudge(x, step):
        return Dyadic(x.man + step, x.exp)

    if kind == "residual":
        yield witness._replace(lower=nudge(witness.lower, 1))
        yield witness._replace(upper=nudge(witness.upper, -1))
        return
    if kind == "shifted_cholesky":
        yield witness._replace(defect=nudge(witness.defect, -1))
        return
    for i, name in enumerate(witness.bounds._fields):
        side = nudge(witness.bounds[i], 1 if name.endswith("lower") else -1)
        yield witness._replace(bounds=witness.bounds._replace(**{name: side}))
    if kind == "diagonal_solve":
        for i in range(3):
            for name, step in (("lower", 1), ("upper", -1)):
                rows = list(getattr(witness, name))
                rows[i] = nudge(rows[i], step)
                yield witness._replace(**{name: tuple(rows)})
    else:
        yield witness._replace(norm=nudge(witness.norm, -1))
        shared = witness.shifted
        yield witness._replace(shifted=shared._replace(defect=nudge(shared.defect, -1)))


@pytest.mark.parametrize("kind", CERTIFICATES)
def test_a_bound_one_unit_too_tight_is_rejected(kind):
    certificate, arrays = CERTIFICATES[kind]
    certificate.verify(*arrays)
    forgeries = list(_tightened(kind))
    assert forgeries
    for witness in forgeries:
        assert not witness.accepts(certificate._arrays)
        with pytest.raises(ValueError, match="check rejected"):
            _forge(certificate, "_witness", witness).verify(*arrays)


@pytest.mark.parametrize("kind", CERTIFICATES)
def test_a_changed_input_bit_is_rejected(kind):
    certificate, arrays = CERTIFICATES[kind]
    for i, array in enumerate(arrays):
        changed = array.copy()
        changed.flat[0] = np.nextafter(changed.flat[0], np.inf)
        with pytest.raises(ValueError, match=f"Array {i} differs"):
            certificate.verify(*arrays[:i], changed, *arrays[i + 1 :])
        with pytest.raises(ValueError, match=f"Array {i} differs|Expected"):
            certificate.verify(*arrays[:i], array.astype(np.float32), *arrays[i + 1 :])
    with pytest.raises(ValueError, match=f"Expected {len(arrays)} arrays"):
        certificate.verify(*arrays, arrays[0])


def test_a_zero_of_the_other_sign_is_another_input():
    a, b, y = np.eye(2), np.zeros(2), np.zeros(2)
    (certificate,) = DyadicCertificate.residual(a, b, y)
    certificate.verify(a, b, y)
    with pytest.raises(ValueError, match="Array 1 differs"):
        certificate.verify(a, -b, y)


@pytest.mark.parametrize("kind", CERTIFICATES)
def test_stored_evidence_is_derived_again(kind):
    certificate, arrays = CERTIFICATES[kind]
    claim = copy.copy(certificate.enclosures[0])
    object.__setattr__(claim, "upper", claim.upper / 2 if kind != "residual" else claim.lower)
    forgeries = [
        ("enclosures", (claim, *certificate.enclosures[1:])),
        ("enclosures", certificate.enclosures[1:]),
        (
            "enclosures",
            certificate._witness.claims(TcbTier.KERNEL_REPLAYED),
        ),
        ("kind", "residual" if kind != "residual" else "diagonal_solve"),
        ("stability", Budget.diagonal(np.array([9.0])).stability),
    ]
    for name, value in forgeries:
        with pytest.raises(ValueError, match=f"The {name} of this certificate"):
            _forge(certificate, name, value).verify(*arrays)


def test_bits_and_witnesses_must_have_exact_types():
    certificate, arrays = CERTIFICATES["residual"]
    stored = certificate._arrays
    first = stored[1]
    for changed in (
        first._replace(rows=(tuple(map(np.uint64, first.rows[0])),)),
        first._replace(rows=(first.rows[0][:2],)),
        first._replace(format="binary32"),
        first._replace(format="binary16"),
        tuple(first),
    ):
        with pytest.raises(ValueError, match="malformed"):
            _forge(certificate, "_arrays", (stored[0], changed, stored[2])).verify(*arrays)
    matrix = stored[0]
    ragged = (matrix.rows[0], (*matrix.rows[1], 0))
    for shape, rows in (
        ((*matrix.shape, 1), matrix.rows),
        ((2, 3, 4), ragged),
        (tuple(map(np.int64, matrix.shape)), matrix.rows),
        ((True, 3), matrix.rows[:1]),
    ):
        changed = matrix._replace(shape=shape, rows=rows)
        assert not _dyadic._well_formed(certificate._witness, (changed, *stored[1:]))
    # Bits of another array pass the check on their own and then fail the comparison.
    nan = first._replace(rows=((0x7FF8 << 48, *first.rows[0][1:]),))
    with pytest.raises(ValueError, match="check rejected"):
        _forge(certificate, "_arrays", (stored[0], nan, stored[2])).verify(*arrays)
    lower = copy.copy(certificate._witness.lower)
    object.__setattr__(lower, "man", np.int64(1))
    witness = certificate._witness._replace(lower=lower)
    with pytest.raises(TypeError, match="two Python integers"):
        _forge(certificate, "_witness", witness).verify(*arrays)
    for witness in (None, (Dyadic(0, 0), Dyadic(1, 99))):
        with pytest.raises(TypeError, match="known witness"):
            _forge(certificate, "_witness", witness).verify(*arrays)


@pytest.mark.parametrize("name", ["format", "layout", "source"])
def test_a_string_that_formats_itself_differently_is_rejected(name, monkeypatch):
    class Text(str):
        def __format__(self, spec):
            return "binary64"

    monkeypatch.setattr(_checked, "_check", lambda *args: pytest.fail("Lean was started"))
    one = np.ones(1, np.float32)
    (certificate,) = DyadicCertificate.residual(one[None], one, one)
    stored = tuple(s._replace(**{name: Text(getattr(s, name))}) for s in certificate._arrays)
    with pytest.raises(ValueError, match="malformed"):
        _forge(certificate, "_arrays", stored).replay(ROOT)


def test_evidence_has_no_constructor():
    for kind in (DyadicCertificate, KernelReplay):
        with pytest.raises(TypeError):
            kind()
        with pytest.raises(TypeError, match="cannot be subclassed"):
            type("Forged", (kind,), {})
    with pytest.raises(TypeError, match="cannot be subclassed"):
        type("Forged", (Dyadic,), {})


# Trust tiers.


@pytest.mark.parametrize("kind", CERTIFICATES)
def test_python_never_issues_the_kernel_tier(kind, monkeypatch):
    certificate, _ = CERTIFICATES[kind]
    assert certificate.tcb_tier is TcbTier.INDEPENDENTLY_CHECKED
    assert {e.tcb_tier for e in certificate.enclosures} == {TcbTier.INDEPENDENTLY_CHECKED}
    assert any("Python" in item for item in certificate.trusted)

    def refuse(*args):
        raise _checked.ProofRejected("no proof")

    monkeypatch.setattr(_checked, "_check", refuse)
    with pytest.raises(_checked.ProofRejected, match="no proof"):
        certificate.replay(ROOT)
    assert certificate.tcb_tier is TcbTier.INDEPENDENTLY_CHECKED


def test_replay_rechecks_before_it_runs_lean(monkeypatch):
    monkeypatch.setattr(_checked, "_check", lambda *args: pytest.fail("Lean was started"))
    for kind, (certificate, _) in CERTIFICATES.items():
        for witness in _tightened(kind):
            with pytest.raises(ValueError, match="check rejected"):
                _forge(certificate, "_witness", witness).replay(ROOT)
    large = np.eye(16)
    (certificate,) = DyadicCertificate.residual(large, np.ones(16), np.ones(16))
    with pytest.raises(Unsupported, match="256 stored numbers, not 288"):
        certificate.replay(ROOT)


@pytest.mark.slow
@pytest.mark.parametrize("kind", CERTIFICATES)
def test_the_kernel_replays_an_instance(lean_library, kind):
    certificate, _ = CERTIFICATES[kind]
    replay = certificate.replay(ROOT, timeout=TIMEOUT)
    assert type(replay) is KernelReplay and replay.kind == kind
    assert replay.tcb_tier is TcbTier.KERNEL_REPLAYED
    assert len(replay.enclosures) == len(certificate.enclosures)
    text = (replay.kind, replay.source, replay.toolchain, replay.mathlib_revision)
    assert all(type(value) is str for value in text)
    for proved, checked in zip(replay.enclosures, certificate.enclosures, strict=True):
        assert proved.tcb_tier is TcbTier.KERNEL_REPLAYED
        assert (proved.quantity, proved.lower, proved.upper) == (
            checked.quantity,
            checked.lower,
            checked.upper,
        )
    for stored in certificate._arrays:
        assert all(str(bits) in replay.source for row in stored.rows for bits in row)
    assert "native_decide" not in replay.source
    assert not any("Python copy" in item for item in replay.trusted)


@pytest.mark.slow
def test_the_kernel_replays_single_precision_and_subnormals(lean_library):
    tiny = np.finfo(np.float32).smallest_subnormal
    d = np.array([3 * tiny, -3], np.float32)
    b = np.array([tiny, -0.0], np.float32)
    (certificate,) = DyadicCertificate.diagonal_solve(d, b, np.array([0.25, 0], np.float32))
    replay = certificate.replay(ROOT, timeout=TIMEOUT)
    forward = replay.enclosures[1]
    assert forward.lower < F(1, 12) < forward.upper
    assert "binary32" in replay.source and str(2**31) in replay.source


@pytest.mark.slow
@pytest.mark.parametrize("kind", CERTIFICATES)
def test_the_kernel_rejects_a_bound_one_unit_too_tight(lean_library, kind):
    # Skip the Python check, so that only the kernel can notice.
    certificate, _ = CERTIFICATES[kind]
    environment = _checked._environment(ROOT)
    *_, witness = _tightened(kind)
    source = _dyadic._source(_forge(certificate, "_witness", witness))
    with pytest.raises(_checked.ProofRejected):
        _checked._check(source, environment, TIMEOUT)
    # The rejection is a decision and not a limit. The kernel proves the opposite.
    start, end = source.index("theorem accepted0"), source.index("end Replay")
    claim = source[start:].split("\n", 1)[0]
    refuted = source[:start] + claim.replace("= true", "= false") + "\n" + source[end:]
    _checked._check(refuted.replace("Replay.replayed", "Replay.accepted0"), environment, TIMEOUT)


@pytest.mark.slow
@pytest.mark.parametrize(
    ("before", "after", "failure"),
    [
        ("decide +kernel", "native_decide", "unexpected dependency"),
        ("by decide +kernel", "sorry", "sorry"),
        ("Set.Icc lo.toReal hi.toReal", "Set.Icc hi.toReal lo.toReal", "mismatch"),
        ("vector binary64 3 b", "vector binary64 3 y", "mismatch"),
        ("[[", "[[9218868437227405312, ", "false"),
    ],
    ids=["native", "sorry", "statement", "operand", "infinity"],
)
def test_only_a_kernel_proof_of_the_statement_is_accepted(lean_library, before, after, failure):
    certificate, _ = CERTIFICATES["residual"]
    source = _dyadic._source(certificate)
    assert source.count(before) == 1
    with pytest.raises(_checked.ProofRejected, match=failure):
        _checked._check(source.replace(before, after), _checked._environment(ROOT), TIMEOUT)


# The Lean module.


def _lean(path):
    return subprocess.run(
        ["lake", "env", "lean", "-DwarningAsError=true", str(path)],
        cwd=ROOT,
        text=True,
        capture_output=True,
        timeout=TIMEOUT,
    )


@pytest.mark.slow
def test_decoding_and_soundness_examples(lean_library):
    check = _lean(ROOT.parent / "tests/fixtures/proofs/DyadicChecker.lean")
    assert check.returncode == 0, check.stdout + check.stderr
    assert not check.stdout and not check.stderr


@pytest.mark.slow
def test_the_dyadic_theorems_use_only_standard_axioms(lean_library, tmp_path):
    names = sorted(
        n for n in theorems(lean_root=ROOT) if n.startswith("Structax.ErrorBounds.Dyadic.")
    )
    assert {"residual_sound", "diagonal_sound", "defect_sound", "band_sound"} <= {
        name.rsplit(".", 1)[1] for name in names
    }
    path = tmp_path / "Audit.lean"
    path.write_text("import Structax\nimport Lean\n" + _checked._audit(*names))
    audit = _lean(path)
    assert audit.returncode == 0 and not audit.stdout, audit.stdout + audit.stderr


@pytest.mark.parametrize("timeout", [True, False, 0, -1, math.nan, math.inf, "1", 1j, None])
def test_replay_timeout_is_validated_before_lean(timeout, monkeypatch):
    monkeypatch.setattr(_checked, "_check", lambda *args: pytest.fail("Lean was started"))
    certificate, _ = CERTIFICATES["residual"]
    with pytest.raises(ValueError, match="timeout"):
        certificate.replay(ROOT, timeout=timeout)
    with stx.use_backend("numpy"):
        plan = stx.plan(stx.solve(stx.diag(np.ones(2)), np.ones((2, 1))))
        with pytest.raises(ValueError, match="timeout"):
            lean.check(plan, lean_root=ROOT, timeout=timeout)


def test_replay_resolves_the_project_and_checks_for_drift(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    Path("project").symlink_to(ROOT, target_is_directory=True)
    certificate, _ = CERTIFICATES["residual"]
    pins = _checked._environment(ROOT)
    reads = []
    environment = _checked._environment

    def read(root):
        reads.append(root)
        return environment(root)

    def drift(source, snapshot, remaining):
        assert snapshot == pins and 0 < remaining <= 2
        monkeypatch.setattr(_checked, "_ALLOWED_AXIOMS", ("propext",))

    monkeypatch.setattr(_checked, "_environment", read)
    monkeypatch.setattr(_checked, "_check", drift)
    with pytest.raises(_checked.CheckerProtocolError, match="environment changed"):
        certificate.replay("project", timeout=2)
    assert reads == [ROOT, ROOT]


@pytest.mark.parametrize("change", ["none", "stderr", "padding", "toolchain", "mathlib"])
def test_kernel_replay_requires_exact_confirmation(change, monkeypatch):
    certificate, _ = CERTIFICATES["residual"]
    pins = _checked._environment(ROOT)

    def run(command, **options):
        if command[0] == "lake":
            assert options["env"]["ELAN_TOOLCHAIN"] == pins.toolchain
            version = "0.0.0" if change == "toolchain" else pins.version
            output = f"ready with Lean {version}\nchecked with Lean {version}\n"
            if change == "padding":
                output += "\n"
            return subprocess.CompletedProcess(
                command, 0, output, "warning" if change == "stderr" else ""
            )
        assert command == ["git", "rev-parse", "HEAD"] and options["cwd"] == pins.mathlib
        revision = "0" * 40 if change == "mathlib" else pins.mathlib_revision
        return subprocess.CompletedProcess(command, 0, revision + "\n", "")

    monkeypatch.setattr(_checked.subprocess, "run", run)
    if change == "none":
        replay = certificate.replay(ROOT, timeout=2.5)
        assert replay.toolchain == pins.toolchain
        assert replay.mathlib_revision == pins.mathlib_revision
    else:
        with pytest.raises(_checked.CheckerProtocolError):
            certificate.replay(ROOT)


def test_issued_evidence_cannot_be_pickled(monkeypatch):
    monkeypatch.setattr(_checked, "_check", lambda *args: None)
    certificate, arrays = CERTIFICATES["residual"]
    replay = certificate.replay(ROOT)
    budget = Budget.dense(arrays[0])
    for evidence in (certificate, replay, budget):
        for protocol in range(pickle.HIGHEST_PROTOCOL + 1):
            with pytest.raises(TypeError):
                pickle.dumps(evidence, protocol=protocol)
        with pytest.raises(TypeError):
            copy.deepcopy(evidence)
    with pytest.raises(TypeError):
        copy.copy(replay)
    copy.copy(certificate).verify(*arrays)
    assert copy.copy(budget).norm == budget.norm
