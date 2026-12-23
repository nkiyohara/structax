"""Exercise field-derived extension behavior without importing a provider registry."""

from dataclasses import dataclass, replace

import numpy as np
import pytest
from support.operator_cases import Rectangular, operator_cases

import structax as stx
from structax.checks import joint_backward_error_bound
from structax.errors import Unsupported
from structax.fields import map_leaves, static, status_field
from structax.operators import NormBounds, Operator, Zero, same
from structax.serialization import save_operator


@dataclass(frozen=True, repr=False, eq=False)
class Checked(Operator):
    parts: tuple
    code: object = status_field(lambda _: 4)
    count: int = static(default=1)

    @property
    def shape(self):
        return self.parts[0].shape

    @property
    def dtype(self):
        return self.parts[0].dtype

    def action(self, x, apply_operand):
        return sum(apply_operand(a, x) for a in self.parts)


def test_minimal_non_self_adjoint_operator(tmp_path):
    with stx.use_backend("numpy"):
        matrix = np.arange(6.0).reshape(2, 3)
        a = Rectangular(matrix)
        x = np.arange(3.0)
        limits = stx.Limits(max_dense_entries=0)
        q = a @ x
        p = stx.plan(q, limits=limits)
        np.testing.assert_allclose(p(q), matrix @ x)
        assert int(p._program.work.flops) > 0
        assert a.direct_cost(q) is None
        assert a.norm_bounds() == NormBounds()
        assert a.H.shape == (3, 2) and a.H.H is a
        with pytest.raises(stx.PlanningError):
            stx.plan(a.H @ np.ones(2), limits=limits)
        with pytest.raises(Unsupported):
            save_operator(a, tmp_path / "unregistered")
        with pytest.raises(Unsupported):
            a.action_variation(x, apply_operand=None, vary_operand=None, storage_tangent=None)


def test_child_roles_and_status():
    with stx.use_backend("numpy"):
        a = Rectangular(np.eye(2))
        b = replace(a, entries=np.ones((2, 2)))
        status = np.int32(1)
        pair = Checked((a, a), status)
        assert pair.operands() == (a, a)
        assert pair.stored_statuses == (status,)
        assert a.structure_key() == b.structure_key()
        assert a.structure_key() != Rectangular(np.eye(3)).structure_key()
        assert pair.with_operands((a, b)).parts == (a, b)
        with pytest.raises(ValueError):
            pair.with_operands((a,))
        with pytest.raises(ValueError):
            pair.with_operands((a, b, b))
        answer = stx.results(pair @ np.ones(2), limits=stx.Limits(max_dense_entries=0))
        assert int(answer.status) == 1


def test_orientation_and_reconstruction_laws():
    with stx.use_backend("numpy"):
        x = np.arange(9.0).reshape(3, 3) + 1j
        a = stx.dense(x)
        ops = (
            a,
            stx.diag(x[0]),
            stx.structures.dct(3),
            stx.structures.dft(3),
            stx.structures.dst(3),
            a + a.H,
            a @ a,
            stx.kron(a, a),
            stx.block_diag(a, a),
        )
        for op in (*ops, *operator_cases()):
            changed = map_leaves(op, lambda _, x: np.ones_like(x) if hasattr(x, "dtype") else x)
            assert op.structure_key() == changed.structure_key(), type(op)
            hash(op.structure_key())
            assert same(op.with_operands(op.operands()), op)
            for by in ("plain", "transpose", "adjoint", "conjugate"):
                assert same(op.oriented(by).oriented(by), op)
        q = stx.structures.dct(3)
        assert isinstance(q @ q.H, type(stx.identity(3)))
        assert isinstance(stx.linalg.null_space(q), Zero)


def test_bounds_and_checked_columns():
    with stx.use_backend("numpy"):
        d = stx.diag(np.array([2.0, -3.0]))
        assert d.norm_bounds() == NormBounds(3, 3)
        assert stx.dense(np.eye(3)).norm_bounds().lower == 1
        x = np.array([[1.0, 0.0, 1.0], [0.0, 0.0, 0.0]])
        y = d.matvec(x)
        b = np.array([[1.0, 0.0, 2.0], [0.0, 0.0, 0.0]])
        for bounds in (NormBounds(), NormBounds(upper=1e20)):
            np.testing.assert_allclose(joint_backward_error_bound(y, x, b, bounds), [1 / 3, 0, 0])
        np.testing.assert_allclose(
            joint_backward_error_bound(y, x, b, NormBounds(lower=3)), [0.25, 0, 0]
        )


def test_loose_upper_cannot_hide_a_bad_answer_in_an_executable_solve():
    from structax.operators import Inverse
    from structax.queries import Apply
    from structax.rules import reduction

    class Loose(Rectangular):
        def norm_bounds(self):
            return NormBounds(upper=1.0e20)

    @reduction(Apply, where=lambda a: isinstance(a.operand, Loose))
    def inaccurate(a: Inverse, vector):
        return 2 * vector

    with stx.use_backend("numpy"):
        a = Loose(np.eye(2))
        b = np.eye(2)
        b[:, 1] = 0
        r = stx.results(
            stx.solve(a, b),
            rules=stx.api.default_rules.extend(inaccurate),
            limits=stx.Limits(max_dense_entries=0, max_column_loops=0),
        )
        np.testing.assert_allclose(r.diagnostics.backward_error, [1 / 3, 0])
        assert r.status[0] != 0 and r.status[1] == 0


@pytest.mark.parametrize("complex_values", [False, True])
def test_shifted_rank_and_gram_lower_bounds(complex_values):
    # The trace estimate cannot assume Hermitian factors or positive weights.
    rng = np.random.default_rng(1)
    with stx.use_backend("numpy"):
        u, v = rng.normal(size=(2, 13, 3))
        w = np.array([-3.0, 2.0, 1.0])
        if complex_values:
            u = u + 1j * v
            w = w + 2j
        d = np.arange(1.0, 14.0)
        update = stx.einsum("ir,r,jr->i|j", u, w, v)
        gram = stx.dense(u)
        for operator, matrix in (
            (update, (u * w) @ v.T),
            (stx.diag(d) + update, np.diag(d) + (u * w) @ v.T),
            (
                stx.identity(3) + gram.H @ stx.diag(d) @ gram,
                np.eye(3) + u.conj().T @ (d[:, None] * u),
            ),
        ):
            bounds = operator.norm_bounds()
            assert bounds.lower is not None
            assert 0 <= bounds.lower <= np.linalg.norm(matrix, 2) * (1 + 1e-12)


def test_storage_orientation_is_distinct_from_operator_orientation():
    a = stx.dense(np.array([[1j, 2.0], [3.0, 4.0]]))
    np.testing.assert_array_equal(a.H.in_orientation(a.matrix), a.matrix.conj().T)
    with pytest.raises(TypeError, match="orientation"):
        a.oriented(a.matrix)


def test_conditional_solve_bounds_keep_column_failures():
    from structax.checks import solve_error_bounds

    with stx.use_backend("numpy"):
        rhs = np.array([[1.0, np.nan], [2.0, 1.0]], dtype=np.float32)
        diagonal = np.array([3.0, 5.0], dtype=rhs.dtype)
        result = stx.results(stx.solve(stx.diag(diagonal), rhs))
        assert result.status[0] == 0 and result.status[1] != 0
        missing = solve_error_bounds(result)
        assert missing.forward_error_upper is None and missing.missing
        assert missing.residual_norm is result.diagnostics.residual_norm
        report = solve_error_bounds(result, inverse_norm_upper=1.0)
        assert report.missing is None
        assert report.forward_error_upper.dtype == report.residual_norm.dtype == rhs.dtype
        assert report.forward_error_upper[0] == report.residual_norm[0]
        assert np.isnan(report.forward_error_upper[1])
        for invalid in (-1.0, np.inf, np.nan):
            assert np.isnan(
                solve_error_bounds(result, inverse_norm_upper=invalid).forward_error_upper
            ).all()


def test_solve_bounds_use_residual_backend_dtype_and_shape(backend):
    from structax.checks import solve_error_bounds

    diagonal = backend.array(np.array([7.0, 11.0], dtype=np.float32))
    rhs = backend.array(np.array([[31.0, 1.0], [2.0, 26.0]], dtype=np.float32))
    result = stx.results(stx.solve(stx.diag(diagonal), rhs))
    residual = result.diagnostics.residual_norm
    assert residual.shape == (2,)
    assert np.all(np.asarray(residual) > 0)
    for upper in (
        np.float32(2),
        np.float64(2),
        np.int32(2),
        np.array([2.0, 2.0]),
        backend.array(np.array([2.0, 2.0])),
    ):
        bound = solve_error_bounds(result, inverse_norm_upper=upper).forward_error_upper
        assert type(bound) is type(residual)
        assert bound.dtype == residual.dtype == rhs.dtype
        assert bound.shape == residual.shape
        np.testing.assert_array_equal(bound, 2 * residual)
    for wrong in (np.ones((2, 1)), np.ones((2, 2)), np.ones(3)):
        with pytest.raises(ValueError, match="shape"):
            solve_error_bounds(result, inverse_norm_upper=wrong)


def test_solve_bounds_reject_non_real_evidence(backend):
    from structax.checks import solve_error_bounds

    diagonal = backend.array(np.array([2.0, 3.0]))
    rhs = backend.array(np.ones((2, 2)))
    result = stx.results(stx.solve(stx.diag(diagonal), rhs))
    for invalid in (
        True,
        False,
        np.bool_(True),
        1j,
        1 + 0j,
        np.complex64(2),
        backend.array(np.array([True, False])),
        backend.array(np.array([2j, 1j])),
    ):
        with pytest.raises(TypeError, match="real"):
            solve_error_bounds(result, inverse_norm_upper=invalid)


def test_solve_bounds_report_unmeasured_residual(backend):
    from structax.checks import solve_error_bounds

    diagonal = backend.array(np.array([2.0, 3.0]))
    rhs = backend.array(np.ones(2))
    result = stx.results(stx.solve(stx.diag(diagonal), rhs), verify_residuals=False)
    for residual in (None, float("nan"), result.diagnostics.residual_norm):
        unmeasured = replace(
            result, diagnostics=replace(result.diagnostics, residual_norm=residual)
        )
        report = solve_error_bounds(unmeasured, inverse_norm_upper=1.0)
        assert report.forward_error_upper is None
        assert report.missing == "missing residual norm"


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("columns", [(), (1,)], ids=["vector", "single-column"])
def test_solve_bounds_keep_measured_failure(backend, dtype, columns):
    from structax.checks import solve_error_bounds

    diagonal = backend.array(np.array([7, 11], dtype=dtype))
    rhs = backend.array(np.array([np.nan, 3], dtype=dtype).reshape(2, *columns))
    result = stx.results(stx.solve(stx.diag(diagonal), rhs))
    assert result.status.shape == columns
    np.testing.assert_array_equal(result.status, stx.Status.UNRESOLVED)

    report = solve_error_bounds(result, inverse_norm_upper=2)
    assert report.missing is None
    assert report.residual_norm is result.diagnostics.residual_norm
    assert report.forward_error_upper is not None
    for value in (report.residual_norm, report.forward_error_upper):
        assert value.shape == columns
        assert value.dtype == rhs.dtype
        assert np.isnan(np.asarray(value)).all()
