"""An instance of every non-interop concrete built-in operator kind."""

from dataclasses import dataclass

import numpy as np

import structax as stx
from structax.families.block_banded import BlockBidiagonal
from structax.families.displacement import GKOFactor
from structax.families.hierarchical import HSSULV, HODLRFactor, HODLRWoodbury
from structax.families.sparse.direct import SparseTriangular
from structax.operators import CheckedZero, Operator, Zero


@dataclass(frozen=True, repr=False, eq=False)
class Rectangular(Operator):
    entries: object

    @property
    def shape(self):
        return self.entries.shape

    @property
    def dtype(self):
        return self.entries.dtype

    def matvec(self, x):
        return self.entries @ x


def operator_cases():
    from structax.algebra.network import TensorSlice
    from structax.families.block_banded import BandedQ
    from structax.families.semiseparable import SemiseparableQR
    from structax.families.sparse.direct import SparseQR
    from structax.families.sparse.direct.factor import _SparsePermutation
    from structax.families.sparse.direct.selected_inverse import _SelectedSparseTriangular
    from structax.families.tiled.tiled import _PeriodicSpectrum
    from structax.families.toeplitz import BlockCirculantRoot, SummedBlockCirculant
    from structax.functions.compatible import _KernelShift
    from structax.functions.spectral.queries import _MetricMap, _Pencil
    from structax.functions.subspaces import _Frames
    from structax.operators import (
        AppliedFunction,
        BandedLU,
        Factored,
        FixedExpression,
        FunctionVariation,
        MatrixFunction,
        ProjectorVariation,
        ToeplitzLevinson,
        guard_operator,
    )
    from structax.operators.expressions import ActionVariation
    from structax.operators.restricted import RestrictedInverse, RestrictedShift

    matrix = np.eye(3)
    entries = np.ones(3)
    a, d = stx.dense(matrix), stx.diag(entries)
    lu = BandedLU(entries[None, :], np.arange(3), 0, 0)
    unknown = stx.linear(lambda x: x, (3, 3), matrix.dtype)
    cauchy = stx.structures.cauchy_like(entries, -entries, 2 * matrix, matrix)
    projector = stx.linalg.spectral_projector(stx.dense(matrix, stx.hermitian), rank=3)
    gko = GKOFactor(cauchy, np.arange(3, dtype=np.int32), 2 * matrix, matrix, entries)
    hss_leaf = stx.structures.hss((matrix,), (entries[:, None],))
    kernel = stx.structures.tiled_kernel(lambda x, y: x[:, None] * y[None, :], entries)
    selected = stx.selection(np.array([1, 1]), 3)
    pattern = stx.sparse(entries, np.arange(3), np.arange(3), (3, 3))
    from structax.families.chain import triangle

    cases = (
        triangle().edges,
        a,
        guard_operator(a, np.int32(stx.Status.OK)),
        stx.tensor_ops.as_operator(matrix, out_axes=(0,), in_axes=(1,)),
        TensorSlice(matrix[None, :, :], 0, 0),
        stx.dense(matrix.astype(complex)).real,
        stx.dense(matrix.astype(complex)).imag,
        d,
        stx.identity(3),
        Zero((3, 3)),
        CheckedZero((3, 3), source=(stx.permutation(np.array([2, 0, 1])),)),
        stx.triangular(matrix),
        stx.orthonormal(matrix),
        stx.permutation(np.arange(3)),
        _SparsePermutation(np.arange(3), (0, 1, 2)),
        _PeriodicSpectrum(entries),
        selected,
        pattern,
        stx.sparsity.static_sparse(entries, (0, 1, 2), (0, 1, 2), (3, 3)),
        SparseTriangular(entries, (0, 1, 2), (0, 1, 2), (3, 3)),
        _SelectedSparseTriangular(
            entries, (0, 1, 2), (0, 1, 2), (3, 3), inverse_lower=entries, inverse_upper=entries
        ),
        unknown,
        kernel,
        selected @ kernel,
        stx.tensor_ops.multiply(pattern, kernel),
        stx.structures.tiled_kernel(lambda x, y: x[:, None] * y[None, :], entries, bound=3),
        stx.circulant(entries),
        stx.structures.convolution(entries, (3,), boundary="reflect"),
        stx.toeplitz(entries),
        stx.banded([entries], [0]),
        stx.structures.block_banded((matrix[None, :, :],), (0,)),
        BlockBidiagonal(matrix[None, :, :], np.empty((0, 3, 3), dtype=matrix.dtype)),
        BandedQ(np.array([[1.0, 0.0]]), (2, 2), 1),
        stx.state_space.semiseparable(entries, entries[:, None], entries[:, None]),
        stx.state_space.semiseparable_triangular(entries, entries[:, None], entries[:, None]),
        stx.state_space.lti_state_space(d, entries, entries, length=2),
        cauchy,
        gko,
        stx.structures.hodlr((matrix,), ()),
        hss_leaf,
        HODLRFactor((matrix,)),
        HODLRWoodbury(
            stx.structures.hodlr((matrix,), ()),
            (matrix, np.arange(3, dtype=np.int32)),
            np.array(1.0),
            np.array(0.0),
        ),
        HSSULV(
            hss_leaf,
            (),
            (),
            matrix,
            np.arange(3, dtype=np.int32),
            np.array(1.0),
            np.array(0.0),
        ),
        lu,
        ToeplitzLevinson(entries, entries),
        stx.structures.block_toeplitz(np.eye(2)[None, :, :]),
        stx.structures.block_circulant(np.eye(2)[None, :, :]),
        BlockCirculantRoot(np.eye(2)[None] + 0j, True),
        SummedBlockCirculant(np.eye(2)[None], np.array(1.0)),
        stx.structures.bccb(np.ones((2, 2))),
        stx.structures.bttb(np.ones((3, 3)), shape=(2, 2)),
        stx.state_space.block_causal_state_space(
            np.zeros((1, 1, 1)),
            np.ones((2, 1, 1)),
            np.ones((2, 1, 1)),
            np.ones((2, 1, 1)),
        ),
        SemiseparableQR(
            stx.state_space.semiseparable(entries, entries[:, None], entries[:, None]),
            np.eye(3),
            np.ones((2, 1)),
            np.zeros((2, 1)),
            1,
        ),
        stx.factor(
            stx.assume(
                stx.structures.hss(
                    (2 * np.eye(2), 2 * np.eye(2)),
                    (np.ones((2, 1)) * 0.1, np.ones((2, 1)) * 0.1),
                    b_generators=((np.array([[0.1]]),),),
                ),
                stx.positive_definite,
            ),
            limits=stx.Limits(max_dense_entries=4),
        ).factorization.factors[0],
        SparseQR(
            np.ones(3),
            np.zeros(0),
            np.zeros(0),
            stx.sparsity.analyze_sparse_qr(
                stx.sparsity.static_sparse(entries, (0, 1, 2), (0, 1, 2), (3, 3))
            ),
        ),
        stx.structures.dft(3),
        stx.tensor_ops.axis_permutation((2, 3), (1, 0)),
        stx.structures.dst(3),
        stx.structures.dct(3),
        stx.structures.wavelet(4),
        stx.randomized.sparse_sketch((3, 4), key=1),
        stx.structures.symplectic_form(2),
        stx.linalg.polar(a),
        stx.tensor_ops.partial_trace(stx.dense(np.eye(4)), shape=(2, 2), axes=0),
        stx.tensor_ops.cp_unfold((np.ones((2, 2)), np.ones((3, 2))), row_modes=0),
        stx.tensor_ops.tucker_unfold(np.ones((2, 2)), (np.eye(2), np.eye(2)), row_modes=0),
        stx.structures.reflective_tridiagonal(3),
        _Pencil(a, d),
        _MetricMap(a, d, d),
        _KernelShift(a, stx.orthonormal(np.ones((3, 1)) / np.sqrt(3))),
        RestrictedInverse(a, stx.dense(np.ones((1, 3))), 1),
        RestrictedShift(a, stx.dense(np.ones((1, 3))), 1),
        _Frames(stx.orthonormal(matrix), stx.orthonormal(matrix)),
        a + d,
        a @ d,
        stx.kron(a, d),
        stx.tensor_ops.rowwise_kron(matrix, matrix),
        stx.block_diag(a, d),
        stx.block([[a, d], [d, a]]),
        stx.tensor_ops.multiply(a, a),
        stx.structures.tensor_train((matrix[None, :, :, None],)),
        stx.structures.mapped_direct_sum(stx.dense, matrix[None, :, :]),
        stx.inv(a),
        stx.pinv(a),
        stx.linalg.null_space(a),
        Factored(a, lu, np.int32(0)),
        AppliedFunction(a, MatrixFunction("expm")),
        ActionVariation(FixedExpression(stx.inv(a)), stx.inv(a)),
        FunctionVariation(FixedExpression(stx.expm(a)), stx.expm(a)),
        projector,
        ProjectorVariation(FixedExpression(projector), projector),
        stx.linalg.spectral_projector(
            stx.dense(matrix, stx.hermitian),
            rank=1,
            method=stx.methods.LOBPCG(),
            start=matrix,
            separation=2.0,
        ),
        stx.kron(unknown, a),
        stx.structures.mapped_direct_sum(
            lambda m: stx.linear(lambda x, y: y @ x, (3, 3), m.dtype, inputs=(m,)),
            matrix[None, :, :],
        ),
    )

    return (*cases, Rectangular(matrix).H)
