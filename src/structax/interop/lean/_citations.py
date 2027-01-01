"""Semantic scope of rule citations, independent of program verification."""

from dataclasses import dataclass
from typing import Literal

from ... import queries as q
from ...families.block_banded.operators import InverseBlocks
from ...families.semiseparable.operators import StateResponse
from ...families.sparse.direct.selected_inverse import SelectedInverseEntries, SparseInverseBlock
from ...functions.compatible import CompatibleSolve
from ...functions.matrix_functions.chebyshev import ChebyshevAction
from ...functions.matrix_functions.rational import RationalAction
from ...functions.matrix_functions.taylor import PhiAction
from ...functions.spectral.queries import (
    Eigenpairs,
    MetricEigenvalues,
    PencilEigenpairs,
    PencilEigenvalues,
    SingularTriplets,
)
from ...functions.subspaces import PrincipalAngles
from ...rules.core import DIFFERENTIALS, Rule


def _numerical(rule: Rule) -> bool:
    """Compose the local contract with every producer, including nested fusions."""
    return (
        rule.guarantee in ("numerical", "stochastic")
        or rule.kind == "preconditioner"
        or any(_numerical(producer) for producer in rule.producers)
    )


_DEFINITIONAL = frozenset(
    {
        "Matrix.diag_apply",
        "Matrix.hadamard_apply",
        "Matrix.kronecker_apply",
        "Matrix.mul_apply",
        "Structax.Algebra.factored_properties",
        "Structax.TensorCut.row_major_reshape",
        "Structax.Algebra.matrix_cut_property",
        "Structax.AxisPerm.retained_sandwich",
        "Structax.RandNLA.ic0_entry",
        "Structax.AxisPerm.select_entries",
        "Structax.AxisPerm.select_kronecker",
        "Structax.BlockToeplitz.hadamard_lags",
        "Structax.BlockToeplitz.hadamard_toeplitz",
        "Structax.Closure.apply_leaf",
        "Structax.Closure.diagonal_stored",
        "Structax.Closure.diagonal_thin_product",
        "Structax.Closure.hadamard_mulVec",
        "Structax.Closure.matrix_from_dense",
        "Structax.Closure.selection_entry",
        "Structax.Closure.trace_from_diagonal",
        "Structax.Closure.trace_mul",
        "Structax.Dense.hadamard",
        "Structax.Protocols.entries_blocks",
        "Structax.Protocols.entries_hadamard",
        "Structax.Protocols.entries_kronecker",
        "Structax.Protocols.entries_pairing",
        "Structax.Protocols.entries_product",
        "Structax.Protocols.entries_sum",
        "Structax.SemiseparableMIMO.through_generators",
        "Structax.SoundnessExtra.component_matrix",
        "Structax.TensorTrain.diagonal",
        "Structax.TensorTrain.trace_product",
        "Structax.Tiled.diagonal_kernel",
        "Structax.Tiled.trace_kernel",
    }
)


# These implications transfer an existing equality. Record the premise, even
# when a read of the supplied form requires no further arithmetic.
_DELEGATIONS = {
    "Structax.SelectionLowRank.root_read": "the supplied factor S satisfies A = S Sᴴ",
    "Structax.Closure.through_a_form": "the replacement represents the same operator",
    "Structax.Closure.factor_through_form": "equality of operand, intermediate form and factors",
}

# Domains of the differential statements. A theorem resolving in the index
# establishes neither that it concerns a variation nor which query it supports.
_DIRECTED: dict[str, tuple[str, tuple[type[q.Query], ...]]] = {
    "Structax.Derivatives.apply": ("tangent", (q.Apply,)),
    "Structax.Derivatives.apply_variation": ("tangent", (q.Apply, ChebyshevAction)),
    "Structax.Derivatives.apply_pullback": ("pullback", (q.Apply, ChebyshevAction)),
    "Structax.Derivatives.quad_pullback": ("pullback", (q.QuadraticForm,)),
}

_DIFFERENTIAL_DOMAINS: dict[str, tuple[type[q.Query], ...]] = {
    "Structax.Derivatives.sample": (q.Sample,),
    "Structax.Derivatives.quad": (q.QuadraticForm,),
    "Structax.Derivatives.selected_entries": (q.DiagonalEntries,),
    "Structax.Derivatives.diag": (q.DiagonalEntries,),
    "Structax.Derivatives.dense_entries": (q.DenseEntries,),
    "Structax.Derivatives.trace_curve": (q.Trace, q.Norm),
    "Structax.Derivatives.trace": (q.Trace,),
    "Structax.Derivatives.nested_trace": (q.Trace,),
    "Structax.Derivatives.trace_from_actions": (q.Trace,),
    "Structax.Derivatives.trace_cyclic_function_product": (q.Trace,),
    "Structax.Derivatives.held_probe_contraction": (q.Trace, q.DiagonalEntries),
    "Structax.Derivatives.logdet": (q.LogDet,),
    "Structax.Derivatives.slogdet": (q.LogAbsDet, q.SLogDet),
    "Structax.Derivatives.log_gauss_quadrature": (q.LogAbsDet, q.LogDet, q.SLogDet, q.Trace),
    "Structax.Derivatives.lstsq": (q.Apply, q.LeastSquares),
    "Structax.Derivatives.null_projector": (q.Apply,),
    "Structax.Derivatives.svals": (q.Norm, q.SingularValues),
    "Structax.Derivatives.eigvals": (q.Eigenvalues,),
    "Structax.Derivatives.eigenpairs": (Eigenpairs,),
    "Structax.Derivatives.singular_triplets": (SingularTriplets,),
    "Structax.Derivatives.function": (q.Apply, q.DiagonalEntries, q.QuadraticForm),
    "Structax.AlgebraExtra.lowrank_complement_apply_differential": (q.Apply,),
    "Structax.AlgebraExtra.lowrank_complement_diagonal_differential": (q.DiagonalEntries,),
    "Structax.BandedSpectral.selected_logdet_variation": (q.LogDet,),
    "Structax.BandedSpectral.selected_variation": (InverseBlocks,),
    "Structax.BandedSpectral.spectral_variation": (q.Eigenvalues,),
    "Structax.BandedTensorTrain.selected_pairing": (q.DiagonalEntries, q.Trace),
    "Structax.BandedTensorTrain.jet_inverse": (q.DiagonalEntries, q.Trace),
    "Structax.BlockBandedDeriv.triangular_logdet": (q.LogDet,),
    "Structax.BlockBandedDeriv.triangular_slogdet": (q.LogAbsDet, q.SLogDet),
    "Structax.BlockBandedDeriv.band_logdet": (q.LogDet,),
    "Structax.BlockBandedDeriv.band_slogdet": (q.LogAbsDet, q.SLogDet),
    "Structax.CompatibleQZ.sensitivity": (CompatibleSolve,),
    "Structax.Constrained.sensitivity": (q.ConstrainedSolve,),
    "Structax.Constrained.restricted_det_constant_rank": (q.RestrictedLogDet,),
    "Structax.ExpClosures.inv_exp_differential": (
        q.Apply,
        q.DiagonalEntries,
        q.Entries,
        q.QuadraticForm,
        q.Trace,
    ),
    "Structax.ExpClosures.exp_block_diag_differential": (
        q.Apply,
        q.DiagonalEntries,
        q.Entries,
        q.QuadraticForm,
        q.Trace,
    ),
    "Structax.ExpClosures.exp_low_rank_action_differential": (q.Apply,),
    "Structax.ExpClosures.logabsdet_exp_differential": (q.LogAbsDet,),
    "Structax.Functions.frechet_block": (q.DiagonalEntries, q.QuadraticForm, q.Trace),
    "Structax.Hypergraph.hole_vjp_trace_identity": (q.DenseEntries, q.TensorEntries),
    "Structax.KronMulti.exponential_trace_differential": (q.Trace,),
    "Structax.KronMulti.exponential_diagonal_differential": (q.DiagonalEntries,),
    "Structax.KronMulti.exponential_apply_differential": (q.Apply,),
    "Structax.MatFuncKron.metric_eigenpairs": (Eigenpairs,),
    "Structax.MatFuncKron.trace_log_differential": (q.Trace,),
    "Structax.MatFuncKron.log_kronecker_differential": (
        q.Apply,
        q.DiagonalEntries,
        q.QuadraticForm,
    ),
    "Structax.MatrixPencils.homogeneous_velocity": (PencilEigenpairs, PencilEigenvalues),
    "Structax.MatrixPencils.metric_velocity": (Eigenpairs, MetricEigenvalues),
    "Structax.PhiDeriv.boundary_derivative": (StateResponse,),
    "Structax.PhiDeriv.projected_frechet": (q.Apply,),
    "Structax.PhiDeriv.phi_frechet": (PhiAction,),
    "Structax.PolarSVD.metric_velocity": (SingularTriplets,),
    "Structax.PolarSVD.loewner_blocks": (q.Apply, q.Entries, q.Norm, q.QuadraticForm, q.Trace),
    "Structax.PolarWY.sylvester": (q.Apply,),
    "Structax.Preconditioning.probe_inverse_pullback": (q.DiagonalEntries,),
    "Structax.Protocols.entries_pairing": (q.DiagonalEntries, q.Entries),
    "Structax.PseudoDet.log_pdet_differential": (q.LogPDet,),
    "Structax.SelectionLowRank.frobenius_differential": (q.Norm,),
    "Structax.SelectionLowRank.root_differential": (q.SqrtFactor,),
    "Structax.SemiseparableMIMO.logdet_derivative": (q.LogDet,),
    "Structax.SparseQR.optimality_variation": (q.Apply,),
    "Structax.Sparse.inverse_contraction_derivative": (SparseInverseBlock,),
    "Structax.Sparse.selected_inverse_derivative": (SelectedInverseEntries,),
    "Structax.SpectralExtra.shifted_variation": (RationalAction, q.ShiftedSolve),
    "Structax.SymplecticAngles.principal_angles_variation": (PrincipalAngles,),
    "Structax.ToeplitzSelection.inverse_variation": (q.DiagonalEntries, q.Trace),
}


def supports_differential(rule: Rule, theorem: str) -> bool:
    """Require a reviewed statement for every query served by the differential."""
    if theorem == "Structax.SpectralDeriv.power_kronecker":
        # Distribution of a matrix power only justifies the forward rewrite.
        domains: tuple[type[q.Query], ...] = (q.Apply,) if rule.via is not None else ()
    elif theorem in _DIRECTED:
        kind, queries = _DIRECTED[theorem]
        domains = queries if rule.kind == kind else ()
    else:
        domains = _DIFFERENTIAL_DOMAINS.get(theorem, ())
    return bool(rule.query_types) and all(t in domains for t in rule.query_types)


@dataclass(frozen=True)
class Obligation:
    """A rule citation and the scope of its claim. A citation alone verifies no program."""

    rule: Rule
    theorem: str | None

    def __post_init__(self):
        if (
            self.theorem
            and self.rule.kind in DIFFERENTIALS
            and not supports_differential(self.rule, self.theorem)
        ):
            raise ValueError(f"{self.theorem} does not support the differential {self.rule.name}")

    @property
    def upstream(self) -> str | None:
        """The obligation that the cited implication consumes, if any."""
        if self.rule.via is not None:
            return f"the delegated query's {self.rule.kind}"
        if self.rule.kind in DIFFERENTIALS:
            if ChebyshevAction in self.rule.query_types:
                return "the variation of the scaled Chebyshev polynomial matrix"
            if self.theorem == "Structax.Derivatives.trace_cyclic_function_product":
                return "projector variation (Structax.Derivatives.function) and the product rule"
        if self.theorem == "Structax.Derivatives.trace_curve" and q.Norm in self.rule.query_types:
            return "the projector norm as a function of its locally constant rank"
        return _DELEGATIONS.get(self.theorem) if self.theorem else None

    @property
    def role(self) -> Literal["identity", "definitional", "delegation"]:
        if self.upstream:
            return "delegation"
        if self.theorem in _DEFINITIONAL or self.rule.guarantee == "definitional":
            return "definitional"
        return "identity"
