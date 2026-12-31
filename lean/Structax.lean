module

public import Structax.Algebra
public import Structax.AlgebraExtra
public import Structax.AxisPerm
public import Structax.BandedSpectral
public import Structax.BandedTensorTrain
public import Structax.BlockBanded
public import Structax.BlockBandedDeriv
public import Structax.BlockCongruence
public import Structax.BlockToeplitz
public import Structax.Boundary
public import Structax.CheckedProduct
public import Structax.CheckedSolve
public import Structax.Closure
public import Structax.ClosureIdentities
public import Structax.CompatibleQZ
public import Structax.ConditionNumber
public import Structax.Constrained
public import Structax.ControlGramians
public import Structax.Dense
public import Structax.Derivatives
public import Structax.Diagonal
public import Structax.DiagonalDeriv
public import Structax.ExpClosures
public import Structax.Displacement
public import Structax.ErrorBounds.Composition
public import Structax.ErrorBounds.Diagonal
public import Structax.ErrorBounds.Dyadic
public import Structax.ErrorBounds.FloatingPoint
public import Structax.ErrorBounds.Product
public import Structax.ErrorBounds.ShiftedCholesky
public import Structax.ErrorBounds.Solve
public import Structax.ErrorBounds.Stability
public import Structax.ErrorBounds.TwoSided
public import Structax.ErrorBounds.WoodburyCertificate
public import Structax.Estimators
public import Structax.FactorUpdates
public import Structax.Functions
public import Structax.Frechet
public import Structax.Hierarchical
public import Structax.HierarchicalSelected
public import Structax.Hypergraph
public import Structax.InverseCancellation
public import Structax.IR
public import Structax.IR.Block
public import Structax.IR.DiagonalKernel
public import Structax.IR.Factor
public import Structax.IR.Joint
public import Structax.IR.KroneckerPencil
public import Structax.IR.MBridge
public import Structax.IR.MixedTensorPlan
public import Structax.IR.Relational
public import Structax.KktHodlr
public import Structax.Kron
public import Structax.KronBlock
public import Structax.KronMulti
public import Structax.Krylov
public import Structax.KrylovSolvers
public import Structax.LTI
public import Structax.MatFuncKron
public import Structax.MatrixPencils
public import Structax.MatrixScaling
public import Structax.OneSidedSchur
public import Structax.PolarWY
public import Structax.PolarSVD
public import Structax.PhiDeriv
public import Structax.Preconditioning
public import Structax.Protocols
public import Structax.PseudoDet
public import Structax.PushThrough
public import Structax.PushThroughSplit
public import Structax.RandNLA
public import Structax.SamplingLsq
public import Structax.Schur
public import Structax.SelectionLowRank
public import Structax.WhiteningQR
public import Structax.Semiseparable
public import Structax.SemiseparableMIMO
public import Structax.Separable
public import Structax.SoundnessExtra
public import Structax.Sparse
public import Structax.SparseQR
public import Structax.Spectral
public import Structax.SpectralDeriv
public import Structax.SpectralExtra
public import Structax.Structured
public import Structax.StructuredNorms
public import Structax.TensorCut
public import Structax.TensorOps
public import Structax.TensorTrain
public import Structax.TightDiagonalBounds
public import Structax.Tiled
public import Structax.Toeplitz
public import Structax.ToeplitzSelection
public import Structax.Normalization
public import Structax.Updates
public import Structax.SymplecticAngles
public import Structax.WaveletSketch

/-!
# Structax

Rules name their theorems in `proof`; public kernels cite theirs in their documentation.
The Lean exporter uses these declarations to check supported rewrite steps.

The modules group theorems by subject.

* `Structax.Algebra`      identities between expressions
* `Structax.AlgebraExtra` unitary bases, Kronecker exponentials, periodic Fourier and complements
* `Structax.Hypergraph`   open tensor networks, wire fusion and monoidal interchange
* `Structax.Dense`        factorizations of stored matrices
* `Structax.Structured`   circulant, banded and Toeplitz matrices
* `Structax.BandedTensorTrain` pivoted selected inversion and Hadamard traces of trains
* `Structax.Toeplitz`     prediction, inversion and determinants of Toeplitz matrices
* `Structax.Separable`    sums of Kronecker products
* `Structax.Closure`      how queries pass through products, Kronecker products and sums
* `Structax.Diagonal`     diagonal matrix roots
* `Structax.IR`           scoped registers, dense actions and per-column validation
* `Structax.IR.Woodbury`  pivoted core solves and low-rank corrections
* `Structax.IR.LogDet`, `Structax.IR.Joint`  shared factors for a solve and log determinant
* `Structax.IR.Factor`   one factorization witness separated from each substitution
* `Structax.IR.Block`    2 × 2 block elimination through two shared factorizations
* `Structax.IR.KroneckerPencil` finite index casts and joint eigenbases of Kronecker pencils
* `Structax.IR.MixedTensorPlan` a Kronecker contraction shared with a block diagonal solve
* `Structax.IR.DiagonalKernel` diagonal division as a premise-bearing reciprocal kernel
* `Structax.IR.MBridge`  exact agreement composed with checks on the returned bits
* `Structax.IR.Relational` relational SSA semantics, unified success cone and compositional contracts
* `Structax.ErrorBounds.TwoSided` lower and upper errors of a returned solution
* `Structax.ErrorBounds.Stability` norm and stability evidence under structural operations
* `Structax.ErrorBounds.Composition` budgets of composite operators
* `Structax.ErrorBounds.WoodburyCertificate` both errors of a returned column of D + U U*
* `Structax.ErrorBounds.Dyadic` exact checks on the bits of inputs, outputs and witnesses
* `Structax.ErrorBounds.FloatingPoint` rounding errors and compensated residuals
* `Structax.ErrorBounds.ShiftedCholesky` both errors of a definite solve from a shifted factor
* `Structax.TightDiagonalBounds` row-wise errors of diagonal solves and products
* `Structax.Kron`         Kronecker product roots
* `Structax.KronBlock`    direct sums and one-axis low-rank updates on a Kronecker grid
* `Structax.Spectral`     eigendecompositions and isometric forms
* `Structax.SpectralExtra` Krylov projections, shifted solves, cosine basis, exp/φ and det polynomials
* `Structax.Updates`      low-rank updates and block elimination
* `Structax.Functions`    matrix functions
* `Structax.Derivatives`  tangents of queries
* `Structax.PseudoDet`    log pseudo-determinants and singular Gaussian factors
* `Structax.Constrained`  solves and determinants on the kernel of a constraint
* `Structax.Schur`        unitary reductions and Sylvester equations
* `Structax.Estimators`  held-projector control variates
* `Structax.Krylov`       batched matrix actions and the connection between CG and Lanczos
* `Structax.Preconditioning` ADI and graph probing
* `Structax.PolarWY`      thin polar reductions, Sylvester tangents and compact WY panels
* `Structax.SamplingLsq`  Perturb-and-MAP sampling and structured least-squares reductions
* `Structax.TensorCut`    conjugation, transpose, adjoint and row-major coordinates
* `Structax.TensorTrain`  mode and bond contractions
* `Structax.Semiseparable` generator and triangular sweeps
* `Structax.LTI`          causal LTI state-space recurrences, DFT and DPLR resolvents
* `Structax.MatFuncKron`  logarithms, definite pencils and inverse traces through tensor factors
* `Structax.BlockBanded`  block elimination and rotations
* `Structax.Sparse`       sparse elimination and selected inversion
* `Structax.Tiled`        kernel entries and Fourier selections
* `Structax.Displacement` Toeplitz Schur doubling, Heinig transform and Cauchy-like GKO
* `Structax.KktHodlr`     square-constraint saddle points and two-sided hierarchical elimination
* `Structax.Hierarchical` HODLR Cholesky and HSS ULV direct factorizations

Every theorem here is fully proved; the CI rejects placeholders and added assumptions.
-/
