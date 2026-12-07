module

public import Structax.Algebra
public import Structax.AlgebraExtra
public import Structax.BlockBanded
public import Structax.Closure
public import Structax.ConditionNumber
public import Structax.Dense
public import Structax.Derivatives
public import Structax.Estimators
public import Structax.Diagonal
public import Structax.Displacement
public import Structax.Functions
public import Structax.Hierarchical
public import Structax.InverseCancellation
public import Structax.Kron
public import Structax.KronBlock
public import Structax.Krylov
public import Structax.KrylovSolvers
public import Structax.LTI
public import Structax.PolarWY
public import Structax.Preconditioning
public import Structax.RandNLA
public import Structax.SamplingLsq
public import Structax.Schur
public import Structax.SelectionLowRank
public import Structax.Semiseparable
public import Structax.Separable
public import Structax.SoundnessExtra
public import Structax.Sparse
public import Structax.Spectral
public import Structax.SpectralExtra
public import Structax.Structured
public import Structax.TensorTrain
public import Structax.Tiled
public import Structax.Toeplitz
public import Structax.Updates

/-!
# Structax

Rules name their theorems in `proof`; public kernels cite theirs in their documentation.
The Lean exporter uses these declarations to check supported rewrite steps.

The modules mirror the Python ones:

* `Structax.Algebra`      identities between expressions
* `Structax.AlgebraExtra` unitary bases, Kronecker exponentials, periodic Fourier and complements
* `Structax.Dense`        factorizations of stored matrices
* `Structax.Structured`   circulant, banded and Toeplitz matrices
* `Structax.Toeplitz`     prediction, inversion and determinants of Toeplitz matrices
* `Structax.Separable`    sums of Kronecker products
* `Structax.Closure`      how queries pass through products, Kronecker products and sums
* `Structax.Diagonal`     diagonal matrix roots
* `Structax.Kron`         Kronecker product roots
* `Structax.KronBlock`    direct sums and one-axis low-rank updates on a Kronecker grid
* `Structax.Spectral`     eigendecompositions and isometric forms
* `Structax.SpectralExtra` Krylov projections, shifted solves, cosine basis, exp/φ and det polynomials
* `Structax.Updates`      low-rank updates and block elimination
* `Structax.Functions`    matrix functions
* `Structax.Derivatives`  tangents of queries
* `Structax.Schur`        unitary reductions and Sylvester equations
* `Structax.Estimators`  held-projector control variates
* `Structax.Krylov`       batched matrix actions and the connection between CG and Lanczos
* `Structax.Preconditioning` ADI and graph probing
* `Structax.PolarWY`      thin polar reductions, Sylvester tangents and compact WY panels
* `Structax.SamplingLsq`  Perturb-and-MAP sampling and structured least-squares reductions
* `Structax.TensorTrain`  mode and bond contractions
* `Structax.Semiseparable` generator and triangular sweeps
* `Structax.LTI`          causal LTI state-space recurrences, DFT and DPLR resolvents
* `Structax.BlockBanded`  block elimination and rotations
* `Structax.Sparse`       sparse elimination and selected inversion
* `Structax.Tiled`        kernel entries and Fourier selections
* `Structax.Displacement` Toeplitz Schur doubling, Heinig transform and Cauchy-like GKO
* `Structax.Hierarchical` HODLR Cholesky and HSS ULV direct factorizations

Every theorem here is fully proved; the CI rejects placeholders and added assumptions.
-/
