# Core

Every builder, query, property, method and entry point of `structax`, the core package.

Guide → [Operators and queries](../guide/operators-and-queries.md) ·
[Planning and limits](../guide/planning-and-limits.md) ·
[Results and failures](../guide/results-and-failures.md)

Use the lowercase builders, such as `stx.dense`, `stx.kron` and `stx.eigenpairs`; the
examples use `import structax as stx`. Builders, queries, properties, methods and base
types such as `stx.CG` and `stx.Operator` are top-level names. The concrete operator and
query classes a builder returns live in their defining modules, such as
`structax.operators.Dense` and `structax.functions.spectral.Eigenpairs`; you need
them only to match on types, as a [rule](../guide/extending.md) does. Selected classes
are documented below beside their builders.

## Planning and running

Build a plan from queries, run it, and read what it chose.

::: structax.api
    options:
      show_root_heading: false
      show_root_toc_entry: false
      heading_level: 3
      members: [compute, unwrap, plan, batch, factor, to_dense, explain, cost, inspect, calibrate_target, Plan, Batch, InspectionReport]

::: structax.diagnostics
    options:
      show_root_heading: false
      show_root_toc_entry: false
      heading_level: 3
      members: [diagnose_structure, StructureReport]

::: structax.backends
    options:
      show_root_heading: false
      show_root_toc_entry: false
      heading_level: 3
      members: [use_backend]

::: structax.serialization
    options:
      show_root_heading: false
      show_root_toc_entry: false
      heading_level: 3
      members: [save_operator, load_operator, save_plan, load_plan]

## Results, limits and errors

What a query returns, what a plan may use, and how planning fails.

::: structax.answers
    options:
      show_root_heading: false
      show_root_toc_entry: false
      heading_level: 3
      members: [Result, Status, Diagnostics, status, ok]

::: structax.limits
    options:
      show_root_heading: false
      show_root_toc_entry: false
      heading_level: 3
      members: [Limits, TargetProfile]

::: structax.errors
    options:
      show_root_heading: false
      show_root_toc_entry: false
      heading_level: 3
      members: [StructaxError, NumericalError, PlanningError, SearchBudgetExceeded, Unsupported]

## Operators

Expressions for linear maps. A factorization is an operator too.

`A.conj()` takes the entrywise conjugate; `A.real` and `A.imag` are the
entrywise real and imaginary parts. They preserve structured sums, products,
Kronecker products and blocks, and support the same planned queries as other
operators. Double conjugation cancels; for a real operator, `A.real` and
`A.conj()` return `A`, and `A.imag` is a zero map.

`stx.skew_hermitian` promises `A.H = -A` and implies normality. Real scaling
and congruence preserve it; its exponential and Cayley transform
`stx.inv(stx.identity(n) - A) @ (stx.identity(n) + A)` are unitary.

`stx.diagonally_dominant` means strict **row** diagonal dominance:
`abs(A[i, i]) > sum(abs(A[i, j]) for j != i)`. It implies invertibility.
Together with `stx.hermitian` and `stx.positive_diagonal` (real, strictly positive
diagonal entries), it implies positive definiteness. Dense, diagonal, banded
and static sparse storage check these diagonal promises in time proportional
to stored entries. Transpose does not generally preserve row dominance.

`stx.khatri_rao(left, right)` stores two arrays with N rows and represents
row i as `left[i] ⊗ right[i]`. Its shape is `(N, d1 * d2)`, with the right
column varying fastest. Forward and adjoint actions contract reshaped arguments;
they do not construct the score matrix. Gram actions `R.H @ W @ R` and diagonals
of `R @ R.H`, `R.H @ W @ R`, and `Q.H @ R.H @ W @ R @ Q` use these factors
(with diagonal W and a two-factor Kronecker Q) and support `Limits(form=0)`.

For an isometric U, `sigma * identity(n) + U @ diag(d) @ U.H` solves, computes
log determinants and inverse diagonals, and samples using the thin basis and
an analytic scalar orthogonal complement. Log determinants, sampling, and positive
definite promises require positive sigma and positive `sigma + d`; solves and
inverse diagonals also accept nonzero signed or complex shifted spectra. Dynamic
values are checked. These routes require no square
matrix formation. Stored thin bases cost O(nr) per vector action or diagonal,
and the log determinant costs O(r).

When A is known invertible, keep a low-rank right-hand side symbolic to select
the stable push-through identity: `stx.inv(A + U @ C @ U.H) @ U @ b`. The planner solves the small
`I + C @ U.H @ inv(A) @ U` system and checks the result against the original
updated operator. An eagerly computed array, such as `X.T @ y`, no longer
retains that algebraic provenance; write `U = stx.dense(X.T)` and keep `U @ y`
in the operator product for this closure.

`Gaussian.expected_quad(quadratic, linear=None, offset=None)` returns a checked
`Result` for E[(A x - b)ᴴ Q (A x - b)], with identity A and zero b by default.
It supports covariance, precision and canonical parameterizations, complex
values, and multiple mean columns. One planned query bundle shares factors
between projected means and the covariance trace and merges their statuses
and diagnostics.

::: structax.operators
    options:
      show_root_heading: false
      show_root_toc_entry: false
      heading_level: 3
      members: [Operator, Factored, Pseudoinverse, NullSpace, PositiveScalar, positive, dense, diag, identity, identity_like, triangular, orthonormal, permutation, axis_permutation, select, sparse, banded, circulant, toeplitz, tridiagonal_toeplitz, fourier, sine, product, kron, kron_sum, khatri_rao, KhatriRao, block, block_diag, direct_sum, hadamard, inv, pinv, null_space, orth_complement, low_rank, linear, jacobian, hessian]

::: structax.operators.builders
    options:
      show_root_heading: false
      show_root_toc_entry: false
      heading_level: 3
      members: [hankel]

::: structax.operators
    options:
      show_root_heading: false
      show_root_toc_entry: false
      heading_level: 3
      members: [cosine, Cosine, reflective_tridiagonal, ReflectiveTridiagonal]

## Structured families

Operators with their own factorizations.

::: structax.structures.block_banded
    options:
      show_root_heading: false
      show_root_toc_entry: false
      heading_level: 3
      members: [block_banded, block_tridiagonal, block_bidiagonal, bordered_block_banded, periodic_block_tridiagonal, BlockBanded, BlockBidiagonal, InverseBlocks, inverse_blocks]

::: structax.structures.sparse_direct
    options:
      show_root_heading: false
      show_root_toc_entry: false
      heading_level: 3
      members: [static_sparse, analyze_sparse, analyze_sparse_qr, StaticSparse, SparseTriangular, SparseQR]

::: structax.structures.semiseparable
    options:
      show_root_heading: false
      show_root_toc_entry: false
      heading_level: 3
      members: [semiseparable, semiseparable_triangular, causal_ssm, block_causal_ssm, diagonal_low_rank, compact_wy_transitions, householder_transitions, Semiseparable, SemiseparableTriangular, BlockSemiseparable, SemiseparableQR]

::: structax.structures.lti_ssm
    options:
      show_root_heading: false
      show_root_toc_entry: false
      heading_level: 3
      members: [lti_ssm, bilinear_step, zoh_step, van_loan_step, LTIStateSpace]

`van_loan_step(A, Q, dt)` returns arrays `(F, Qd)` for the exact linear SDE
transition and integrated diffusion covariance. A vector of intervals gives a
leading time axis. `Q` is the instantaneous covariance, not its square root;
it must be Hermitian positive semidefinite. The covariance is the direct Van Loan
product, without symmetrization or jitter.

The lazy domain module `stx.state_space` provides `LinearGaussianSSM`. Its
constructor takes transition matrices, process covariances, observation matrices,
observation covariances, and an optional initial mean and covariance. Invariant
matrices broadcast over time. Observation arrays have `T` entries; transitions
have `T-1` entries, or `T` entries with the first unused. Defaults for the initial
distribution are zero mean and identity covariance. All model covariances must
be positive definite. `from_continuous` accepts strictly increasing sample times
and discretizes their differences with `van_loan_step`.

`smooth(y)` and `filter(y, parallel=False)` return Results containing frozen
moment records and the marginal log likelihood. `filter(y, parallel=True)` uses
the five-component associative Gaussian filter. `log_likelihood(y)` returns a
scalar Result. Boolean masks of shape `(T,)` or `(T,m)` mark observed entries
with `True`; missing entries, including NaNs, are marginalized. Complex inputs
describe proper complex Gaussians. Covariance cross blocks use the orientation
`Cov(x[t], x[t+1] | y)`.

`sample(key, count=None)` returns a Result containing `(states, observations)`.
Shapes are `(T,d)` and `(T,m)`, with a leading draw axis when `count` is supplied.
The sampling horizon comes from time-varying parameters or continuous sample
times; a fully invariant model has a one-point sampling horizon. Inference gets
its horizon from `y`. Every constituent plan honors `limits` and `rules`.

::: structax.state_space
    options:
      show_root_heading: false
      show_root_toc_entry: false
      heading_level: 3
      members: [LinearGaussianSSM, SmoothingState, FilteringState]

::: structax.structures.hierarchical
    options:
      show_root_heading: false
      show_root_toc_entry: false
      heading_level: 3
      members: [hodlr, hss, hodlr_compress, hss_compress, HODLR, HSS, HODLRFactor, HSSULV, HSSRoot]

::: structax.structures.displacement
    options:
      show_root_heading: false
      show_root_toc_entry: false
      heading_level: 3
      members: [cauchy_like, loewner, toeplitz_to_cauchy_like, CauchyLike, GKOFactor]

::: structax.structures.toeplitz
    options:
      show_root_heading: false
      show_root_toc_entry: false
      heading_level: 3
      members: [block_toeplitz, block_circulant, bccb, bttb, BlockToeplitz, BlockCirculant, BCCB, BTTB, CirculantEmbedding, bccb_preconditioner]

::: structax.structures.tiled
    options:
      show_root_heading: false
      show_root_toc_entry: false
      heading_level: 3
      members: [tiled_kernel, convolve, TiledKernel]

::: structax.structures.tensor_train
    options:
      show_root_heading: false
      show_root_toc_entry: false
      heading_level: 3
      members: [tensor_train, tensor_train_vector, tensor_train_add, tensor_train_matmul, tensor_train_round, TensorTrain]

## Functions of operators

Matrix functions, applied through an eigenbasis, Schur–Parlett or a named method.

::: structax.operators
    options:
      show_root_heading: false
      show_root_toc_entry: false
      heading_level: 3
      members: [exp, log, power, sqrt]

::: structax.functions.matrix_functions
    options:
      show_root_heading: false
      show_root_toc_entry: false
      heading_level: 3
      members: [inv_sqrt, sin, cos, sinh, cosh, tanh, scalar_function]

## Properties

Promises about an operator. Plans depend on them, never on values.

::: structax.properties
    options:
      show_root_heading: false
      show_root_toc_entry: false
      heading_level: 3
      members: [assume, Property, hermitian, skew_hermitian, symmetric, normal, invertible, diagonally_dominant, positive_diagonal, full_column_rank, full_row_rank, isometry, unitary, positive_semidefinite, positive_definite]

## Queries

Quantities of an operator. Nothing is computed until a plan runs.

::: structax.queries
    options:
      show_root_heading: false
      show_root_toc_entry: false
      heading_level: 3
      members: [Query, Entries, entries, Inertia, inertia, norm, cond, rcond, root, apply, matrix, solve, lstsq, quad, diagonal, trace, logdet, logabsdet, slogdet, eigvals, svdvals, sample]

::: structax.functions.spectral
    options:
      show_root_heading: false
      show_root_toc_entry: false
      heading_level: 3
      members: [eigenpairs, Eigenpairs, singular_triplets, SingularTriplets, krylov_projection, KrylovProjection]

::: structax.queries
    options:
      show_root_heading: false
      show_root_toc_entry: false
      heading_level: 3
      members: [shifted_solves, ShiftedSolve, det_poly, DetPoly]

::: structax.functions.matrix_functions
    options:
      show_root_heading: false
      show_root_toc_entry: false
      heading_level: 3
      members: [chebyshev_poly, chebyshev_polys, ChebyshevPolynomial, phi_action, PhiAction]

::: structax.structures.sparse_direct
    options:
      show_root_heading: false
      show_root_toc_entry: false
      heading_level: 3
      members: [selected_inverse_entries, SelectedInverseEntries, sparse_inverse_block, SparseInverseBlock, sparse_cholesky_update, SparseCholeskyUpdate]

::: structax.rules.factor_updates
    options:
      show_root_heading: false
      show_root_toc_entry: false
      heading_level: 3
      members: [update_cholesky, downdate_cholesky, update_qr, update_factor]

## Methods

Iterative and randomized methods. They run when explicitly selected or permitted by
`stx.Approx()`.

::: structax.methods
    options:
      show_root_heading: false
      show_root_toc_entry: false
      heading_level: 3
      members: [QRCholesky, Method, Approx, CG, MINRES, GMRES, LSMR, BiCGSTAB, Chebyshev, FlexibleCG, FlexibleGMRES, BlockCG, BlockGMRES, Lanczos, LOBPCG, RandomizedSVD, Hutchinson, HutchPP, XTrace, XDiag, SLQ, HagerHigham]

::: structax.functions.matrix_functions
    options:
      show_root_heading: false
      show_root_toc_entry: false
      heading_level: 3
      members: [LanczosFunction, TaylorExp]

::: structax.functions.spectral
    options:
      show_root_heading: false
      show_root_toc_entry: false
      heading_level: 3
      members: [Arnoldi]

::: structax.preconditioning
    options:
      show_root_heading: false
      show_root_toc_entry: false
      heading_level: 3
      members: [ADI]

::: structax.structures.block_banded
    options:
      show_root_heading: false
      show_root_toc_entry: false
      heading_level: 3
      members: [CyclicReduction]

## Preconditioners

Factories for a preconditioner, passed to an iterative method.

::: structax.methods
    options:
      show_root_heading: false
      show_root_toc_entry: false
      heading_level: 3
      members: [Nystrom, PivotedCholesky]

::: structax.preconditioning
    options:
      show_root_heading: false
      show_root_toc_entry: false
      heading_level: 3
      members: [strang_preconditioner, chan_preconditioner, block_schur_preconditioner, block_jacobi_preconditioner, kronecker_nearest_preconditioner, ic0_preconditioner, adaptive_nystrom]

::: structax.rules.randnla
    options:
      show_root_heading: false
      show_root_toc_entry: false
      heading_level: 3
      members: [randomized_svd_operator, nystrom_operator, interpolative_decomposition, cur_decomposition]

## Rules

The knowledge the planner uses. Extend it with your own rules; see
[Extending Structax](../guide/extending.md).

::: structax.rules.core
    options:
      show_root_heading: false
      show_root_toc_entry: false
      heading_level: 3
      members: [Rules]

::: structax.rules
    options:
      show_root_heading: false
      heading_level: 3
      members: [rewrite, factorization, reduction, fusion, fact, derivative, tangent, default_rules]

## Selected operators, thin factors and norms

`stx.axis_permutation(shape, axes)` transposes tensor axes in row-major order.
For example, `stx.axis_permutation((4, 4), (1, 0))` is the 16 × 16 commutation
permutation. It stores only the dimensions and axis order: apply, adjoint and inverse
use reshape and transpose, without allocating indices or forming a matrix. It is
orthogonal, with exact zero `logabsdet` and a determinant sign computed from axis parity.

`stx.select(indices, n, distinct=True)` promises that indices are pairwise distinct.
The plan depends on the promise, and each execution checks it: duplicate or out-of-range
indices produce `Status.VIOLATED`. A principal selection of a diagonal then remains
diagonal. Without the promise, repeated rows retain their off-diagonal correlations.

Use `stx.select(slice(start, stop), n)` or `stx.select(range(start, stop), n)` for a static
contiguous selection. Principal slices retain banded, Toeplitz and semiseparable storage.
Block-banded slices retain their block storage when both endpoints align with square
block boundaries. Arrayless constructors use the selected backend; for PyTorch, construct
static selections inside `with stx.use_backend("torch"):`.

Low-rank matrices remain products of operators. A thin QR on each outer factor, followed
by an SVD of the small core, serves `svdvals`, `pinv`, `lstsq`, `null_space`, and `norm`
without forming the full matrix. Sums of low-rank products can concatenate their factors
when the combined inner dimension stays smaller than the outer dimensions. Forming the
thin factors and small cores remains subject to `Limits.form`.

`stx.norm(A)` computes the Frobenius norm using scaled sums of squares. It supports stored
and structured entries, duplicate-coordinate aggregation in `StaticSparse`, disjoint
blocks, and Kronecker factors. `stx.norm(A, ord=2)` computes the spectral norm. These are
the only supported orders. General expressions use a dense fallback only when permitted
by `Limits.form`. The Frobenius derivative uses the normalized operator pairing and is
undefined at the zero operator.

`stx.root(A)` asks for a square factor `S` with `A = S @ S.H`. For a nonnegative diagonal
plus a PSD low-rank update with a positive-definite sum,
`stx.root(A, method=stx.QRCholesky())` explicitly chooses QR
of stacked square-root factors. It avoids forming the updated Gram matrix before the
factorization; small singular directions can therefore remain more accurate. Positive
literal or dynamic scalar term weights scale the stacked rows by their square
roots. Dynamic weights are checked for real, finite, strictly positive values. The square
output requires a formation limit of at least `n * n`. The update core may be an identity,
a promised PSD diagonal, or a positive-definite operator with a square-root form. Retain
this factorization for subsequent queries with
`stx.factor(A, serve=lambda K: stx.root(K, method=stx.QRCholesky()), limits=limits)`.

PSD diagonal contractions check real, nonnegative weights, including exact zeros.
Sampling uses guarded square roots, while derivatives of operator quantities act on
the original weights. QR-root derivatives differentiate the full covariance in the
triangular gauge, including nonzero derivatives at zero central weights.
A sampling factor itself is not differentiable at a zero variance;
the guarded square root uses a finite zero extension at that boundary.

Vertical diagonal penalties in least squares contribute structured normal equations.
Right diagonal scaling uses `D⁻¹ lstsq(A, y)` only with invertible `D`, full-column-rank
`A`, and no global singular-value cutoff. This condition preserves the minimum-norm
problem; arbitrary rank-deficient designs use the general spectral route.

## Specialist inspection and probing

::: structax.serialization
    options:
      members: [plan_summary, save_plan_metadata]

::: structax.structures.sparse_direct
    options:
      members: [SparseAnalysis, SparseOrdering, SparseQRAnalysis]

::: structax.functions.probing
    options:
      members: [GraphProbing, color_graph, probe_sparse]

::: structax.api
    options:
      members: [FactorQueryFactory, QueryFactory]

## Recurrence boundaries

`stx.state_response(op, u, initial_state=h0)` is a lazy joint query. Its result is
`(outputs, terminal_state)`; one sequential scan supplies both. It supports
`compute`, `plan`, `explain`, and `cost`, including `Limits(form=0)`. For example:

```python
y1, hmid = stx.compute(stx.state_response(chunk1, u1, initial_state=h0)).value
y2, hT = stx.compute(stx.state_response(chunk2, u2, initial_state=hmid)).value
```

Scalar `causal_ssm` and scalar finite `lti_ssm` update the state before reading the
output. `block_causal_ssm` and MIMO `lti_ssm` read the output before updating it.
Both return the state after the final update. Provide all T transitions in each
streaming chunk: scalar T−1 storage implies an identity first transition; block
T−1 storage implies a zero final transition. Empty sequences preserve the incoming
state. For multiple RHS columns, the boundary has shape `(state_size, columns)`.
Initial states and terminal states participate in forward and reverse AD.

::: structax.structures.semiseparable
    options:
      show_root_heading: false
      show_root_toc_entry: false
      heading_level: 3
      members: [state_response, StateResponse]

The `phi_action` derivative uses the block Fréchet identity for the specified
Taylor degree and scaling, with operator actions and vector storage throughout.
It approximates the analytic derivative at that Taylor accuracy; adaptive stopping
choices are held fixed. Increase `max_terms` or `scale` when the derivative needs
more accuracy than the primal action. It supports complex real-Hilbert pullbacks.

`LanczosFunction` saves the basis Q and spectral data of the small projection T.
Its derivative is exactly that of `Q f(Qᴴ A Q) Qᴴ b` with Q held fixed, using
Fréchet divided differences (including repeated nodes). It does not differentiate
Lanczos iterations or eigenvectors. This equals the full analytic derivative for
a complete basis, or for variations confined to the held invariant subspace.
**Primal convergence alone does not certify derivative convergence.** At early
breakdown, variations outside that subspace are projected out; in particular a
zero RHS has an empty held subspace. Use a larger, sufficiently spanning subspace
when derivatives in additional directions are required. The small spectral
projection is allowed under `Limits(form=0)`; the original operator is never formed.
