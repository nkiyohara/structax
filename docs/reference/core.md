# Core

Every builder, query, property, method and entry point of `structax`, the core package.

Guide → [Operators and queries](../guide/operators-and-queries.md) ·
[Planning and limits](../guide/planning-and-limits.md) ·
[Results and failures](../guide/results-and-failures.md)

Use the lowercase builders, such as `sx.dense`, `sx.kron` and `sx.eigenpairs`; the
examples use `import structax as sx`. Builders, queries, properties, methods and base
types such as `sx.CG` and `sx.Operator` are top-level names. The concrete operator and
query classes a builder returns live in their defining modules, such as
`structax.operators.Dense` and `structax.spectral_decompositions.Eigenpairs`; you need
them only to match on types, as a [rule](../guide/extending.md) does. Selected classes
are documented below beside their builders.

## Planning and running

Build a plan from queries, run it, and read what it chose.

::: structax.api
    options:
      show_root_heading: false
      show_root_toc_entry: false
      heading_level: 3
      members: [compute, unwrap, plan, factor, to_dense, explain, cost, inspect, calibrate_target, Plan, InspectionReport]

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
      members: [save_operator, load_operator, plan_summary, save_plan_metadata]

## Results, limits and errors

What a query returns, what a plan may use, and how planning fails.

::: structax.answers
    options:
      show_root_heading: false
      show_root_toc_entry: false
      heading_level: 3
      members: [Result, Status, Diagnostics]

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
      members: [PlanningError, SearchBudgetExceeded, Unsupported]

## Operators

Expressions for linear maps. A factorization is an operator too.

`A.conj()` takes the entrywise conjugate; `A.real` and `A.imag` are the
entrywise real and imaginary parts. They preserve structured sums, products,
Kronecker products and blocks, and support the same planned queries as other
operators. Double conjugation cancels; for a real operator, `A.real` and
`A.conj()` return `A`, and `A.imag` is a zero map.

`sx.skew_hermitian` promises `A.H = -A` and implies normality. Real scaling
and congruence preserve it; its exponential and Cayley transform
`sx.inv(sx.identity(n) - A) @ (sx.identity(n) + A)` are unitary.

`sx.diagonally_dominant` means strict **row** diagonal dominance:
`abs(A[i, i]) > sum(abs(A[i, j]) for j != i)`. It implies invertibility.
Together with `sx.hermitian` and `sx.positive_diagonal` (real, strictly positive
diagonal entries), it implies positive definiteness. Dense, diagonal, banded
and static sparse storage check these diagonal promises in time proportional
to stored entries. Transpose does not generally preserve row dominance.

::: structax.operators
    options:
      show_root_heading: false
      show_root_toc_entry: false
      heading_level: 3
      members: [Operator, Factored, Pseudoinverse, NullSpace, dense, diag, identity, identity_like, triangular, orthonormal, permutation, select, sparse, banded, circulant, toeplitz, tridiagonal_toeplitz, fourier, sine, product, kron, kron_sum, block, block_diag, stack, batched, hadamard, inv, pinv, null_space, orth_complement, low_rank, linear, jacobian, hessian]

::: structax.rules.cosine_shifted
    options:
      show_root_heading: false
      show_root_toc_entry: false
      heading_level: 3
      members: [cosine, Cosine, reflective_tridiagonal, ReflectiveTridiagonal]

## Structured families

Operators with their own factorizations.

::: structax.block_banded
    options:
      show_root_heading: false
      show_root_toc_entry: false
      heading_level: 3
      members: [block_banded, block_tridiagonal, block_bidiagonal, bordered_block_banded, periodic_block_tridiagonal, BlockBanded, BlockBidiagonal]

::: structax.sparse_direct
    options:
      show_root_heading: false
      show_root_toc_entry: false
      heading_level: 3
      members: [static_sparse, analyze_sparse, StaticSparse, SparseTriangular, SparseAnalysis, SparseOrdering]

::: structax.semiseparable
    options:
      show_root_heading: false
      show_root_toc_entry: false
      heading_level: 3
      members: [semiseparable, semiseparable_triangular, causal_ssm, Semiseparable, SemiseparableTriangular]

::: structax.lti_ssm
    options:
      show_root_heading: false
      show_root_toc_entry: false
      heading_level: 3
      members: [lti_ssm, bilinear_step, zoh_step, LTIStateSpace]

::: structax.hierarchical
    options:
      show_root_heading: false
      show_root_toc_entry: false
      heading_level: 3
      members: [hodlr, hss, HODLR, HSS, HODLRFactor, HSSULV]

::: structax.displacement
    options:
      show_root_heading: false
      show_root_toc_entry: false
      heading_level: 3
      members: [cauchy_like, toeplitz_to_cauchy_like, CauchyLike, GKOFactor]

::: structax.tiled
    options:
      show_root_heading: false
      show_root_toc_entry: false
      heading_level: 3
      members: [tiled_kernel, convolve, TiledKernel]

::: structax.tensor_train
    options:
      show_root_heading: false
      show_root_toc_entry: false
      heading_level: 3
      members: [tensor_train, tensor_train_vector, tensor_train_add, tensor_train_matmul, TensorTrain]

## Functions of operators

Matrix functions, applied through an eigenbasis, Schur–Parlett or a named method.

::: structax.operators
    options:
      show_root_heading: false
      show_root_toc_entry: false
      heading_level: 3
      members: [exp, log, power, sqrt]

::: structax.matrix_functions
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
      members: [assume, Property, hermitian, symmetric, normal, invertible, full_column_rank, full_row_rank, isometry, unitary, positive_semidefinite, positive_definite]

## Queries

Quantities of an operator. Nothing is computed until a plan runs.

::: structax.queries
    options:
      show_root_heading: false
      show_root_toc_entry: false
      heading_level: 3
      members: [Query, apply, matrix, solve, lstsq, quad, diagonal, trace, logdet, logabsdet, slogdet, eigvals, svdvals, sample]

::: structax.spectral_decompositions
    options:
      show_root_heading: false
      show_root_toc_entry: false
      heading_level: 3
      members: [eigenpairs, Eigenpairs, singular_triplets, SingularTriplets, krylov_projection, KrylovProjection]

::: structax.rules.cosine_shifted
    options:
      show_root_heading: false
      show_root_toc_entry: false
      heading_level: 3
      members: [shifted_solves, ShiftedSolve, det_poly, DetPoly]

::: structax.matrix_functions
    options:
      show_root_heading: false
      show_root_toc_entry: false
      heading_level: 3
      members: [chebyshev_poly, chebyshev_polys, ChebyshevPolynomial, phi_action, PhiAction]

::: structax.sparse_direct
    options:
      show_root_heading: false
      show_root_toc_entry: false
      heading_level: 3
      members: [inertia, Inertia, selected_inverse_entries, SelectedInverseEntries, sparse_inverse_block, SparseInverseBlock, sparse_cholesky_update, SparseCholeskyUpdate]

## Methods

Iterative and randomized methods. They run when explicitly selected or permitted by
`sx.Approx()`.

::: structax.methods
    options:
      show_root_heading: false
      show_root_toc_entry: false
      heading_level: 3
      members: [Method, Approx, CG, MINRES, GMRES, LSMR, Lanczos, LOBPCG, RandomizedSVD, Hutchinson, HutchPP, XTrace, XDiag, SLQ]

::: structax.matrix_functions
    options:
      show_root_heading: false
      show_root_toc_entry: false
      heading_level: 3
      members: [LanczosFunction, TaylorExp]

::: structax.spectral_decompositions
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
      members: [ADI, GraphProbing, color_graph, probe_sparse]

::: structax.block_banded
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
      members: [strang_preconditioner, chan_preconditioner, block_schur_preconditioner, adaptive_nystrom, lazy_nystrom]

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
