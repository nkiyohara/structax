# Interop

Adapters to other libraries and to Lean 4. Core Structax does not import them, and
each depends only on its own library: `stx.interop.jax`, `scipy` and `lean` need no
extra; `flax`, `equinox`, `torch` and `lineax` need the extra of the same name, as in
`pip install structax[torch]`.

Guide → [Frameworks and backends](../guide/frameworks-and-backends.md)

## Summary

| Module | Symbol | Role |
|---|---|---|
| `jax` | [`pytree_coordinates`](#structax.interop.jax.pytree_coordinates)`(tree)`, [`PyTreeCoordinates`](#structax.interop.jax.PyTreeCoordinates) | Flat coordinates for the inexact leaves of a PyTree, with Jacobians and Hessians as operators |
| `jax` | [`linear`](#structax.interop.jax.linear)`(fn, x, *args)` | A linear PyTree map, with its adjoint from `jax.linear_transpose` |
| `flax` | [`module_coordinates`](#structax.interop.flax.module_coordinates)`(model)`, [`linear`](#structax.interop.flax.linear)`(module, x)` | The same for Flax NNX modules |
| `equinox` | [`module_coordinates`](#structax.interop.equinox.module_coordinates)`(model, filter_spec)`, [`linear`](#structax.interop.equinox.linear)`(module, x)` | The same for Equinox modules |
| `torch` | [`module_coordinates`](#structax.interop.torch.module_coordinates)`(model)`, [`linear`](#structax.interop.torch.linear)`(module, x)` | The same for `nn.Module`, with `torch.autograd` |
| `torch` | [`from_torch_sparse`](#structax.interop.torch.from_torch_sparse)`(t)` | A COO, CSR or CSC tensor as an operator |
| `scipy` | [`from_scipy_sparse`](#structax.interop.scipy.from_scipy_sparse)`(m)`, [`to_scipy_sparse`](#structax.interop.scipy.to_scipy_sparse)`(A)` | SciPy sparse arrays to and from operators without forming a dense matrix |
| `scipy` | [`from_scipy_linear_operator`](#structax.interop.scipy.from_scipy_linear_operator), [`to_scipy_linear_operator`](#structax.interop.scipy.to_scipy_linear_operator) | `scipy.sparse.linalg.LinearOperator` to and from operators |
| `lineax` | [`from_lineax`](#structax.interop.lineax.from_lineax), [`to_lineax`](#structax.interop.lineax.to_lineax) | Lineax operators to and from operators, with tags as promises |
| `lean` | See [Lean](#lean) | Proof export, checked execution and selection under a proof requirement |

::: structax.interop
    options:
      show_root_heading: false
      show_root_toc_entry: false
      heading_level: 3
      members: false

## JAX PyTrees

Flat coordinates and linear maps for any JAX PyTree, including Flax Linen parameters.
Needs only JAX.

::: structax.interop.jax
    options:
      show_root_heading: false
      show_root_toc_entry: false
      heading_level: 3
      members: false

::: structax.interop.jax.pytree_coordinates
    options:
      heading_level: 3
      show_root_full_path: false

::: structax.interop.jax.PyTreeCoordinates
    options:
      heading_level: 3
      show_root_full_path: false

::: structax.interop.jax.linear
    options:
      heading_level: 3
      show_root_full_path: false

## Flax NNX

Install `structax[flax]`.

::: structax.interop.flax
    options:
      show_root_heading: false
      show_root_toc_entry: false
      heading_level: 3
      members: false

::: structax.interop.flax.module_coordinates
    options:
      heading_level: 3
      show_root_full_path: false

::: structax.interop.flax.ModuleCoordinates
    options:
      heading_level: 3
      show_root_full_path: false

::: structax.interop.flax.linear
    options:
      heading_level: 3
      show_root_full_path: false

## Equinox

Install `structax[equinox]`.

::: structax.interop.equinox
    options:
      show_root_heading: false
      show_root_toc_entry: false
      heading_level: 3
      members: false

::: structax.interop.equinox.module_coordinates
    options:
      heading_level: 3
      show_root_full_path: false

::: structax.interop.equinox.ModuleCoordinates
    options:
      heading_level: 3
      show_root_full_path: false

::: structax.interop.equinox.linear
    options:
      heading_level: 3
      show_root_full_path: false

## PyTorch

Install `structax[torch]`.

::: structax.interop.torch
    options:
      show_root_heading: false
      show_root_toc_entry: false
      heading_level: 3
      members: false

::: structax.interop.torch.module_coordinates
    options:
      heading_level: 3
      show_root_full_path: false

::: structax.interop.torch.ModuleCoordinates
    options:
      heading_level: 3
      show_root_full_path: false

::: structax.interop.torch.linear
    options:
      heading_level: 3
      show_root_full_path: false

::: structax.interop.torch.from_torch_sparse
    options:
      heading_level: 3
      show_root_full_path: false

## SciPy

::: structax.interop.scipy
    options:
      show_root_heading: false
      show_root_toc_entry: false
      heading_level: 3
      members: false

::: structax.interop.scipy.from_scipy_sparse
    options:
      heading_level: 3
      show_root_full_path: false

::: structax.interop.scipy.to_scipy_sparse
    options:
      heading_level: 3
      show_root_full_path: false

::: structax.interop.scipy.from_scipy_linear_operator
    options:
      heading_level: 3
      show_root_full_path: false

::: structax.interop.scipy.to_scipy_linear_operator
    options:
      heading_level: 3
      show_root_full_path: false

## Lineax

Install `structax[lineax]`.

::: structax.interop.lineax
    options:
      show_root_heading: false
      show_root_toc_entry: false
      heading_level: 3
      members: false

::: structax.interop.lineax.from_lineax
    options:
      heading_level: 3
      show_root_full_path: false

::: structax.interop.lineax.to_lineax
    options:
      heading_level: 3
      show_root_full_path: false

## Lean

The [verification paths](../concepts/lean-proofs.md#verification-paths)
describe three kinds of evidence. The tables below group the module by them.
Save the ordinary plan and check it again after loading.

!!! warning "Experimental"

    The checked-execution and selection interfaces below, the typed SSA
    representation they check and the evidence record format are experimental in
    v0.4.0 and may change in later releases.

The offline audit exports Lean source for a plan without executing it.

| Symbol | Role |
|---|---|
| [`prove`](#structax.interop.lean.prove)`(plan, lean_root=None)` | Lean source for the exact steps of a plan, with certificates, premises and gaps |
| [`Proof`](#structax.interop.lean.Proof), [`Coverage`](#structax.interop.lean.Coverage) | The exported source and the classification of each step and output |
| [`Certificate`](#structax.interop.lean.Certificate), [`CertificateStep`](#structax.interop.lean.CertificateStep), [`CertificateGap`](#structax.interop.lean.CertificateGap) | A certified query, one of its steps, or the reason a query has no certificate |
| [`Obligation`](#structax.interop.lean.Obligation), [`NumericalSpec`](#structax.interop.lean.NumericalSpec), [`Premise`](#structax.interop.lean.Premise) | A cited theorem, a numerical method's specification, or a condition of a certificate |
| [`BoundObligation`](#structax.interop.lean.BoundObligation), [`ProductObligation`](#structax.interop.lean.ProductObligation) | The exported conditional bound theorem for a solve or a diagonal product |
| [`theorems`](#structax.interop.lean.theorems)`(root)` | The theorems of a Lean library |

One experimental function checks an existing plan. Lean checks the selected program
against the query before execution, and each call runs that program. The request fails
unless every requested output meets the requested guarantee.

| Symbol | Role |
|---|---|
| [`check`](#structax.interop.lean.check)`(plan, *, lean_root, outputs=None, require="bound", ...)` | Check the program of a plan for any supported query |
| [`Checked`](#structax.interop.lean.Checked) | The interface of a checked program: its guarantees, its frozen program and its calls |
| [`Guarantee`](#structax.interop.lean.Guarantee), [`TcbTier`](#structax.interop.lean.TcbTier) | The requested and proved contract, and what must be trusted to accept its evidence |

The following entry points call `check` for one kind of query each. These have exact
agreement only.

| Symbol | Role |
|---|---|
| [`CheckedActions`](#structax.interop.lean.CheckedActions) | NumPy dense actions and their column masks |
| [`CheckedWoodburySolve`](#structax.interop.lean.CheckedWoodburySolve) | A NumPy low-rank solve and its residual action across a pivoted LU |
| [`CheckedWoodburyPair`](#structax.interop.lean.CheckedWoodburyPair) | A solve and logdet that share one small LU or Cholesky factorization |
| [`CheckedBlockSolve`](#structax.interop.lean.CheckedBlockSolve) | A NumPy 2 × 2 block solve through the LU factors of one block and its Schur complement |

Products and definite solves with a [sum of two Kronecker
products](../concepts/lean-proofs.md#checking-a-kronecker-pencil) have no entry point
of their own. Use `check` with `require="exact"`. A [tensor contraction returned with a
structured solve of it](../concepts/lean-proofs.md#checking-a-tensor-contraction-and-a-solve-of-it)
has none either. Use `check` with its default, which requires an error bound. Nor do
solves with a dense or banded [positive definite
matrix](../concepts/lean-proofs.md#bounding-the-errors-of-a-definite-solve). `check` and
`plan` give them a bound without exact agreement.

The following entry points and records also concern conditional runtime error bounds.
Lean proves an implication before execution, and each call evaluates its premises in
exact rational arithmetic.

| Symbol | Role |
|---|---|
| [`CheckedDiagonalSolve`](#structax.interop.lean.CheckedDiagonalSolve)`(plan, *, lean_root, timeout=120)` | A real NumPy diagonal solve with several right-hand-side columns |
| [`CheckedPlan`](#structax.interop.lean.CheckedPlan) | An existing program for one query or a flat tuple of supported solves and products |
| [`VerifiedRun`](#structax.interop.lean.VerifiedRun) | The results and bounds of one call, for each output and column |
| [`ColumnBounds`](#structax.interop.lean.ColumnBounds), [`ProductBound`](#structax.interop.lean.ProductBound) | The exact bounds for one solve column or one diagonal product |
| [`SolveErrors`](#structax.interop.lean.SolveErrors) | Both sides of the residual, forward error and backward error of one column of a solve with a [positive diagonal plus a Gram](../concepts/lean-proofs.md#bounding-the-errors-of-a-woodbury-solve) or with a dense or banded [positive definite matrix](../concepts/lean-proofs.md#bounding-the-errors-of-a-definite-solve) |
| [`Enclosure`](#structax.interop.lean.Enclosure) | One quantity of a bound: its exact value, lower bound and upper bound, apart from the threshold of a test |

Budgets derive evidence for composite matrices from that of their parts, and enclose the
errors of a returned solution. They evaluate theorems of the Lean library in exact
arithmetic without running Lean or checking a program. See
[evidence for composite matrices](../concepts/lean-proofs.md#evidence-for-composite-matrices).
`check` evaluates the same rules for a tensor contraction and a structured solve of it,
and `run.bounds` then holds an `Enclosure` or a `SolveErrors` for each column.

| Symbol | Role |
|---|---|
| [`Budget`](#structax.interop.lean.Budget) | Norm, stability and error evidence of one matrix, with a rule for each way to combine matrices |
| [`NormBounds`](#structax.interop.lean.NormBounds), [`StabilityBounds`](#structax.interop.lean.StabilityBounds) | Both sides of the norm, and lower bounds that control the inverse |
| [`SolveErrors`](#structax.interop.lean.SolveErrors) | The residual, forward error and backward error of one column, from both sides. |
| [`Verdict`](#structax.interop.lean.Verdict) | The comparison of an enclosure with a tolerance: pass, fail or unresolved |

Dyadic certificates check bounds in integer arithmetic on the bits of stored arrays. Lean
proves the checks sound, and its kernel can evaluate a small instance again. See
[checks on the stored bits](../concepts/lean-proofs.md#checks-on-the-stored-bits).

| Symbol | Role |
|---|---|
| [`DyadicCertificate`](#structax.interop.lean.DyadicCertificate) | Checked bounds on a residual, a diagonal solve, the smallest eigenvalue or a symmetric solve |
| [`KernelReplay`](#structax.interop.lean.KernelReplay) | One certificate whose check the Lean kernel evaluated |
| [`Dyadic`](#structax.interop.lean.Dyadic) | An integer times a power of two, with exact arithmetic and bit decoding |

Experimental selection under a proof requirement searches for the cheapest program
whose selected outputs meet the contracts above.

| Symbol | Role |
|---|---|
| [`plan`](#structax.interop.lean.plan)`(query, *, lean_root, outputs=None, require="bound", ...)` | Select a program under a forward proof requirement. Woodbury queries and Kronecker pencils need `require="exact"`, except a single solve with a positive diagonal plus `low_rank(U)` |
| [`VerifiedPlan`](#structax.interop.lean.VerifiedPlan) | Run the selected program on new inputs of the same layout |
| [`VerificationReport`](#structax.interop.lean.VerificationReport), [`VerificationAttempt`](#structax.interop.lean.VerificationAttempt) | The objective, candidate counts and optimality; the cost, outcome and reason for one proposal |
| [`VerificationError`](#structax.interop.lean.VerificationError) | The reason and report when selection fails |

Use [`Checked.run`](#structax.interop.lean.Checked.run) to retrieve the results and
error bounds from the same call. In `run.bounds[i][j]`, `i` is the output index and `j` is the right-hand side column. A product
has one bound at `run.bounds[i][0]` for its whole diagonal. Check
`run.bounds[i]` first if some outputs were excluded from verification.
See [reading the bounds](../concepts/lean-proofs.md#reading-the-bounds)
for the exact inequalities.

::: structax.interop.lean
    options:
      show_root_heading: false
      show_root_toc_entry: false
      heading_level: 3
      members: false

::: structax.interop.lean.prove
    options:
      heading_level: 3
      show_root_full_path: false

::: structax.interop.lean.check
    options:
      heading_level: 3
      show_root_full_path: false

::: structax.interop.lean.Checked
    options:
      heading_level: 3
      show_root_full_path: false

::: structax.interop.lean.Guarantee
    options:
      heading_level: 3
      show_root_full_path: false

::: structax.interop.lean.TcbTier
    options:
      heading_level: 3
      show_root_full_path: false

::: structax.interop.lean.Enclosure
    options:
      heading_level: 3
      show_root_full_path: false

::: structax.interop.lean.Budget
    options:
      heading_level: 3
      show_root_full_path: false
      members: [diagonal, dense, low_rank, block_diagonal, kronecker, kronecker_sum, observe, solve_errors, leaves, entries]

::: structax.interop.lean.NormBounds
    options:
      heading_level: 3
      show_root_full_path: false

::: structax.interop.lean.StabilityBounds
    options:
      heading_level: 3
      show_root_full_path: false

::: structax.interop.lean.SolveErrors
    options:
      heading_level: 3
      show_root_full_path: false

::: structax.interop.lean.Verdict
    options:
      heading_level: 3
      show_root_full_path: false

::: structax.interop.lean.DyadicCertificate
    options:
      heading_level: 3
      show_root_full_path: false
      members: [residual, diagonal_solve, shifted_cholesky, solve_errors, verify, replay, tcb_tier, trusted]

::: structax.interop.lean.KernelReplay
    options:
      heading_level: 3
      show_root_full_path: false

::: structax.interop.lean.Dyadic
    options:
      heading_level: 3
      show_root_full_path: false
      members: [of, from_bits, fraction]

::: structax.interop.lean.plan
    options:
      heading_level: 3
      show_root_full_path: false

::: structax.interop.lean.VerifiedPlan
    options:
      heading_level: 3
      show_root_full_path: false
      members: [rational_entries, explain]

::: structax.interop.lean.VerifiedRun
    options:
      heading_level: 3
      show_root_full_path: false

::: structax.interop.lean.CheckedActions
    options:
      heading_level: 3
      show_root_full_path: false
      members: [results]

::: structax.interop.lean.CheckedBlockSolve
    options:
      heading_level: 3
      show_root_full_path: false
      members: [results]

::: structax.interop.lean.CheckedWoodburyPair
    options:
      heading_level: 3
      show_root_full_path: false
      members: [results]

::: structax.interop.lean.CheckedWoodburySolve
    options:
      heading_level: 3
      show_root_full_path: false
      members: [results]

::: structax.interop.lean.CheckedPlan
    options:
      heading_level: 3
      show_root_full_path: false
      inherited_members: [run, rational_entries]
      members: [run, results, rational_entries]

::: structax.interop.lean.ProductObligation
    options:
      heading_level: 3
      show_root_full_path: false

::: structax.interop.lean.ProductBound
    options:
      heading_level: 3
      show_root_full_path: false

::: structax.interop.lean.BoundObligation
    options:
      heading_level: 3
      show_root_full_path: false

::: structax.interop.lean.ColumnBounds
    options:
      heading_level: 3
      show_root_full_path: false
      members: [forward_squared, forward_squared_exact, enclosures]

::: structax.interop.lean.VerificationReport
    options:
      heading_level: 3
      show_root_full_path: false
      members: [optimal, undecided, check_seconds, explain]

::: structax.interop.lean.VerificationAttempt
    options:
      heading_level: 3
      show_root_full_path: false

::: structax.interop.lean.VerificationError
    options:
      heading_level: 3
      show_root_full_path: false

::: structax.interop.lean.CheckedDiagonalSolve
    options:
      heading_level: 3
      show_root_full_path: false
      members: [run, results]
      inherited_members: [run, results]

::: structax.interop.lean.Proof
    options:
      heading_level: 3
      show_root_full_path: false

::: structax.interop.lean.Coverage
    options:
      heading_level: 3
      show_root_full_path: false

::: structax.interop.lean.Certificate
    options:
      heading_level: 3
      show_root_full_path: false

::: structax.interop.lean.CertificateStep
    options:
      heading_level: 3
      show_root_full_path: false

::: structax.interop.lean.CertificateGap
    options:
      heading_level: 3
      show_root_full_path: false

::: structax.interop.lean.Obligation
    options:
      heading_level: 3
      show_root_full_path: false

::: structax.interop.lean.NumericalSpec
    options:
      heading_level: 3
      show_root_full_path: false

::: structax.interop.lean.Premise
    options:
      heading_level: 3
      show_root_full_path: false

::: structax.interop.lean.Validation
    options:
      heading_level: 3
      show_root_full_path: false

::: structax.interop.lean.UnvalidatedStep
    options:
      heading_level: 3
      show_root_full_path: false

::: structax.interop.lean.Composition
    options:
      heading_level: 3
      show_root_full_path: false

::: structax.interop.lean.theorems
    options:
      heading_level: 3
      show_root_full_path: false
