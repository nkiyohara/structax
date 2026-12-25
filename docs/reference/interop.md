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

Use `lean.check` when you already have a NumPy plan, including a plan loaded
from disk. Use `lean.plan` when the guarantee should guide the search for a
program. Both require a trusted, built Lean project at `lean_root`. See the
[verification paths](../concepts/lean-proofs.md#verification-paths) for the
assumptions behind each guarantee.

!!! warning "Experimental"

    The checked execution and selection interfaces, the typed SSA representation
    and the evidence format may change. Save the ordinary plan and check it
    again after loading.

### Checked execution and selection

| Symbol | Role |
|---|---|
| [`check`](#structax.interop.lean.check)`(plan, *, lean_root, outputs=None, require="bound", ...)` | Check the program of a plan for any supported query |
| [`plan`](#structax.interop.lean.plan)`(query, *, lean_root, outputs=None, require="bound", ...)` | Select a program under a forward proof requirement. Woodbury queries and Kronecker pencils need `require="exact"`, except a single solve with a positive diagonal plus `low_rank(U)` |
| [`VerifiedPlan`](#structax.interop.lean.VerifiedPlan) | Run the selected program on new inputs of the same layout |
| [`VerificationReport`](#structax.interop.lean.VerificationReport), [`VerificationAttempt`](#structax.interop.lean.VerificationAttempt) | The objective, candidate counts and optimality; the cost, outcome and reason for one proposal |
| [`VerificationError`](#structax.interop.lean.VerificationError) | The reason and report when selection fails |
| [`Checked`](#structax.interop.lean.Checked) | The interface of a checked program: its guarantees, its frozen program and its calls |
| [`Guarantee`](#structax.interop.lean.Guarantee), [`TcbTier`](#structax.interop.lean.TcbTier) | The requested and proved contract, and what must be trusted to accept its evidence |

Both functions default to `require="bound"`. Each requested output must
support a conditional error bound. Use `require="exact"` for exact agreement
of the forward program under the stated premises. A request fails if any
selected output lacks the requested guarantee.

| Query | Request |
|---|---|
| Diagonal solves and products, [positive diagonal plus a Gram](../concepts/lean-proofs.md#bounding-the-errors-of-a-woodbury-solve), [tensor contraction with a structured solve](../concepts/lean-proofs.md#checking-a-tensor-contraction-and-a-solve-of-it) | The default checks agreement and a conditional bound |
| Dense or banded [positive definite solve](../concepts/lean-proofs.md#bounding-the-errors-of-a-definite-solve) within the size limits | The default checks a bound only |
| General Woodbury solve, shared solve and logdet, [two-term Kronecker pencil](../concepts/lean-proofs.md#checking-a-kronecker-pencil) | Pass `require="exact"` |
| Dense actions and 2 × 2 block solves | Use `lean.check` with `require="exact"` on an existing plan |

In v0.5.0, replace per-query constructors with `lean.check(plan, lean_root=..., require=...)`.
For a single query, including a dense action, `checked.results(query)` returns
one `Result`. A tuple of queries returns a tuple in query order.
`checked.rational_entries` reports how many entries a call can check with exact arithmetic.

### Runtime bounds

Lean proves an implication before execution. Each call evaluates its premises
on the inputs and returned values.

| Symbol | Role |
|---|---|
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

Use [`Checked.run`](#structax.interop.lean.Checked.run) to retrieve the results and
error bounds from the same call. In `run.bounds[i][j]`, `i` is the output index and `j` is the right-hand side column. A product
has one bound at `run.bounds[i][0]` for its whole diagonal. Check
`run.bounds[i]` first if some outputs were excluded from verification.
See [reading the bounds](../concepts/lean-proofs.md#reading-the-bounds)
for the exact inequalities.

### Offline coverage and gap auditing

`lean.prove(plan)` exports Lean source and reports certificate coverage and
gaps by output. `Proof.check(lean_root)` compiles that source. Neither step
binds an executable or establishes an error bound for a call. Retirement of
`lean.prove` is tracked in [#138](https://github.com/nkiyohara/structax/issues/138)
for v0.6.0.

| Symbol | Role |
|---|---|
| [`prove`](#structax.interop.lean.prove)`(plan, lean_root=None)` | Lean source for the exact steps of a plan, with certificates, premises and gaps |
| [`Proof`](#structax.interop.lean.Proof), [`Coverage`](#structax.interop.lean.Coverage) | The exported source and the classification of each step and output |
| [`Certificate`](#structax.interop.lean.Certificate), [`CertificateStep`](#structax.interop.lean.CertificateStep), [`CertificateGap`](#structax.interop.lean.CertificateGap) | A certified query, one of its steps, or the reason a query has no certificate |
| [`Obligation`](#structax.interop.lean.Obligation), [`NumericalSpec`](#structax.interop.lean.NumericalSpec), [`Premise`](#structax.interop.lean.Premise) | A cited theorem, a numerical method's specification, or a condition of a certificate |
| [`BoundObligation`](#structax.interop.lean.BoundObligation), [`ProductObligation`](#structax.interop.lean.ProductObligation) | The exported conditional bound theorem for a solve or a diagonal product |
| [`theorems`](#structax.interop.lean.theorems)`(lean_root=root)` | The theorems of a Lean library |

### API details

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
