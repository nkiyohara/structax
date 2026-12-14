# Interop

Adapters to other libraries and to Lean 4. Core Structax never imports them, and each
needs only its own library: `stx.interop.jax`, `scipy` and `lean` need nothing extra;
`flax`, `equinox`, `torch` and `lineax` need the extra of the same name, as in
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
| `scipy` | [`from_scipy_sparse`](#structax.interop.scipy.from_scipy_sparse)`(m)`, [`to_scipy_sparse`](#structax.interop.scipy.to_scipy_sparse)`(A)` | SciPy sparse arrays to and from operators, never dense |
| `scipy` | [`from_scipy_linear_operator`](#structax.interop.scipy.from_scipy_linear_operator), [`to_scipy_linear_operator`](#structax.interop.scipy.to_scipy_linear_operator) | `scipy.sparse.linalg.LinearOperator` to and from operators |
| `lineax` | [`from_lineax`](#structax.interop.lineax.from_lineax), [`to_lineax`](#structax.interop.lineax.to_lineax) | Lineax operators to and from operators, with tags as promises |
| `lean` | [`prove`](#structax.interop.lean.prove)`(plan, lean_root=None)`, [`Proof`](#structax.interop.lean.Proof) | Lean source for a plan's exact steps, and what it covers |
| `lean` | [`plan`](#structax.interop.lean.plan)`(query, *, lean_root, outputs=None, ...)` | Select a program under a forward proof requirement |
| `lean` | [`VerifiedRun`](#structax.interop.lean.VerifiedRun), [`ColumnBounds`](#structax.interop.lean.ColumnBounds) | Inspect bounds and results together for each output and column |
| `lean` | [`CheckedWoodburyPair`](#structax.interop.lean.CheckedWoodburyPair) | Check a solve and logdet using one small LU or Cholesky factorization |
| `lean` | [`CheckedWoodburySolve`](#structax.interop.lean.CheckedWoodburySolve) | Check a NumPy low-rank solve and its residual action across a pivoted LU |
| `lean` | [`CheckedActions`](#structax.interop.lean.CheckedActions) | Check a NumPy dense action plan and its column masks in Lean |
| `lean` | [`CheckedPlan`](#structax.interop.lean.CheckedPlan) | Verify an existing program for a single query or a flat tuple |
| `lean` | [`ProductObligation`](#structax.interop.lean.ProductObligation), [`ProductBound`](#structax.interop.lean.ProductBound) | Inspect the emitted theorem and the measured error for a diagonal product |
| `lean` | [`VerifiedPlan`](#structax.interop.lean.VerifiedPlan) | Run the selected program on new inputs of the same layout |
| `lean` | [`VerificationReport`](#structax.interop.lean.VerificationReport) | Inspect the objective, candidate counts and optimality |
| `lean` | [`VerificationAttempt`](#structax.interop.lean.VerificationAttempt) | Inspect one proposal's costs, outcome and rejection reason |
| `lean` | [`VerificationError`](#structax.interop.lean.VerificationError) | Read the reason and report when selection fails |
| `lean` | [`CheckedDiagonalSolve`](#structax.interop.lean.CheckedDiagonalSolve)`(plan, *, lean_root, timeout=120)` | Check and execute a real NumPy diagonal solve with multiple columns |
| `lean` | [`theorems`](#structax.interop.lean.theorems)`(root)` | The theorems of a Lean library |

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
distinguish exporting a proof, checking a selected program and selecting a
program under a proof requirement. The specialized checkers, internal
representation and evidence formats are experimental. Save the ordinary
plan and check it again after loading.

Use [`CheckedPlan`](#structax.interop.lean.CheckedPlan),
[`CheckedDiagonalSolve.run`](#structax.interop.lean.CheckedDiagonalSolve.run)
or [`VerifiedPlan.run`](#structax.interop.lean.VerifiedPlan.run) to retrieve
the results and error bounds from the same call. In `run.bounds[i][j]`,
`i` is the output index and `j` is the right-hand side column. A product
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

::: structax.interop.lean.plan
    options:
      heading_level: 3
      show_root_full_path: false

::: structax.interop.lean.VerifiedPlan
    options:
      heading_level: 3
      show_root_full_path: false
      members: [outputs, source, fingerprint, rational_entries, run, results, explain]

::: structax.interop.lean.VerifiedRun
    options:
      heading_level: 3
      show_root_full_path: false

::: structax.interop.lean.CheckedActions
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
      members: [run, rational_entries]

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
      members: [forward_squared]

::: structax.interop.lean.VerificationReport
    options:
      heading_level: 3
      show_root_full_path: false
      members: [optimal, check_seconds, explain]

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
      inherited_members: [run]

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
