# Migrating to Structax v0.6.0

Structax v0.5.0 exported 218 names at the root. Adding `stx.recover` brought
the count to 219. Moving 138 names, adding four namespaces and adding
`stx.stop_gradient` brings the v0.6.0 root to 86 names, including 19 namespaces.
Accessing a former root name raises `AttributeError`.

With `import structax as stx`, change `stx.CG()` to `stx.methods.CG()`.
For a direct import, change `from structax import CG` to
`from structax.methods import CG`. The constructor arguments stay the same.

In PyTorch, `stx.linear`, `stx.jacobian` and `stx.hessian` now raise `ValueError`
if the result depends on a closed-over tensor whose gradient is recorded. Earlier versions
dropped that gradient silently. See
[Freezing part of a model](derivatives.md#freezing-part-of-a-model).

## Freeze boundary

Starting in v0.6.0, Structax commits to keeping the following numerical API
compatible through v1.0.

- The 86 names in `structax.__all__`, the `__all__` lists of the 19 public
  namespaces and the signatures of public functions and constructors.
- The integer codes, meanings and masking behavior of `Status`, including
  per-column failure isolation.
- The semantics of `stx.recover`. A single checked record can recover individual
  columns. A composite carry accepts a batch lane only if every stored check in
  that lane succeeds. The fallback must match the candidate's structure,
  metadata, shapes, dtypes, backends and devices.
- The `PyTreeDef` of an `OnlineGaussian` stays invariant for its lifetime after
  initialization, including across updates.

The planner may choose different plans. Cost estimates, the wording of
`explain()`, the saved plan format and the internal leaf layout of
`OnlineGaussian` may change between releases. Rebuild saved plans from their
queries when upgrading. The experimental APIs in `stx.interop.lean` and
`stx.api.experimental` and the `__all__` lists of extension modules such as
`structax.operators`, `structax.queries` and `structax.functions` remain outside
the freeze.

## Migration table

Use the right column for new code. Each section links to the relevant reference.

### [Tensor operations](../reference/tensor_ops.md) (35)

| Through v0.5 | From v0.6 |
|---|---|
| `stx.as_operator` | `stx.tensor_ops.as_operator` |
| `stx.Axis` | `stx.tensor_ops.Axis` |
| `stx.axis_permutation` | `stx.tensor_ops.axis_permutation` |
| `stx.broadcast_to` | `stx.tensor_ops.broadcast_to` |
| `stx.concatenate` | `stx.tensor_ops.concatenate` |
| `stx.cp_unfold` | `stx.tensor_ops.cp_unfold` |
| `stx.cumsum` | `stx.tensor_ops.cumsum` |
| `stx.diff` | `stx.tensor_ops.diff` |
| `stx.expand_dims` | `stx.tensor_ops.expand_dims` |
| `stx.flip` | `stx.tensor_ops.flip` |
| `stx.inner` | `stx.tensor_ops.inner` |
| `stx.mean` | `stx.tensor_ops.mean` |
| `stx.moveaxis` | `stx.tensor_ops.moveaxis` |
| `stx.multiply` | `stx.tensor_ops.multiply` |
| `stx.ones` | `stx.tensor_ops.ones` |
| `stx.ones_like` | `stx.tensor_ops.ones_like` |
| `stx.outer` | `stx.tensor_ops.outer` |
| `stx.pad` | `stx.tensor_ops.pad` |
| `stx.partial_trace` | `stx.tensor_ops.partial_trace` |
| `stx.repeat` | `stx.tensor_ops.repeat` |
| `stx.reshape` | `stx.tensor_ops.reshape` |
| `stx.roll` | `stx.tensor_ops.roll` |
| `stx.rowwise_kron` | `stx.tensor_ops.rowwise_kron` |
| `stx.Signature` | `stx.tensor_ops.Signature` |
| `stx.squeeze` | `stx.tensor_ops.squeeze` |
| `stx.stack` | `stx.tensor_ops.stack` |
| `stx.sum` | `stx.tensor_ops.sum` |
| `stx.swapaxes` | `stx.tensor_ops.swapaxes` |
| `stx.tensordot` | `stx.tensor_ops.tensordot` |
| `stx.TensorNetwork` | `stx.tensor_ops.TensorNetwork` |
| `stx.TensorSpace` | `stx.tensor_ops.TensorSpace` |
| `stx.tile` | `stx.tensor_ops.tile` |
| `stx.tucker_unfold` | `stx.tensor_ops.tucker_unfold` |
| `stx.zeros` | `stx.tensor_ops.zeros` |
| `stx.zeros_like` | `stx.tensor_ops.zeros_like` |

### [Linear algebra](../reference/linalg.md) (37)

| Through v0.5 | From v0.6 |
|---|---|
| `stx.chebyshev_action` | `stx.linalg.chebyshev_action` |
| `stx.chebyshev_actions` | `stx.linalg.chebyshev_actions` |
| `stx.compatible_solve` | `stx.linalg.compatible_solve` |
| `stx.cond` | `stx.linalg.cond` |
| `stx.constrained_solve` | `stx.linalg.constrained_solve` |
| `stx.coshm` | `stx.linalg.coshm` |
| `stx.cosm` | `stx.linalg.cosm` |
| `stx.dense_entries` | `stx.linalg.dense_entries` |
| `stx.det_polynomial` | `stx.linalg.det_polynomial` |
| `stx.entries` | `stx.linalg.entries` |
| `stx.fractional_matrix_power` | `stx.linalg.fractional_matrix_power` |
| `stx.generalized_eigenpairs` | `stx.linalg.generalized_eigenpairs` |
| `stx.generalized_schur` | `stx.linalg.generalized_schur` |
| `stx.inertia` | `stx.linalg.inertia` |
| `stx.inv_sqrtm` | `stx.linalg.inv_sqrtm` |
| `stx.krylov_projection` | `stx.linalg.krylov_projection` |
| `stx.log_pdet` | `stx.linalg.log_pdet` |
| `stx.logm` | `stx.linalg.logm` |
| `stx.matrix_function` | `stx.linalg.matrix_function` |
| `stx.null_space` | `stx.linalg.null_space` |
| `stx.orth_complement` | `stx.linalg.orth_complement` |
| `stx.PartialFraction` | `stx.linalg.PartialFraction` |
| `stx.phi_action` | `stx.linalg.phi_action` |
| `stx.polar` | `stx.linalg.polar` |
| `stx.principal_angles` | `stx.linalg.principal_angles` |
| `stx.rational_action` | `stx.linalg.rational_action` |
| `stx.rational_residuals` | `stx.linalg.rational_residuals` |
| `stx.rcond` | `stx.linalg.rcond` |
| `stx.restricted_logdet` | `stx.linalg.restricted_logdet` |
| `stx.shifted_solves` | `stx.linalg.shifted_solves` |
| `stx.singular_value_function` | `stx.linalg.singular_value_function` |
| `stx.sinhm` | `stx.linalg.sinhm` |
| `stx.sinm` | `stx.linalg.sinm` |
| `stx.spectral_projector` | `stx.linalg.spectral_projector` |
| `stx.sqrt_factor` | `stx.linalg.sqrt_factor` |
| `stx.sqrtm` | `stx.linalg.sqrtm` |
| `stx.tanhm` | `stx.linalg.tanhm` |

### [Methods](../reference/methods.md) (30)

| Through v0.5 | From v0.6 |
|---|---|
| `stx.ADI` | `stx.methods.ADI` |
| `stx.Arnoldi` | `stx.methods.Arnoldi` |
| `stx.ArnoldiFunction` | `stx.methods.ArnoldiFunction` |
| `stx.Auto` | `stx.methods.Auto` |
| `stx.BiCGSTAB` | `stx.methods.BiCGSTAB` |
| `stx.BlockCG` | `stx.methods.BlockCG` |
| `stx.BlockGMRES` | `stx.methods.BlockGMRES` |
| `stx.CG` | `stx.methods.CG` |
| `stx.Chebyshev` | `stx.methods.Chebyshev` |
| `stx.CirculantEmbedding` | `stx.methods.CirculantEmbedding` |
| `stx.FlexibleCG` | `stx.methods.FlexibleCG` |
| `stx.FlexibleGMRES` | `stx.methods.FlexibleGMRES` |
| `stx.GMRES` | `stx.methods.GMRES` |
| `stx.HagerHigham` | `stx.methods.HagerHigham` |
| `stx.Hutchinson` | `stx.methods.Hutchinson` |
| `stx.HutchPP` | `stx.methods.HutchPP` |
| `stx.IterativeRefinement` | `stx.methods.IterativeRefinement` |
| `stx.Lanczos` | `stx.methods.Lanczos` |
| `stx.LanczosFunction` | `stx.methods.LanczosFunction` |
| `stx.LOBPCG` | `stx.methods.LOBPCG` |
| `stx.LSMR` | `stx.methods.LSMR` |
| `stx.Method` | `stx.methods.Method` |
| `stx.MINRES` | `stx.methods.MINRES` |
| `stx.QRCholesky` | `stx.methods.QRCholesky` |
| `stx.RandomizedSVD` | `stx.methods.RandomizedSVD` |
| `stx.RationalKrylov` | `stx.methods.RationalKrylov` |
| `stx.SLQ` | `stx.methods.SLQ` |
| `stx.TaylorExp` | `stx.methods.TaylorExp` |
| `stx.XDiag` | `stx.methods.XDiag` |
| `stx.XTrace` | `stx.methods.XTrace` |

### [Properties](../reference/properties.md) (10)

| Through v0.5 | From v0.6 |
|---|---|
| `stx.diagonally_dominant` | `stx.properties.diagonally_dominant` |
| `stx.full_column_rank` | `stx.properties.full_column_rank` |
| `stx.full_row_rank` | `stx.properties.full_row_rank` |
| `stx.isometric` | `stx.properties.isometric` |
| `stx.normal` | `stx.properties.normal` |
| `stx.positive_diagonal` | `stx.properties.positive_diagonal` |
| `stx.Property` | `stx.properties.Property` |
| `stx.skew_hermitian` | `stx.properties.skew_hermitian` |
| `stx.symplectic` | `stx.properties.symplectic` |
| `stx.unitary` | `stx.properties.unitary` |

### [Structured operators](../reference/operators.md) (16)

| Through v0.5 | From v0.6 |
|---|---|
| `stx.cyclic_shift` | `stx.structures.cyclic_shift` |
| `stx.dct` | `stx.structures.dct` |
| `stx.dft` | `stx.structures.dft` |
| `stx.dst` | `stx.structures.dst` |
| `stx.finite_difference` | `stx.structures.finite_difference` |
| `stx.hankel` | `stx.structures.hankel` |
| `stx.identity_like` | `stx.structures.identity_like` |
| `stx.mapped_direct_sum` | `stx.structures.mapped_direct_sum` |
| `stx.multi_dot` | `stx.structures.multi_dot` |
| `stx.prefix_sum` | `stx.structures.prefix_sum` |
| `stx.reflective_tridiagonal` | `stx.structures.reflective_tridiagonal` |
| `stx.reversal` | `stx.structures.reversal` |
| `stx.symplectic_form` | `stx.structures.symplectic_form` |
| `stx.tridiagonal_toeplitz` | `stx.structures.tridiagonal_toeplitz` |
| `stx.wavelet` | `stx.structures.wavelet` |
| `stx.zero_padding` | `stx.structures.zero_padding` |

### [Planning and execution](../reference/planning.md) (7)

| Through v0.5 | From v0.6 |
|---|---|
| `stx.calibrate_hardware` | `stx.api.calibrate_hardware` |
| `stx.default_codecs` | `stx.api.default_codecs` |
| `stx.default_library` | `stx.api.default_library` |
| `stx.default_rules` | `stx.api.default_rules` |
| `stx.Query` | `stx.api.Query` |
| `stx.record_plans` | `stx.api.record_plans` |
| `stx.suggest_structure` | `stx.api.suggest_structure` |

### [Rules](../reference/planning.md) (3)

| Through v0.5 | From v0.6 |
|---|---|
| `stx.Library` | `stx.rules.Library` |
| `stx.Provider` | `stx.rules.Provider` |
| `stx.Rules` | `stx.rules.Rules` |
