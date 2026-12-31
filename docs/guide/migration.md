# Migrating to Structax v0.7.0

## Numerical certification

Keep the query and the `Result` from `stx.results(query)` and pass both to
[`stx.certify`](../reference/certification.md) for a numerical error bound.
This function and the new types `stx.Certification` and
`stx.CertificationLevel` bring the root export count from 86 to 89.
Existing plan checks and the arithmetic types exported by
`stx.interop.lean` remain available. For independent arithmetic, import
`Budget`, `Dyadic` and `Enclosure` directly from `structax.certification`.

The default check still uses exact dyadic arithmetic. Pass `mode="rump"`
for vectorized bounds or `mode="eft"` to compensate cancellation.
Storage in `float16` or `bfloat16` gives a `DIAGNOSTIC` report in every
mode. Only `rump` and `eft` also downgrade for an unverified backend
profile. On JAX, Structax checks both inline `XLA_FLAGS` and XLA's effective
options. A flag file that enables CPU fast math gives a `DIAGNOSTIC` report
even if you clear `XLA_FLAGS` after initialization. A file that leaves fast
math disabled still permits bounds. Read `report.explain()` for the reason. Use
`require="bound"` to raise `ValueError` unless all columns have bounds.

## Streaming state-space inference

Existing calls to `model.filter(y)` are unchanged. To consume observations
incrementally, start with `state = model.online()` and assign
`state = state.step(row)` for each row. Use `model.online(length=T)` when
only transition-side arrays vary over time. Import `OnlineFilter` from
`structax.state_space` for type annotations. See
[Filtering one observation at a time](state-space-and-control.md#filtering-one-observation-at-a-time).

## Removing Gaussian observations

Use `state = prior.online(max_observations=K)` to retain up to `K` observation
rows in [reusable slots](../reference/distributions.md#reusable-observation-slots).
Choose a positive integer `K` and allow at least $K^2$ dense entries in
`Limits.max_dense_entries` for the Woodbury system. Each call to `condition`
fills the lowest free slots. Inspect `state.active` and `state.count`, then
use `state = state.remove(index)` to free one or more occupied slots.
Other slots keep their zero-based indices. The default `prior.online()`
keeps its existing layout and raises `ValueError` on removal.

Exceeding capacity or removing a duplicate, empty or out-of-range slot sets
`Status.VIOLATED` for the whole operation. A posterior variance lost to
cancellation gives `Status.UNRESOLVED`. Use `stx.recover(candidate, state)`
to keep the previous state if an update fails.

## PyTorch full-graph capture

You can now use `torch.compile(fullgraph=True)` for `OnlineGaussian` updates,
`LinearGaussianStateSpace.filter` and `OnlineFilter.step`. A compiled step can
return the updated `OnlineFilter` directly or use `stx.recover(state.step(row), state)`.
Pass that state into the next call. An unchanged input model retains its identity.

## Rule eligibility

A `reduction` that extracts a diagonal by applying an operator to basis vectors
should declare `columnwise_diagonal=True`. Automatic preconditioner factories
with setup queries exclude these rules from the combined setup and inverse
trial. This applies to every such factory, including custom factories. Ordinary
diagonal queries and other column loops still follow `Limits.max_column_loops`.

Declare `spectral_inertia=True` on reductions and factorizations that use
computed eigenvalues to supply inertia. Minimum certificates then check
eigenvalue resolution before counting signs. Both flags default to false.
Rule names no longer determine either policy. Rebuild saved plans after
changing the declarations.

## Rule guarantees and offline proof coverage

`fusion`, `pullback`, `tangent` and `variation` now accept the optional keyword
`guarantee=`. Declare `"numerical"` or `"stochastic"` when a rule takes its
algorithm from query fields. By default, concrete approximate methods and
approximate producers supply that classification. The base class `Method`
forwards a choice to a subquery and no longer implies an approximation on
its own. Review custom forwarding reductions that perform an iteration themselves.
Rebuild saved plans after changing rule declarations.

For offline Lean audits, inspect `Obligation.role` and `Obligation.upstream`.
`Proof.coverage.delegations` lists references that require another obligation.
Count these separately from `algebraic` and `definitional` references.
New differential citations need a reviewed theorem domain for their query.
For an out-of-tree citation without one, `lean.prove` reports an audit gap
for the affected output and derivative mode.

## Dense formation limits

The planner now enforces `Limits.max_dense_entries` across coordinate-based and
basis-assembled SSA constructions, including outlined subprograms and mapped or
scanned bodies. Plans that implicitly formed dense matrices larger than
`max_dense_entries` are now refused with a `PlanningError` instead of running.
Raise `max_dense_entries` when dense assembly is intended, or select a structured
or iterative method that stays within the budget.

Low-rank updates planned under `Limits(stability="unsquared")` now also enforce
`Limits.max_dense_entries` on the `r x r` triangular QR root of the capacitance
system across all panel widths, matching default-stability factorizations. Plans
with `max_dense_entries` below `r**2` are refused with a `PlanningError` instead
of bypassing the cap for wider panels; raise `max_dense_entries` to at least
`r**2` or use an iterative method.

## Portable kernel captures

Portable kernel fingerprints now include captured closure cells, function
defaults, `functools.partial` arguments and captured NumPy arrays across both
kernel bodies and metadata callbacks. Saved plans must be rebuilt when any of
those captured values change, and mutating a captured closure, default or array
after binding invalidates eager and compiled execution. Move mutable state to
explicit inputs, pass immutable literals through `config=`, or declare
`portable=False` for live-only kernels.

## Bordered Cholesky updates and shared-pattern sparse factor closures

Use `stx.factor_updates.append_cholesky(factor, b, d)` to extend a retained lower
Cholesky factor by one or more rows and columns in O(n²k + k³) without refactoring
the leading block, and `stx.factor_updates.delete_cholesky(factor, indices)` to
remove one or more rows and columns via a positive-definite rank-k update on the
trailing block.

For sequences of sparse systems sharing a fixed sparsity pattern, build an
immutable closure with `stx.sparsity.sparse_factor_closure(template)` and call
`closure.factor(matrix_or_values)` for each set of values. Symbolic ordering and
elimination-tree analysis run once per closure, while numerical values are never
reused across calls. Pattern or ordering mismatches raise `ValueError`; use
`closure.with_ordering(ordering)` to construct a closure for a different ordering.

## Online Gaussian density checks

`OnlineGaussian.log_prob` now probes the reconstructed dense covariance against
the stored root along four directions in O(n²) work and returns `UNRESOLVED`
with NaN derivatives when rounding has lost a probed sharp direction (or
`VIOLATED` if the reconstructed covariance is no longer positive definite).
This catches generic lost sharp directions, but `OK` is not a full certificate:
a sharp direction nearly orthogonal to all four probe starting vectors, or
several nearly lost directions at once, can still be missed. The online state
itself stays `OK` so updates can continue; use float64 for longer or sharper
streams.

# Migrating to Structax v0.6.0

Structax v0.5.0 exported 218 names at the root. Adding `stx.recover` brought
the count to 219. Moving 138 names, adding four namespaces and adding
`stx.stop_gradient` brings the v0.6.0 root to 86 names, including 19 namespaces.
Accessing a former root name raises `AttributeError`.

With `import structax as stx`, change `stx.CG()` to `stx.methods.CG()`.
For a direct import, change `from structax import CG` to
`from structax.methods import CG`. Pass tuning arguments by keyword.

In PyTorch, `stx.linear`, `stx.jacobian` and `stx.hessian` now raise `ValueError`
if the result depends on a closed-over tensor whose gradient is recorded. Earlier versions
dropped that gradient silently. See
[Freezing part of a model](derivatives.md#freezing-part-of-a-model).

## Execution and extension options

| Earlier spelling | v0.6.0 |
|---|---|
| `checks="full"` or `checks="fast"` | `verify_residuals=True` (default) or `False`. Only Python and NumPy booleans are accepted. Lean always requires full verification. |
| `fn.checks`, `fn.with_checks("fast")` | `fn.verify_residuals`, `fn.with_options(verify_residuals=False)`. Omitted options inherit from the original builder. |
| `plan.program(checks="full")`, `plan.diagram(checks="full")` | Pass `show_checks=True`. The default `False` gives the summary. |
| `compiled.explain()` and forwarded inspection attributes | Inspect `compiled.plan`, for example `compiled.plan.explain()`. |
| `tune=True`, `tune_candidates=`, `tune_repeats=` | `tune=stx.api.Tuning(candidates=5, repeats=5)`. Leave `tune=None` for static planning or a persistent cache. |
| `Library.compose`, `select`, `api.default_library`, `api.default_codecs` | `stx.rules.Rules.compose`, `stx.api.default_rules`, `stx.api.default_rules.codecs`. The experimental collection is `structax.api.experimental.rules`. |
| `library=` or `codecs=` | Pass `rules=` to execution, planning and loading. Add codecs through a `Provider`. `save_plan(plan, path)` takes its selection from `plan.rules`. |
| `theorem=`, `Rule.theorem`, `Rule.category` | `proof=`, `Rule.proof`, `Rule.kind`. Use `stx.rules.pullback` and kind `"pullback"` in place of `derivative`. |
| Distribution factory `working_dtype=` | Pass `limits=stx.Limits(working_dtype="float64")`. All `Limits` arguments are keyword-only. |
| `curvature.kfac(..., properties=props)` | `stx.assume(stx.curvature.kfac(...), *props)` |

Put properties immediately after required data. Pass `diagonal=` and `off_diagonal=`
to `tridiagonal_toeplitz` and `reflective_tridiagonal`, `upper=` to `block_tridiagonal`,
`boundary_columns=` and `boundary_block=` to `bordered_block_banded`, `transitions=`
to `semiseparable`, `right=` to `tiled_kernel` and `signature=` to `TensorNetwork.from_array`.
For `hss`, pass `v_bases=`, `b_generators=`, `r_transfers=` and `w_transfers=` by keyword.

The default `errors="nan"` masks failed floating and complex answers. Successful
integer and boolean answers pass through, and failed ones raise `NumericalError`.
`errors="warn"` adds a warning for concrete failures. Use `errors="raise"` to
raise for any failure. On methods of objects that store this policy, `None`
inherits the object's setting.

`limits=None` selects the function's usual budget. Ordinary plans use `Limits()`,
`to_dense` allows one million formed entries, and the algebraic Riccati solvers
allow zero dense entries in their constituent plans by default. `factor` retains
forms without a right-hand side. Set `verify_residuals` on the subsequent solve.

## Public API before 1.0

Structax has withdrawn the v0.6.0 commitment to freeze the public API through
v1.0. Before 1.0, reviewed releases may change root exports, public namespace
`__all__` lists and function or constructor signatures to improve consistency,
correctness or usability.

Every public API change requires migration notes in this guide, a compatibility
assessment, regression tests and an update to the current release's API
inventory in `tests/architecture/test_public_api.py`.

The following numerical contracts remain in force. Changing any of them
requires a separate design and review.

- The integer codes, meanings and masking behavior of `Status`, including
  per-column failure isolation.
- The semantics of `stx.recover`. A single checked record can recover individual
  columns. A composite carry accepts a batch lane only if every stored check in
  that lane succeeds. The fallback must match the candidate's structure,
  metadata, shapes, dtypes, backends and devices.
- The `PyTreeDef` of an `OnlineGaussian` stays invariant for its lifetime after
  initialization, including across updates.
- Plans must respect formation limits, including `Limits.max_dense_entries`.

Plan selection, cost estimates, `explain()` wording, saved plan formats and
the internal leaf layout of `OnlineGaussian` may change between releases.
Rebuild saved plans from their queries when upgrading. The experimental APIs
in `stx.interop.lean` and `stx.api.experimental` and the `__all__` lists of
extension modules such as `structax.operators`, `structax.queries` and
`structax.functions` carry no compatibility guarantee.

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
| `stx.phi_action` | `stx.linalg.phi_sum` or `stx.linalg.phi_actions` |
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
| `stx.default_codecs` | `stx.api.default_rules.codecs` |
| `stx.default_library` | `stx.api.default_rules` |
| `stx.default_rules` | `stx.api.default_rules` |
| `stx.Query` | `stx.api.Query` |
| `stx.record_plans` | `stx.api.record_plans` |
| `stx.suggest_structure` | `stx.api.suggest_structure` |

### [Rules](../reference/planning.md) (3)

| Through v0.5 | From v0.6 |
|---|---|
| `stx.Library` | `stx.rules.Rules` |
| `stx.Provider` | `stx.rules.Provider` |
| `stx.Rules` | `stx.rules.Rules` |


## Domain and method changes

| Previous spelling | Use in v0.6.0 |
|---|---|
| `eigvals` or `eigenpairs` with `homogeneous=True` | `stx.linalg.generalized_eigvals(a, b)` or `generalized_eigenpairs(a, b)`. Keep `metric=` for positive definite metrics. Pass both operands to `generalized_schur(a, b)`. |
| Builders in `stx.state_space` | Import `semiseparable`, `semiseparable_triangular`, `causal_state_space`, `block_causal_state_space`, `lti_state_space`, `diagonal_low_rank_transitions`, `compact_wy_transitions` and `householder_transitions` from `stx.structures`. |
| Positional distribution parameters or `StudentT(...)` | Pass `mean=`, `linear=` or `loc=` to a factory. Use `StudentT.from_scale` or `from_inverse_scale`. |
| `Gaussian.status`, online `H=` | Inspect `g.mean.results().status`. Online states store `status` and expose `ok`. Use `observation=` in `condition` and `predict`. |
| Batched bridge draw by default | Use `num_samples=1` for a leading axis. The default returns one unbatched draw with a key. Smoothing and likelihood accept `parallel=True`. Both discretization steps expose `.results`. |
| `block_bidiagonal(upper=True)`, `cp_unfold(mode=i)` | Use `lower=False` and `row_modes=i` for either unfolding. Tensor `ones_like` and `zeros_like` accept `dtype=`. |
| `phi_action` | `phi_sum(a, *rhs)` or `phi_actions(a, b, order=k, times=ts, method=ArnoldiFunction(num_steps=m))`. For shared `shifted_solves` pass `CG(preconditioner=None)`. Omission selects ordinary solves. |
| `downdate_cholesky`, `sign=` | `update_cholesky(factor, u, weights=-1)`. Signed weights can also be a vector. Use `u`, `v` for QR and `factor`, `update` for generic updates. |
| `Operator.promises`, `TensorNetwork.adjoint()`, `structural_key`, `softmax_fisher` | `.properties`, `.H`, `.topology_key`, `softmax_jacobian` |
| `CyclicReduction`, `GraphProbing`, `Nystrom`, `PivotedCholesky`, `BFGS`, `LBFGS` | Use `stx.methods` for all six. `Nystrom(key=...)` still supplies its own sketch key. |
| Krylov `steps`, Arnoldi `subspace_dim`, Lanczos `max_iterations` | Set `num_steps=` on the method, including for `krylov_projection`. Pass tuning options by keyword, e.g. `SLQ(8, num_steps=30)`. Arnoldi uses `num_cycles` instead of `num_restarts`. ArnoldiFunction is unrestarted. GMRES uses `restart`. |
| `derivative_rtol` and quasi-Newton `inner_method` | Pass `derivative_method=stx.methods.CG(rtol=...)` to the solver. |
| Duplicate Lyapunov settings | Supply each of `rtol` and `max_iterations` only once across `solve_lyapunov_factor` and `methods.ADI`. The default is 100 steps when both omit the count. Gramian solves require zero `atol`. |
| `chan_preconditioner`, `strang_preconditioner`, `bccb_preconditioner` | `stx.preconditioning.circulant_preconditioner(a, kind="chan")` or `kind="strang"` for Toeplitz and grid inputs |
| Hierarchical compression `op=` | `hodlr_compress(a, rank, splits=..., key=...)` and likewise for HSS. Both randomized SVD APIs default to eight extra columns and two power iterations. |
| LQR `x0`, fixed point `damping`, EKFAC `scale`, inverse BFGS `scale`, embedding `order` | Use `initial_state`, `relaxation`, `eigenvalues`, `inverse_scale` and `size`, respectively. |
| SciPy `asarray=`, implicit JAX loading, positional Lean roots | Use `backend=` for SciPy and `load_operator` or omit for the ambient backend. Equinox and Torch `linear(module, in_example, *args)` bind extra arguments to the module. Use `lean_root=` throughout Lean interop. |
