# Linear algebra

Use `stx.linalg` for specialized operators and queries. For example,
`stx.linalg.sqrtm(A)` builds a lazy operator, while `stx.linalg.sqrt_factor(A)`
asks for a factor that reconstructs the matrix when multiplied by its adjoint.
Pass the query to `stx.compute` to obtain the array.

::: structax.linalg
    options:
      show_root_heading: false
      show_root_toc_entry: false
      heading_level: 3
      members: false

## Functions and queries

Each name links to the signature and numerical assumptions on its topic page.

| Task | Names in `stx.linalg` |
|---|---|
| Project onto subspaces | [`null_space`](operators.md#structax.linalg.null_space), [`orth_complement`](operators.md#structax.linalg.orth_complement), [`polar`](operators.md#structax.linalg.polar) |
| Build a matrix function | [`logm`](functions.md#structax.linalg.logm), [`sqrtm`](functions.md#structax.linalg.sqrtm), [`inv_sqrtm`](functions.md#structax.linalg.inv_sqrtm), [`fractional_matrix_power`](functions.md#structax.linalg.fractional_matrix_power), [`sinm`](functions.md#structax.linalg.sinm), [`cosm`](functions.md#structax.linalg.cosm), [`sinhm`](functions.md#structax.linalg.sinhm), [`coshm`](functions.md#structax.linalg.coshm), [`tanhm`](functions.md#structax.linalg.tanhm), [`matrix_function`](functions.md#structax.linalg.matrix_function), [`singular_value_function`](functions.md#structax.linalg.singular_value_function), [`spectral_projector`](functions.md#structax.linalg.spectral_projector) |
| Solve with extra conditions | [`compatible_solve`](queries.md#structax.linalg.compatible_solve), [`constrained_solve`](queries.md#structax.linalg.constrained_solve), [`shifted_solves`](queries.md#structax.linalg.shifted_solves) |
| Inspect a matrix | [`dense_entries`](queries.md#structax.linalg.dense_entries), [`entries`](queries.md#structax.linalg.entries), [`cond`](queries.md#structax.linalg.cond), [`rcond`](queries.md#structax.linalg.rcond), [`log_pdet`](queries.md#structax.linalg.log_pdet), [`restricted_logdet`](queries.md#structax.linalg.restricted_logdet), [`det_polynomial`](queries.md#structax.linalg.det_polynomial), [`inertia`](queries.md#structax.linalg.inertia) |
| Compute a factor or spectrum | [`sqrt_factor`](queries.md#structax.linalg.sqrt_factor), [`generalized_schur`](queries.md#structax.linalg.generalized_schur), [`generalized_eigvals`](queries.md#structax.linalg.generalized_eigvals), [`generalized_eigenpairs`](queries.md#structax.linalg.generalized_eigenpairs), [`principal_angles`](queries.md#structax.linalg.principal_angles), [`krylov_projection`](queries.md#structax.linalg.krylov_projection) |
| Apply a function | [`phi_actions`](functions.md#structax.linalg.phi_actions), [`phi_sum`](functions.md#structax.linalg.phi_sum), [`chebyshev_action`](functions.md#structax.linalg.chebyshev_action), [`chebyshev_actions`](functions.md#structax.linalg.chebyshev_actions), [`rational_action`](functions.md#structax.linalg.rational_action), [`rational_residuals`](functions.md#structax.linalg.rational_residuals), [`PartialFraction`](functions.md#structax.linalg.PartialFraction) |
