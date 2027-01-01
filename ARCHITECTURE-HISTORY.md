# Architecture history

These notes record decisions and migrations of earlier releases. They are not normative.
The contracts in force are in [ARCHITECTURE.md](ARCHITECTURE.md) and
[lean/ARCHITECTURE.md](lean/ARCHITECTURE.md).

## v0.3.3: approval of the extension contracts

The maintainer approved the selection, persistence and transform contracts
at `a2186a8` on 2026-12-12. See [#14](https://github.com/nkiyohara/structax/issues/14).

## v0.3.3: scope of the five examples

`structax.api.experimental.rules` adds the three experimental query and
method examples. `log_pdet` has moved to the default library, and is public
as `stx.linalg.log_pdet`. The chain family is independent. These examples exercise
interfaces for the five open feature issues.

| Example | Verified contract | Remaining scope |
|---|---|---|
| #5 | `log_pdet(B, rank=r)` describes B Bᴴ and is available as `stx.linalg.log_pdet` with default rules. One thin SVD serves the pseudoinverse and the support projector too. The fixed-rank variation allows repeated positive singular values. `Gaussian.from_low_rank` uses it for densities, conditioning and divergences on an affine support. | Second derivatives, and distances between laws on different supports |
| #16 | The lazy Hermitian projector selects every eigenvalue in [lo, hi), including complete multiplicities. Its rank is the dimension of the selected subspace. | `stx.linalg.spectral_projector` adds rank selection, gap checks and first derivatives. Second derivatives remain. |
| #7 | Real dense SPD refinement retains one Cholesky factor. Corrections use at least the requested residual precision and preserve the query output dtype. | General solver policy and precision reports |
| #12 | `exp_action` returns unweighted exp(t A)b for each time in input order. Compatible requests share one priced Lanczos basis and projected eigensystem. Each time has its own status. A nonzero time requires a resolved invariant subspace. | General approximation bounds, φ-functions and non-Hermitian actions |
| #19 | A triangle supplies signed incidence data with an exact zero boundary composition and adjoint actions. | Weighted complexes, Hodge projectors and proofs |

Continue the independently scheduled work on higher derivatives (#4), precision
and execution targets (#7), mapping (#10), numerical evidence (#31) and domain
isolation (#41). The ordinary objective is forward.

## v0.4.0: migration

- Replace imports of the former internal registry and rule bundles with
  `structax.api.default_rules`. Rebuild executable plans made against an older
  implementation.
- Write `Gaussian.from_low_rank(B, mean=mu, rank=r)`. The factor comes first and
  the mean is a keyword. v0.4.0 took `(mean, factor)`. Both can be 2-D arrays of
  matching height, so a second positional argument raises `TypeError` and is
  never reinterpreted. `log_prob` of such a law is now the density on its
  affine support, where it raised `ValueError` before.
- Regenerate older saved plans from the original queries. Plan schema 3
  records objective, source paths, effective slots and prices. Operators
  keep schema 2. Sparse ordering uses the provider's qualified name.
  Tensor networks must explicitly record their scalar storage.

## v0.4.0: verification baseline and follow-up

At the baseline each Woodbury pair passed its dedicated check
for both outputs. The generic exporter emitted zero complete certificates for
each pair and the selector did not support the query. The selector now supports
both pairs under `require="exact"`.

Track shared factorization contracts and block elimination in
[#50](https://github.com/nkiyohara/structax/issues/50), Woodbury selection in
[#51](https://github.com/nkiyohara/structax/issues/51), Kronecker pencils in
[#52](https://github.com/nkiyohara/structax/issues/52) and mixed tensor plans in
[#53](https://github.com/nkiyohara/structax/issues/53) after v0.4.0.
