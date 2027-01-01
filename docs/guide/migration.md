# Migration

Each page covers the upgrade from the previous minor release. To skip a release, apply
the pages in order, oldest first.

| Upgrade | What to do |
|---|---|
| [v0.7.0 to v0.8.0](migration/v0.8.0.md) | Replace `lean.prove` with `lean.check` or `lean.plan`. Restart streams saved with `max_observations=`. |
| [v0.6.0 to v0.7.0](migration/v0.7.0.md) | Raise `Limits.max_dense_entries` where a plan is now refused, and rebuild saved plans. |
| [v0.5.0 to v0.6.0](migration/v0.6.0.md) | Rename 138 root names with the [migration table](migration/v0.6.0.md#migration-table), and update option names. |

Rebuild saved plans from their original queries at every upgrade. To see the installed
version, run `python -c "import structax; print(structax.__version__)"`.

## Public API before 1.0

Structax has withdrawn the v0.6.0 commitment to freeze the public API through
v1.0. Before 1.0, reviewed releases may change root exports, public namespace
`__all__` lists and function or constructor signatures to improve consistency,
correctness or usability.

Every public API change requires migration notes on the page of its release, a compatibility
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
