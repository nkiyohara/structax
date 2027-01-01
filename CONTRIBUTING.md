# Contributing to Structax

Thank you for your interest in Structax. Bug reports, examples, new rules, new operators
and corrections to the documentation are all welcome. If you are planning something
large, open an issue first so we can agree on the shape of it before you write the code.

Structax is a general-purpose library. Examples, tests and benchmarks use generic
matrices with synthetic data, and application-specific code, data and paths stay out of
the repository.

## Setting up

Structax uses [uv](https://docs.astral.sh/uv/). Run the development checks after cloning.
uv creates the environment on the first run.

```sh
git clone https://github.com/nkiyohara/structax
cd structax
uv run --inexact python scripts/run_tests.py smoke
```

| What | Command |
|---|---|
| The default suite, with a smoke run of the fuzzer | `uv run pytest` |
| Lint and formatting | `uvx ruff check .` and `uvx ruff format --check .` |
| PyTorch | `uv pip install 'torch>=2.15' --index https://download.pytorch.org/whl/cpu`, then `uv run --no-sync pytest -m 'torch and not slow'` |
| Flax | `uv run --extra flax pytest tests/backends/test_flax_interop.py` |
| Every code block of the README and the site | see [Documentation](#documentation) |
| The extra fuzzer seeds and benchmark checks | `uv run pytest -m slow` |
| More fuzzer seeds | `STRUCTAX_FUZZ=1000 uv run pytest -m "" tests/rules/test_fuzz.py` |
| Timings against dense JAX | `uv run python -m benchmarks.run` |
| Lean | see [Lean proofs](#lean-proofs) |

## Edit and test loop

For a short edit cycle, run the smoke command above and the affected modules
or node IDs, for example `uv run --inexact pytest -qx tests/core/test_factor.py`.
The smoke tests exercise operator laws, error handling, reuse, JIT and gradients,
extension contracts and an exhaustive planner comparison. Keep the complete
checks for integration.

Set `OPENBLAS_NUM_THREADS=1`, `OMP_NUM_THREADS=1` and `MKL_NUM_THREADS=1`
to avoid nested CPU thread pools. Worker cleanup retains reusable plans and JAX executables
while resident memory stays below 2 GiB, then clears the caches at module boundaries
(or after an individual test when a large module crosses the budget on Linux).
Workers share an ephemeral compilation cache, created empty for each pytest session
and removed at its end. The dedicated docs job runs all examples with `-m ""`.

The [CI and test runbook](#appendix-ci-and-test-runbook) describes the named test
groups, the shards and the checks that CI runs.

## How Structax is built

The [how it works](https://nkiyohara.github.io/structax/latest/concepts/how-it-works/)
page explains the design for users. This is the map of the code, under `src/structax/`.

| Part | Where | What it is |
|---|---|---|
| Operators | `operators/` | Expressions for linear maps: the only vocabulary for matrices. A factorization returns an operator. Operators are kept in a normal form of simplifications that always apply. |
| Queries | `queries.py` | Quantities of an operator: `inv(K) @ b`, `log det K`, `diag(inv(K))`. |
| Properties | `properties.py` | The user's promises, such as `positive_definite`. |
| Tensor networks | `algebra/` | Typed tensor spaces, `einsum` and the NumPy-style builders, as canonical contractions of stored arrays, with their forward and reverse derivatives. |
| Rules | `rules/`, `generic/`, `families/` and `functions/` | Rules declare identities and numerical methods. Each family provides its own operators, rules, kernels and codecs. `structures.py` lists the public builders. |
| Programs | `ir/` | A rule body runs once on symbolic values, and what it does is recorded as a list of kernel instructions. Running, costing, explaining and proving a plan all read the program. |
| Kernels | `kernels/`, `backends/` | The numerical instructions, and their implementations for JAX, NumPy and PyTorch. |
| E-graph | `egraph/` | Classes of equal operators: every form a rewrite or an equivalence produces joins the class of the original, so a query on one representation can be answered through another. |
| Planner | `planner/` | Builds the graph of goals and of the rules that could meet them, then chooses one rule per goal for the plan as a whole, so shared work is counted once. It reads structure only. |
| Front end | `api/`, `serialization/`, `structure_suggestion.py` | `plan`, `compute`, `results`, `explain`, `cost`, `diagram`, `factor`, `record_plans`, `suggest_structure`, saving and loading. |
| Domains | `distributions/`, `state_space.py`, `riccati.py`, `scaling.py`, `curvature.py`, `implicit/`, `interop/` | Built on the public API, and imported on first use. |

Each layer imports only from the layers below it. The core never imports a domain
package, and rules never import the planner. `tests/architecture/test_layers.py`
checks this.

## The contracts

Every change keeps the seven
[contracts](https://nkiyohara.github.io/structax/latest/concepts/contracts/): the same
problem, promises, results, resources, derivatives, explanations and determinism. In
short, Structax never changes the problem it was given, never depends on array values
when it plans, never forms a matrix beyond the limits, and never returns `OK` for a
direct solve without checking its residual against the operator as written, unless you
pass `verify_residuals=False`, which drops that residual check while the kernels' own
checks remain. If a change seems to need an exception, open an issue first.

## Test layout

Tests follow the library domains: `core`, `algebra`, `egraph`, `planner`, `rules`,
`structures`, `functions`, `distributions`, `domains` and `backends`. Repository contracts, documentation and Lean
checks live in `architecture`. Shared builders, fixtures and independent references
live in `tests/support`; import these with `from support.<topic> import ...`.
Test modules use `test_<topic>.py`, never release or ticket identifiers, and do not
import other test modules. Pytest uses importlib mode and adds `tests` to its path.

The default suite keeps representative numerical, backend and derivative cases.
Full column fuzzers, large size checks, complete application examples and additional Cartesian combinations carry
`slow` markers; the scheduled Nightly stress tests workflow runs them daily and can
also be dispatched manually. Preserve the original cases when adding a smaller
representative, and check both collections with `uv run pytest --collect-only -q -m ""`.

## Adding a rule

A rule states one fact. Prefer the smallest general statement: `(A B)⁻¹ = B⁻¹ A⁻¹` is
a rule, "solve a product of a Cholesky factor and a diagonal" is not. A rule that only
fits one whole expression usually means that a smaller rule is missing.
[Extending Structax](https://nkiyohara.github.io/structax/latest/guide/extending/) shows
how to write one.

- Declare in `when` every property the rule assumes, and confirm with `verify_promise`
  what the rule's own work checks for free.
- Do numerical work only through `structax.kernels`, and never branch on array values.
  The body runs once, when the plan is built.
- A rule never looks through wrappers. Weights sit on the terms of a sum, orientation on
  the leaves, and promises on the operator; the normal form keeps them there.
- A simplification that always applies belongs to the normal form in `operators/`. A
  rewrite is for a choice, and must make progress so that rewriting ends.
- When a rule can apply to one of several parts, such as which term of a sum is the
  update, declare `choices`. Each choice is costed like any other candidate, and
  `explain` names the part it took.
- Give an algebraic rule a `proof` (a Lean theorem name) and, for a published method, a
  `reference` in the form "Author, *Title*, venue year", with a DOI or arXiv link.
- The first paragraph of the rule's docstring is its statement: `explain` prints it,
  and the rules page lists its first sentence. State the fact, not the code.
- Test it against a dense computation built with NumPy alone, and add its structure to
  `tests/support/structures.py` if the fuzzer should combine it with others.

After adding or renaming a rule, or changing the first sentence of its docstring,
regenerate the rules page with
`PYTHONPATH=tests uv run python tests/architecture/test_docs.py`. Update the rule and
theorem counts on the Lean proofs page (`docs/concepts/lean-proofs.md`) if they change;
`tests/architecture/test_readme.py` checks them.

## Adding an operator

Keep the operator class and its rules together under `families/<name>/`.
For example, see `families/tensor_train/tensor_trains.py`. Declare direct
prerequisites in `families/families.toml`. Give it a builder in the public API,
an entry on the matching page of the API
reference under `docs/reference/`, and an example if it is the reason someone would use
Structax. Every name in `stx.__all__` must appear in the reference;
`tests/architecture/test_readme.py` checks this.
Applying it, forming it and its adjoint come first; solves, determinants and
derivatives come as rules on top. Build in thin slices: prove the new mechanism end to
end on one case, with its tests green, before adding rules on top of it.

## Lean proofs

The [rule inventory](docs/concepts/rules-and-theorems.md) distinguishes
theorem references from numerical proposals. `interop.lean.prove(plan)`
uses the packaged index to emit source and identify gaps. Compile the
source separately to check it. To inspect changed Lean sources directly, pass
`lean_root=Path("lean")`. After editing the library, regenerate the index and
check the source a plan emits.

```sh
cd lean
lake exe cache get
cd ..
uv run --inexact python scripts/theorem_index.py
uv run --inexact pytest -m "" tests/architecture/test_lean.py
```

Commit the regenerated index. CI repeats the build with `--check` and compares
the source digest, toolchain, Mathlib revision, and public theorem declarations.
It also runs `python3 scripts/check_distribution.py dist` after `uv build` in
a clean checkout. This checks both archives and runs a proof example using
only the installed wheel and its dependencies.

The library stays free of `sorry`, `admit` and new axioms. The
[Lean proofs](https://nkiyohara.github.io/structax/latest/concepts/lean-proofs/) page
explains what the theorems state.

For [release verification](ARCHITECTURE.md#verification-requirements),
retain the inputs, conclusions and failure cases of the fixed workloads.
Write reference statements from the original queries independently of the
translator. Review changes to the comparator, premises, toolchain and
allowed axioms. Record the evidence for each public output and path using
the [verification table](docs/concepts/lean-proofs.md#verification-paths).
Include the reason for any gap. Only claim the derivative or error bound
that was checked. CI and publication require successful JUnit results for
each mandatory Lean case, including controls with a broken or absent checker.

## Documentation

The site is built with [Zensical](https://zensical.org) from `docs/`, with the
navigation in `zensical.toml`; every page under `docs/` must be in the navigation.
Every Python block in the README and the site runs as a test, and a `text` block right
after it is the output it must print. Paste real output, never a hand-written one. A
`mermaid` block renders a diagram: paste the output of `plan.diagram().to_mermaid()`
into one.

```sh
uv run --group docs zensical build      # the site, into site/
uv run --extra lineax --extra equinox --extra flax pytest -m "" tests/architecture/test_docs.py tests/architecture/test_readme.py
```

A block that needs PyTorch, Flax, Equinox, Lineax, Optax or SciPy is skipped when the
library is missing. Set `STRUCTAX_DOCS_REQUIRE=all` to make a skip fail, as CI does.

Published documentation is assembled by `scripts/version_docs.py`. Main builds update
`/dev/`; stable `vX.Y.Z` tags update `/X.Y/`. The newest minor release also updates
`/latest/`, and the site root redirects there. The header reads `versions.json` to
switch versions, preserving the current page when it exists in the destination.
The workflow restores `gh-pages` before replacing a version, preserving prior releases.
Use the Docs workflow's `workflow_dispatch` with `ref=v0.1.0` and optional
`version=0.1` to backfill a tag. Backfilling an older release does not downgrade latest;
an older patch cannot overwrite a newer patch in the same minor directory.

`docs/llms.txt` is the plain-text summary for coding agents. Its links and its version
label name the development documentation. After the build, `scripts/llms_txt.py` pins them
to the version being published and checks the size and every link and anchor against
`site/`. The newest release that has the file also supplies `/llms.txt` at the site root.
Until there is one, main builds supply it.

```sh
uv run python scripts/llms_txt.py --source docs/llms.txt --site site --version dev
```

Conventions for pages:

- **Tabs.** Show the same example for several libraries with content tabs, labelled from
  this list and in this order: `JAX`, `Flax NNX`, `Flax Linen`, `Equinox`, `PyTorch`,
  `NumPy / SciPy`, `Lineax`. Every tab is run, and its test name ends in the tab's
  label, so `pytest -k pytorch` runs the PyTorch tabs.
- **Checks.** A check against an independent computation goes in a collapsed
  `??? success` block on the site, or a `<details>` block in the README. It runs in the
  namespace of the visible block before it, in the same tab, so it can use its values
  without repeating them.
- **Examples.** An example lives in `docs/examples/`, has a card in
  `docs/examples/index.md` and an entry in the navigation, and checks its answer against
  something computed without Structax: a dense solve at a small size, or a closed form.
- **References.** Cite a method where it is introduced: "Author, *Title*, venue year",
  with a DOI or arXiv link.
- **Figures.** `uv run python -m benchmarks.figure` redraws the figures in
  `docs/figures/` and their light and dark variants.
- **Docstrings.** The API reference renders public docstrings with mkdocstrings, in
  Google style: a one-sentence summary, then `Args:`, `Returns:` and `Raises:` where
  they help. Give shapes as ``(n, k)`` and mathematics in plain Unicode, so the text
  reads the same in `help()` and on the site. Write `import structax as stx` and `stx.`
  in examples. Docstrings under `src/structax/` use general mathematical names; the
  application a method is known from belongs in an example.

Write for people: short sentences, plain names, and no claim that something works under
`jit`, `grad` or `vmap`, or with another library, until a test shows it.

## Before you open a pull request

- [ ] `uv run pytest` passes, and so do the PyTorch, Flax or documentation tests if you
      touched those parts.
- [ ] `uvx ruff check .` and `uvx ruff format --check .` are clean.
- [ ] New behaviour has a test against an independent computation.
- [ ] New algebraic rules name their supporting theorem. Numerical proposals
      state their assumptions and checks. Published methods have a `reference`.
- [ ] The README, the guides and the API reference match the public API.
- [ ] The rules page and the figures are regenerated if they changed.
- [ ] The change keeps the [contracts](https://nkiyohara.github.io/structax/latest/concepts/contracts/).
- [ ] Nothing application-specific is in the code, the tests or the commit history.

## Roadmap

- Extend `lean.check` and `lean.plan` to more queries. Keep each
  checker internal and test both the supported guarantee and its refusal cases.
- Retire the offline coverage and gap audit in `lean.prove`
  ([#138](https://github.com/nkiyohara/structax/issues/138)).
- A proved translation from operators to Lean matrices, in place of the trusted one.
- Nested matrix-function derivatives beyond a saved unitary eigenbasis.
- GPU-native JAX `schur` and `hessenberg`, through platform-dependent kernels with no
  transfer to the host.

## License

By contributing, you agree that your contribution is licensed under the Apache License
2.0, as the rest of Structax is.

## Appendix: CI and test runbook

Read this appendix when you change existing tests, the CI workflows or the recorded test
durations, or when you need a named test group.

### Comparing tests with the base revision

CI compares committed tests before installing project dependencies. Reproduce it with
`git show BASE:scripts/check_test_contracts.py | python3 -I - BASE HEAD`, replacing
`BASE` with the base commit. The check reads Git objects and never imports the
candidate tests. It blocks removed tests and literal cases, wider numeric tolerances,
new skips and selected weaker assertions. It also reports changes that need context,
including computed bounds and edits to shared test infrastructure. A rename can
look like removal. Coordinate intentional contract changes with the code owner
and keep a regression test for the original behavior. Review the workflow itself
when it changes, since it selects the comparison revision and runs the check.
On version branch pushes the comparison starts at the common ancestor with
`main`. When GitHub supplies a previous head, the same checker also compares
the two branch revisions to catch changes to newly added tests. The cumulative
review notes appear in the workflow summary. For the migration from
v0.3 the summary separately lists all changes before enforcement began.

### The `architecture` job

The required `architecture` job checks every regular Python shard from the current
CI run. Each shard uploads a JUnit report and a manifest of the tests collected
after filtering and the tests selected for that shard. All shards of a version
must agree on the collection, select every item exactly once and report one
JUnit case per selected item, including skips. Module-level skips during
collection appear in pytest output and have no selected item. The job combines
the cases for each version and checks the mandatory fuzz cases against both
the candidate and base lists. Missing, skipped, duplicate and unsuccessful
mandatory cases fail the check. Separate producers cover PyTorch, optional
integrations, Lineax and installed-wheel extensions.

### The extended matrix and the slow suites

The extended matrix (Python 3.12, 3.14 and 3.15) and the `slow` suites run in
`ci-full.yml` on `main` pushes, `v*` release tags, a daily schedule, manual
dispatch and pull requests labeled `run-full`. Its `full-matrix` job resolves
the comparison base and checks the regular shards independently.
This establishes what the runner reported. A test still needs an independent
expected value or a control that would fail if the behavior disappeared.

### Named groups for local runs

For local runs and the slow suites, five groups remain available. Use
`uv run --inexact python scripts/run_tests.py rules -n 4 --dist worksteal`
in an environment without PyTorch. Substitute `operators` for the core, algebra
and e-graph tests, `structures` for structured operator tests, `functions` for
matrix-function, spectral and constrained tests, or `remaining` for everything
else except the documentation job. The last group includes new test directories
automatically. Named groups also accept file shards such as `functions:1/4`.

### Shards

Python 3.11 runs 12 regular shards. Each other version runs seven. Reproduce
the first Python 3.11 shard in the default environment with

```sh
uv run --python 3.11 python scripts/run_tests.py ci:1/12 -n 4 --dist worksteal \
  --junitxml=results.xml --shard-manifest manifest.json
```

Each shard takes a contiguous slice of the collected items. Cuts follow cumulative
duration and favor a function boundary within 5% of the target shard duration.
`tests/test_durations.json` records seconds per node ID for Python 3.11, 3.12 and 3.13.
Other runtimes use the closest minor, preferring the lower one on ties. New items
use their file's median or the global median for a new file. An empty table gives
all items equal weight.

### Refreshing the test durations

To refresh all three tables, choose successful runs for the same `main` commit.
Download the Python 3.11 and 3.13 shards from CI (`ci.yml`) and the Python 3.12
shards from CI Full Matrix & Slow (`ci-full.yml`) into one fresh directory.
Commit the resulting JSON. Routine pull requests need no refresh.

```sh
gh run download CI_RUN_ID --pattern 'junit-3.*' --pattern 'manifest-3.*' --dir reports
gh run download FULL_RUN_ID --pattern 'junit-3.12-*' --pattern 'manifest-3.12-*' --dir reports
python3 scripts/update_test_durations.py reports
```

The script checks for at least 95% timing coverage per table. Inspect queue
times and peak resident memory on CI. Require all checks to pass and each
version's slowest shard to take at most 25 minutes and at most 1.3 times
that version's mean shard time.
