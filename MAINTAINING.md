# Maintaining Structax

This is the runbook for CI, the test suites and the published site. Read it when you change
existing tests, the CI workflows or the recorded test durations, or when you need a named
test group. For everyday changes, [CONTRIBUTING.md](CONTRIBUTING.md) is enough. The
contracts behind the gates are in
[ARCHITECTURE.md](ARCHITECTURE.md#running-and-protecting-the-checks).

## Comparing tests with the base revision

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

## The `architecture` job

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

## The extended matrix and the slow suites

The extended matrix (Python 3.12, 3.14 and 3.15) and the `slow` suites run in
`ci-full.yml` on `main` pushes, `v*` release tags, a daily schedule, manual
dispatch and pull requests labeled `run-full`. Its `full-matrix` job resolves
the comparison base and checks the regular shards independently.
This establishes what the runner reported. A test still needs an independent
expected value or a control that would fail if the behavior disappeared.

## Named groups for local runs

For local runs and the slow suites, five groups remain available. Use
`uv run --inexact python scripts/run_tests.py rules -n 4 --dist worksteal`
in an environment without PyTorch. Substitute `operators` for the core, algebra
and e-graph tests, `structures` for structured operator tests, `functions` for
matrix-function, spectral and constrained tests, or `remaining` for everything
else except the documentation job. The last group includes new test directories
automatically. Named groups also accept file shards such as `functions:1/4`.

## Shards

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

## Refreshing the test durations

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

## Publishing the site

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
