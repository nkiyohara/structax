# Working on Structax

Read [ARCHITECTURE.md](ARCHITECTURE.md) before changing a layer or an extension
contract. Keep numerical identities with the rules or kernels that implement
them. Preserve formation limits, input identity, dtype and per-column failures.

Run `python3 scripts/check_architecture.py` and the tests for the changed
behavior. Add a failing control for each new detector. Explain any changes to
review-owned files in the PR and request the review described in CODEOWNERS.
Keep the architecture checks free of exceptions. Never restore the exception ledger.

Edit notebook sources under `notebooks/` and regenerate their outputs with
`uv run --inexact python scripts/render_notebooks.py SLUG`. Verify with
`uv run --inexact python scripts/render_notebooks.py --check`.
