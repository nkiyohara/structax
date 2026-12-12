# Architecture and review

## Import boundaries

The foundation in `errors`, `fields`, `limits` and `result` owns value records and
contracts. It can load without importing the planner, families, JAX or PyTorch.
The backend package supplies array operations and result handling. Kernels
describe shapes, work and region arguments. A caller provides a context-local
`ProgramBuilder` to emit symbolic instructions. IR and search build on that
interface. New structure-specific decisions belong in rules or providers.

`tests/architecture/test_layers.py` checks imports inside functions, package
initializers, type-only imports, private names and runtime cycles. The same
graph resolves literal dynamic imports. Computed loaders, native framework
imports and concrete dispatch in generic modules are tracked by module,
lexical scope, symbol and count in `legacy_ledger.toml`. Remove a resolved entry
in the same change. The PR check refuses additions, moves and count increases.
The initial cycle baseline includes importlib edges from v0.3.0.

Each current family declares direct prerequisites once in
`tests/architecture/families.toml`. Include empty lists. Derive the order by
topological sorting and validate it against actual direct imports. Isolated
loading of every transitive closure is a later migration milestone.

## Execution and extension

* Each backend publishes a sealed table of native routines. Each provider
  lists its declarations in `KERNELS = Kernels(...)`. A decorator creates
  the declaration. Only explicit composition adds it to a library.
  `api/registry.py` assembles the current defaults. The combined table
  belongs to a particular library, backend and requested mode.
* Recursive numerical functions use `@k.subprogram`. Pass arrays positionally
  and hashable options by keyword. Share bodies of equal static signature,
  charge the work on every invocation and preserve status propagation.
* The independent package in `tests/fixtures/foreign_scale` demonstrates
  candidate ordering, a tight formation budget, a dense reference, a plan
  checkpoint and concurrent environments. Removing its provider must make
  the corresponding plan fail. The companion package in
  `tests/fixtures/foreign_update` includes a residual-only portable kernel,
  nested differentiation and explicit codecs for cross-process restoration.
* `Operator` exposes traversal and optional numerical capabilities. New
  composites implement `action` and `action_variation` through the supplied
  operand callbacks. A missing cost can be derived by tracing an implementation.
  Missing numerical evidence stays unknown. Test each new operator with a
  representative in `tests/support/operator_cases.py`.
* A `FactoredForm` identifies a representation. Use `@recognition` to read
  existing parts, `@factorization` to compute them and `Plan.factorizations`
  to inspect selected witnesses. The first provider group lives under
  `families/`. `provider_rules.py` supplies those bundles to the core library.
* Keep structural equivalences free of numerical work. Forming a shared
  product belongs in the candidate graph. Check the assembled program
  including residuals, verification and individual output statuses. The
  explicit `select_dag` interface reports bounded incumbents separately
  from optimality over the generated set.
* The experimental objective in `api/experimental.py` prices explicit
  argument dependencies. Its `wrt` mask only changes the objective. The
  standard API still prices forward work. The diagonal HVP and symbolic
  solve in the tests are feasibility checks for later integration.
* Preserve the 205 root exports and their order in `test_public_api.py` until
  a reviewed API change updates the contract. Every detector needs an allowed
  example and a mutation it rejects. Keep old failures distinct from features
  that do not exist yet.

### Adding a portable kernel

Give every operation a stable, namespaced ID and a positive integer version.
Declare its result shapes and dtypes, work, temporary space where needed,
regions, primitive dependencies and supported modes. Bump its version when
the contract changes, including changes to helpers outside its body.

```python
import numpy as np
import structax as stx
from structax import kernels as k
from structax.backends import by_name


@k.composite_kernel(
    kernel_id="example.double",
    version=1,
    result=lambda x: (x.shape, x.dtype),
    flops=lambda x: x.shape[0],
    requires=("mul",),
    modes=("eager",),
)
def double(x):
    return 2 * x


KERNELS = k.Kernels(double)
library = k.Kernels.compose(stx.default_rules.kernels, KERNELS)
rules = stx.default_rules.with_kernels(library)
binding = rules.bind(by_name("numpy"))
with stx.use_backend("numpy"), binding.use():
    x = np.array([3.0])
    assert binding.supports("double")
    assert int(binding.describe("double", x)[1].flops) == 1
    np.testing.assert_equal(double(x), [6.0])
```

Pass the same rules to planning and checkpoint loading. The kernel fingerprint
is part of the plan policy. An unsupported mode returns `False`, and an
unverified capability returns `None`. Require a positive answer for a requested
mode. A symbolic derivative cost can still be inspected on an eager backend.
This does not enable execution of the derivative there.

## Running and protecting the checks

Run `python3 scripts/check_architecture.py` for the local gate. Use
`uv run --inexact python scripts/check_ledger.py origin/main` to compare against a local base
ref. Run `uv run --inexact pytest -n auto --dist worksteal -q` for the default
suite. The optional local edit hook reads the literal paths in CODEOWNERS.
The CI workflow checks the merged PR contents independently.

Require the `architecture` job of the CI workflow on the default branch together
with the Python, Torch, docs and Lean jobs. Configure code owner review in
the repository ruleset. Policy changes need independent review or explicit
maintainer review in a solo-maintainer repository. CODEOWNERS records review
ownership. GitHub branch protection is administered separately.
