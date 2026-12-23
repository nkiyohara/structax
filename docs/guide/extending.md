# Extending Structax

Structax represents linear algebra as rules: small, general facts such as
$(A \otimes B)^{-1} = A^{-1} \otimes B^{-1}$ or a Cholesky factorization. A user-defined
rule enters the planner's search in the same way as the built-in rules. This page
describes how to write rules; it is not needed for ordinary use. [How it works](../concepts/how-it-works.md) explains
how the planner combines rules, and [contributing](https://github.com/nkiyohara/structax/blob/main/CONTRIBUTING.md)
explains how to propose one for the library.

## Custom operators

A frozen dataclass derived from `stx.Operator` can implement only `shape`,
`dtype` and `matvec(x)`. The default traversal reads declared fields, treats
array contents as dynamic and preserves repeated operands. For example, the
following map accepts a rectangular array.

```python
from dataclasses import dataclass

import numpy as np
import structax as stx


@dataclass(frozen=True, eq=False, repr=False)
class Stored(stx.Operator):
    entries: object

    @property
    def shape(self):
        return self.entries.shape

    @property
    def dtype(self):
        return self.entries.dtype

    def matvec(self, x):
        return self.entries @ x


with stx.use_backend("numpy"):
    a = Stored(np.arange(6.0).reshape(2, 3))
    x = np.ones(3)
    result = stx.compute(a @ x, limits=stx.Limits(max_dense_entries=0))
    np.testing.assert_allclose(result, [3.0, 12.0])
```

`a.H` represents the adjoint. Execution needs an oriented action or an
applicable rule. For a composite operator, implement `action(x, apply_operand)`
to delegate child calls. The optional `norm_bounds()` returns
`structax.operators.NormBounds(lower=..., upper=...)` for the induced
2-norm. Either endpoint may be unknown. `norm_bound()` reads the upper one.

## Rule kinds

A rule is a function whose docstring states the mathematics. The decorators in
`structax.rules` declare its kind:

| Decorator | What the rule does | Example |
|---|---|---|
| `rewrite` | Offers an equal expression to choose from | Woodbury, block elimination |
| `recognition` | Reads parts already present in storage | A stored triangle |
| `preconditioner` | Offers a candidate to an iterative solve | A diagonal approximation |
| `variation` | Gives a real-linear map for both AD directions | A product rule |
| `factorization` | Computes an equal operator of a named form | Cholesky, LU, eigendecomposition |
| `reduction` | Answers a query from smaller queries | $(A B) x = A (B x)$ |
| `fact` | Infers a property | $X X^{\mathsf H}$ is positive semidefinite |
| `equivalence` | States an equality between tensor-network representations, used in both directions | $(A \otimes B)^{-1} = A^{-1} \otimes B^{-1}$ |
| `derivative` | Gives the cotangent of a query | The adjoint solve for a solve |
| `tangent` | Gives the tangent of a query | $\mathrm{d} \log\det K = \operatorname{tr}(K^{-1}\,\mathrm{d}K)$ |

`when=` lists the properties the rule assumes. Use `theorem=` to name the
Lean theorem for an identity. Existing `proof=` declarations remain valid. Rules are
values: a `Rules` set is passed to `stx.plan` or `stx.compute`, and no rule is
registered globally. `stx.api.default_rules.extend(rule)` adds a rule, and
`.without("name")` removes one. `Rules.of_kind(...)`, `Rules.equivalences` and
`Rules.fusion_rules` list the rules of a set by kind.

| Tool | Where | What it is for |
|---|---|---|
| `ask(query)` | `structax.ir` | Asks the plan for the answer to a smaller query |
| `measure(name, value)` | `structax.ir` | Records a diagnostic, such as `iterations`, on the answer |
| `@fusion(groups, producers=...)` | `structax.rules` | Answers several queries with one computation |
| `@reduction(..., batchable=True)` | `structax.rules` | Lets independent vector actions be packed into one |
| `@reduction(..., offer=...)` | `structax.rules` | Proposes a named method to `stx.methods.Auto` |
| `hold(name, value)`, `held` | `structax.ir`, derivative bodies | Keeps forward values for a derivative or tangent |
| `producers=`, `via=`, `delegate` | `@derivative`, `@tangent` | Reuses what a specific reduction saved |
| `FactoredForm(name, parts)` | `structax.rules.forms` | Names the form a `factorization` produces, so that queries can be answered from its parts |
| `norm_witness(v)` | `structax.rules` | Supplies directions for an independent least-squares check |
| `price(cost)` | A `Limits(cost_model=...)` object | Ranks plans by your own cost model |

## Providers and libraries

Define a form with `FactoredForm(id="vendor.form", version=1, part_names=("basis",))`.
A `recognition` rule reads a tuple of existing parts without computing arrays.
A `factorization` rule pays for the work of producing the representation.
`plan.factorizations` describes the retained forms, their sources, producers
and status values. A rule can decline an instance with `Unsupported`.
`Rules.finalize()` detects invalid declarations. A matched body that violates
its contract raises `RuleError`.

Structural patterns live in `structax.rules.patterns`. A pattern such as
`u @ Factors("middle") @ u.H` with `u = Var("u")` binds an ordered gap between
two occurrences of one operand. Use static predicates such as `u.square` as
pattern guards. A keyword-only `bindings` argument receives the named matches.

A library selects rules, kernels and checkpoint codecs together. Use
`stx.rules.Library.compose(stx.api.default_library, provider)` to extend the installed
defaults. A provider can contribute only one of these collections. Here the
operator supplies its own action and the provider supplies its wire identity.

```python
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import structax as stx
from structax.serialization import Codecs, codec, load_plan, save_plan


@dataclass(frozen=True, eq=False, repr=False)
class Stored(stx.Operator):
    entries: object

    @property
    def shape(self):
        return self.entries.shape

    @property
    def dtype(self):
        return self.entries.dtype

    def matvec(self, x):
        return self.entries @ x


provider = stx.rules.Provider(
    "vendor.stored", 1, codecs=Codecs(codec(Stored, id="vendor.Stored", version=1))
)
library = stx.rules.Library.compose(stx.api.default_library, provider)
with stx.use_backend("numpy"), TemporaryDirectory() as directory:
    path = Path(directory) / "plan.json"
    query = Stored(np.arange(6.0).reshape(2, 3)) @ np.ones(3)
    plan = stx.plan(query, library=library, limits=stx.Limits(max_dense_entries=0))
    save_plan(plan, path)
    restored = load_plan(path, library=library)
    np.testing.assert_allclose(restored(query), [3.0, 12.0])
```

Recreate the same provider contracts before loading in a fresh process.
Checkpoint files cannot import provider packages. Pass the same `library=`
for saving and loading operators, and when calling `cost`, `explain`, `factor`
or `to_dense`. The existing `rules=` and `codecs=` arguments
still work. With an explicit library, the rules must be its rule object and the
codecs must match its complete collection.

A kernel's `config` holds immutable instance settings. Keep input arrays in
the query tree. Version changes to external helpers, or choose `portable=False`
to restrict reuse to the live binding. When targeting nested transformations,
declare the whole ordered combination in `combinations` and request it through
`rules.with_kernels(kernels, mode=...)`. Every dependency must support it.

## A fact

A `fact` infers a property of an operator from properties of the parts its body
returns. This minimal example has no `proof=`; a rule contributed to Structax must
name a proved Lean theorem, as the reduction below does.

```python
import jax.numpy as jnp

import structax as stx
from structax import rules


@rules.fact(stx.hermitian, when=stx.hermitian)
def inverse_is_hermitian(a: stx.operators.Inverse):
    """A⁻¹ is Hermitian when A is."""
    return (a.operand,)


A = stx.diag(jnp.arange(1.0, 5.0), stx.hermitian)
print(stx.hermitian in rules.infer(stx.inv(A), rules.Rules((inverse_is_hermitian,))))
print(stx.hermitian in rules.infer(stx.inv(A), rules.Rules(())))
```

```text
True
False
```

## An equivalence

An `equivalence` states that two representations of the same tensor network are equal.
Its body takes one annotated operator and yields equal operators built from its
storage. The planner adds every yielded form to the same e-graph class as the
original and may use the equality in either direction, so the queries asked of one
representation can be answered through the other; see
[Tensors and networks](tensors-and-networks.md). The default set holds the built-in
ones in `stx.api.default_rules.equivalences`. This one restates the built-in
`inverse_kronecker`:

```python
import jax
import jax.numpy as jnp
import numpy as np

import structax as stx
from structax import rules
from structax.operators import Inverse, Kronecker

jax.config.update("jax_enable_x64", True)


@rules.equivalence(
    statement="(A ⊗ B)⁻¹ = A⁻¹ ⊗ B⁻¹ for square factors.",
    proof="Structax.Hypergraph.network_kronecker",
)
def inverse_of_kron(a: Inverse):
    source = a.operand
    if isinstance(source, Kronecker) and all(m == n for m, n in (f.shape for f in source.factors)):
        yield stx.kron(*(stx.inv(f) for f in source.factors))


own = stx.api.default_rules.without("inverse_kronecker").extend(inverse_of_kron)
rng = np.random.default_rng(0)
a = rng.standard_normal((3, 3)) + 3 * np.eye(3)
b = rng.standard_normal((4, 4)) + 3 * np.eye(4)
K_inv = stx.inv(stx.kron(stx.dense(jnp.asarray(a)), stx.dense(jnp.asarray(b))))
diagonal = stx.compute(stx.diagonal(K_inv), rules=own, limits=stx.Limits(max_dense_entries=16))
np.testing.assert_allclose(diagonal, np.diag(np.linalg.inv(np.kron(a, b))), rtol=1e-10)
print(len(own.equivalences), own.equivalences[-1].name)
```

```text
17 inverse_of_kron
```

## A reduction

A `reduction` answers a query from smaller queries. Its body takes the operator, matched
by the type annotation, asks for sub-answers with `ask`, and combines them through array
operations that are recorded, not run. This one restates
$\operatorname{tr}(A \otimes B) = \operatorname{tr} A \cdot \operatorname{tr} B$ in place
of the built-in `trace_kron`.

```python
from functools import reduce
from operator import mul

import jax.numpy as jnp
import numpy as np

import structax as stx
from structax import rules
from structax.ir import ask
from structax.operators import Kronecker
from structax.queries import Trace


@rules.reduction(Trace, proof="Structax.Closure.trace_kron")
def trace_of_kron(a: Kronecker):
    """tr(A ⊗ B) = tr A · tr B."""
    return reduce(mul, (ask(stx.trace(factor)) for factor in a.factors))


own = stx.api.default_rules.without("trace_kron").extend(trace_of_kron)
rng = np.random.default_rng(3)
a, b = rng.standard_normal((3, 3)), rng.standard_normal((4, 4))
query = stx.trace(stx.kron(stx.dense(jnp.asarray(a)), stx.dense(jnp.asarray(b))))

t = stx.compute(query, rules=own)
np.testing.assert_allclose(t, np.trace(np.kron(a, b)), rtol=1e-6)
print(stx.plan(query, rules=own).explain(brief=True))
```

```text
trace(K)
  trace_of_kron  (K)
    trace_from_diagonal  (K.factors[0])
      diagonal_stored  (K.factors[0])
    trace_from_diagonal  (K.factors[1])
      diagonal_stored  (K.factors[1])
```

The body runs once, on symbolic values, when the plan is built. What it does is recorded
as a program, so the rule runs on every backend, its cost is counted, and `explain` names
it. A body may not branch on array values, and does numerical work only through
`structax.kernels`.

## Fusion of several queries

A `fusion` rule answers a group of queries together. Its matcher,
`groups(queries, identify)`, reads only structure and yields pairs of a common operator
and the queries it can answer; `identify(operator)` tells operators that share their
inputs apart. The body receives the operator and the group and returns one answer per
query, in order. Each query keeps its own status, checks and derivative, and the planner
charges the shared work once and compares it with answering the queries one by one.

This rule stacks several products with one dense matrix into a single matrix product.
Whether that wins depends on the cost model, so the example also gives the planner
[a custom cost model](#a-custom-cost-model) that counts only memory traffic, under which reading
the matrix once beats reading it twice.

```python
from dataclasses import dataclass
from fractions import Fraction

import jax
import jax.numpy as jnp
import numpy as np

import structax as stx
from structax import kernels
from structax.operators import Dense
from structax.queries import Apply


def products_with_one_matrix(queries, identify):
    groups = {}
    for q in queries:
        if isinstance(q, Apply) and isinstance(q.operator, Dense) and q.vector.ndim == 1:
            if q.method is None:
                groups.setdefault((identify(q.operator), q.vector.dtype), []).append(q)
    for group in groups.values():
        if len(group) > 1:
            yield group[0].operator, group


@stx.rules.fusion(products_with_one_matrix, proof="Matrix.mul_apply")
def stacked_products(a, queries):
    """A x₁, …, A xₖ are the columns of A [x₁ … xₖ]."""
    columns = kernels.concatenate(tuple(q.vector[:, None] for q in queries), axis=1)
    products = a.matvec(columns)
    return tuple(products[:, i] for i in range(len(queries)))


@dataclass(frozen=True)
class MemoryBound:
    """Estimate seconds from the bytes transferred at a fixed bandwidth."""

    bytes_per_second: float
    name = "memory-bound"

    def price(self, cost):
        return Fraction(cost.operand_bytes) / Fraction(self.bytes_per_second)


jax.config.update("jax_enable_x64", True)
matrix = jnp.asarray(np.random.default_rng(0).standard_normal((300, 400)))
A = stx.dense(matrix)
queries = (A @ jnp.ones(400), A @ jnp.arange(400.0))
rules = stx.api.default_rules.extend(stacked_products)
limits = stx.Limits(cost_model=MemoryBound(1e10))

first, second = stx.compute(queries, rules=rules, limits=limits)
np.testing.assert_allclose(first, matrix @ jnp.ones(400))
np.testing.assert_allclose(second, matrix @ jnp.arange(400.0))
print(stx.explain(queries, names={A: "A"}, rules=rules, limits=limits, brief=True))
```

```text
apply(A, y[0])
  stacked_products  (A)  [shared by apply(A, y[0]), apply(A, y[1])]
apply(A, y[1])
  stacked_products  (A)  [shared]
```

By default the matcher sees only the queries you asked. With
`producers=(rule1, rule2)`, it also sees the calls those reductions make inside other
queries. For example, `stx.quadratic_form(stx.inv(K), b, method=cg)` asks for a solve and then takes an
inner product with `b`; naming the solve's reduction as a producer lets that solve share
a CG recurrence with another right-hand side, while the quadratic form still computes
its own inner product. A query can belong to several proposed groups; the planner
compares them with the independent reductions and keeps the cheapest.

### Packing independent actions

A reduction declared with `@reduction(Apply, batchable=True)` promises that applying it
to a matrix of columns gives the same values as applying it to each column, with checks
that depend only on the coefficient. The planner may then pack the products of several
solves and estimates, as the built-in shared Krylov reduction does for CG and SLQ. The
single-column and packed actions must admit the same rules and structural choices,
including in their subqueries. When several producers can implement an action, the
planner compares the shared plans with the independent ones, and only the calls that
run count toward the cost.

## Offering a method to `stx.methods.Auto`

A reduction for a named method can declare `offer=f`. When a caller uses `stx.methods.Auto()`,
the planner calls `f(query)`, which reads only shapes, promises and policy settings and
returns a method with settings for this query, or `None` outside its domain. A reduction
that forwards its method to a child query can return that child query instead, to offer
the child's methods. The planner compares the offered methods with the exact routes.

## Derivatives that reuse saved values

A derivative or tangent is planned like any query, and by default it asks for what it
needs. To reuse a value the forward computation already has:

- In a reduction body, `structax.ir.hold(name, value)` keeps `value` under `name` and
  returns it for inline use. Names are non-empty and unique within the rule.
- A derivative or tangent body with a keyword parameter `held` receives an immutable
  mapping of those values, such as `held["nodes"]`; it is empty when the reduction kept
  nothing.
- `producers=(reduction,)` on the `@derivative` or `@tangent` limits it to calls
  answered by that reduction, so `held` has what it expects. The polar derivative, for
  instance, uses the singular vectors saved by the polar action.
- With `via=child_query`, the body can call `delegate(value, cotangent)` (or
  `delegate(value, d)` for a tangent) to run the derivative of that child query with the
  values kept for that call. Each delegated call receives its own held values.

## Checks for custom least squares

A least-squares answer is checked independently of the reduction that produced it. A
custom least-squares reduction calls `stx.rules.norm_witness(v)` with one direction per
right-hand side; the check applies the original coefficient to those directions to
bound its norm from below. Renaming or replacing a reduction keeps that check.

## A custom cost model

`stx.api.HardwareProfile` estimates seconds from arithmetic rates, bandwidth and
latency, and `stx.api.calibrate_hardware()` measures one (see
[ranking by estimated time](planning-and-limits.md#ranking-by-estimated-time)). Any
object with a `name` and a method `price(cost)` that
returns a nonnegative duration can take its place in `stx.Limits(cost_model=...)`, as
`MemoryBound` does above. The planner passes a `structax.limits.ExecutionCost` for each fragment.
The record includes `flops`, `operand_bytes`, `instructions`, `depth` and a breakdown
by kernel class in `kernel_flops`. The planner adds the fragment prices. Make the cost model immutable and hashable,
since plans are cached on their limits; a frozen dataclass with serializable fields also lets `stx.serialization.plan_summary`
record it.

## Updating a sparse factor step by step

Some building blocks work on factors directly rather than on operators. When a
rank-one change arrives at each step, as in a sequential filter,
`stx.sparsity.update_sparse_cholesky` updates the lower-triangular factor of a fixed sparsity pattern, given as a
`structax.families.sparse.direct.SparseTriangular`, instead of factoring again. Its plan depends
only on the pattern, so it runs inside `lax.scan`, carrying the factor's values.

```python
import jax
import jax.numpy as jnp
import numpy as np

import structax as stx
from structax.families.sparse.direct import SparseTriangular

jax.config.update("jax_enable_x64", True)
rows, cols = (0, 1, 1, 2, 2), (0, 0, 1, 1, 2)  # a lower bidiagonal pattern
initial = jnp.array([2.0, 0.5, 2.0, 0.5, 2.0])
updates = jnp.array([[0.0, 1.0, 0.5], [0.0, -0.5, 1.0], [0.0, 0.25, 1.0]])


def step(values, vector):
    lower = SparseTriangular(values, rows, cols, (3, 3))
    query = stx.sparsity.update_sparse_cholesky(lower, vector)
    update = stx.results(query, limits=stx.Limits(max_dense_entries=0))
    return update.value, update.status


final, statuses = jax.jit(lambda x, u: jax.lax.scan(step, x, u))(initial, updates)

L = np.zeros((3, 3))
L[rows, cols] = initial
reference = np.linalg.cholesky(L @ L.T + np.asarray(updates).T @ np.asarray(updates))
np.testing.assert_allclose(final, reference[rows, cols], rtol=1e-12)
print([stx.Status(int(s)).name for s in statuses])
```

```text
['OK', 'OK', 'OK']
```

Each update vector is zero in its first entry, so every updated factor keeps the
bidiagonal pattern.

## See also

The [rules and theorems](../concepts/rules-and-theorems.md) table lists every built-in
rule, the [planning reference](../reference/planning.md#rules) documents the decorators, and
[contributing](https://github.com/nkiyohara/structax/blob/main/CONTRIBUTING.md) explains
how to propose a rule for the library.


## Migrating extensions to v0.4

In v0.6, import `Library` and `Provider` from `structax.rules`. The installed
defaults live in `structax.api`. See the [migration table](migration.md).

| Earlier code or area | v0.4 |
|---|---|
| `stx.serialization.default_codecs` | Use `stx.api.default_codecs` or `library.codecs`. |
| `structax.rules.core_rules` | Use `stx.api.default_rules` for the installed selection. For isolated extensions compose the required providers with `stx.rules.Library.compose` and use the resulting `.rules`. |
| `EGraph()` or `OperatorEGraph()` | Pass `rules=library.rules` explicitly so the graph sees the same providers as planning. |
| `@factorization(..., verifies=...)` | Call `verify_promise` with the measured predicate in the rule body. An unused declaration never checked a promise. |
| Traversal records | Derive from `structax.fields.PyTreeNode`. Expose status inputs through `stored_statuses` or `status_field`. |
| Oriented operators and storage | Use `operator.oriented(by)` for an operator transform and `leaf.in_orientation(array)` for stored data. |
| Derivative and tangent rules | Forms are held fixed by default. Declare `differentiates_forms=True` for a rule that recomputes the varied form. |
| Cost models | `price(cost)` takes one `structax.limits.ExecutionCost` record. Every planning pass rejects negative, nonnumeric and nonfinite prices. |
| Previously saved plans | Rebuild from the original queries with the new rule and provider contracts. Plans use schema 3 and operators keep schema 2. Source locations are excluded from executable fingerprints. |

Choosing a library explicitly keeps the planner independent of installed
provider implementations. A reduced library can refuse queries that need an
omitted provider.
