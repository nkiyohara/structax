# Get started

This page installs Structax, builds a structured matrix, plans and runs two queries on
it, and reads the answers. It takes about ten minutes.

## Install

Structax needs Python 3.11 or later and JAX.

```sh
pip install structax
```

On an NVIDIA GPU, install a CUDA-enabled JAX build alongside Structax (Structax depends
only on `jax`, so an existing GPU or TPU installation is never overwritten):

```sh
pip install "jax[cuda12]" structax
```

Optional integrations are extras: `structax[torch]` for PyTorch, `structax[flax]`,
`structax[equinox]` and `structax[lineax]` for those JAX libraries. Every example here
enables 64-bit JAX, which float64 and complex128 inputs need.

## Build a matrix from its parts

An operator is an expression for a matrix. You build it from parts, and Structax keeps
the structure instead of forming the matrix.

```python
import jax
import numpy as np

import structax as stx

jax.config.update("jax_enable_x64", True)
rng = np.random.default_rng(0)

d, U = rng.uniform(1, 2, 6), rng.standard_normal((6, 2))
K1 = stx.diag(d, stx.positive_definite) + stx.low_rank(U)  # diag(d) + U Uᵀ

A, B = rng.standard_normal((3, 3)), rng.standard_normal((4, 4))
K2 = stx.kron(stx.dense(A), stx.dense(B))  # A ⊗ B

blocks = rng.standard_normal((5, 2, 2))
diagonal = blocks @ blocks.transpose(0, 2, 1) + 4 * np.eye(2)
lower = 0.5 * rng.standard_normal((4, 2, 2))
K3 = stx.block_tridiagonal(diagonal, lower, stx.positive_definite, upper=None)

np.testing.assert_allclose(stx.to_dense(K1), np.diag(d) + U @ U.T)
np.testing.assert_allclose(stx.to_dense(K2), np.kron(A, B))
print(K1.shape, K2.shape, K3.shape)
```

```text
(6, 6) (12, 12) (10, 10)
```

[`stx.positive_definite`][structax.positive_definite] is a promise: Structax takes it on trust, uses it to choose
algorithms, and reports a false one as `VIOLATED` when the plan's work checks it, such
as a Cholesky factorization that fails.
[`stx.to_dense`][structax.to_dense] forms the matrix when you ask for it, here to check the expressions; the
[operators guide](guide/operators-and-queries.md) lists every builder.

## Ask for what you need

A query is a quantity of an operator: [`stx.solve(K, y)`][structax.solve] is $K^{-1} y$ and [`stx.logdet(K)`][structax.logdet]
is $\log\det K$. [`stx.compute`][structax.compute] plans the queries together and runs them.

```python
import jax
import jax.numpy as jnp
import numpy as np

import structax as stx

jax.config.update("jax_enable_x64", True)
rng = np.random.default_rng(0)
d, U = rng.uniform(1, 2, 200), rng.standard_normal((200, 5))
K = stx.diag(d, stx.positive_definite) + stx.low_rank(U)
y = jnp.asarray(rng.standard_normal(200))

x, logdet = stx.compute((stx.solve(K, y), stx.logdet(K)))
print(x.status_name, logdet.status_name)
x_value, logdet_value = stx.unwrap((x, logdet))  # the arrays, or an error if a status is not OK
```

```text
OK OK
```

??? success "Checked against a dense computation"

    ```python
    dense = np.diag(d) + U @ U.T
    np.testing.assert_allclose(x.value, np.linalg.solve(dense, y), rtol=1e-10, atol=1e-13)
    np.testing.assert_allclose(logdet.value, np.linalg.slogdet(dense)[1], rtol=1e-12)
    ```

The 200 × 200 matrix is never formed. The plan applies the Woodbury identity and the
matrix determinant lemma, and factors only the 5 × 5 matrix $I + U^{\mathsf T} D^{-1} U$,
which both queries share. Each answer is a [`Result`][structax.Result] with a `value` and a `status`; a
failed answer is NaN with a status that says why, never a plausible wrong number.
[`stx.unwrap`][structax.unwrap] returns the values and raises if any status is not `OK`. See
[results and failures](guide/results-and-failures.md).

## See the plan before it runs

A plan depends only on the structure of the queries and the promises, never on the
numbers, so Structax can show it and cost it first. [`stx.cost`][structax.cost] gives the work of each
stage; [`stx.explain`][structax.explain] prints the rules chosen, as [how it works](concepts/how-it-works.md)
describes.

```python
import jax.numpy as jnp
import numpy as np

import structax as stx

rng = np.random.default_rng(0)
d, U = rng.uniform(1, 2, 200), rng.standard_normal((200, 5))
K = stx.diag(d, stx.positive_definite) + stx.low_rank(U)
queries = (stx.solve(K, jnp.ones(200)), stx.logdet(K))
print(stx.cost(queries))
print("\n".join(stx.explain(queries, names={K: "K"}, brief=True).splitlines()[:2]))
```

```text
stage | flops | stored entries | depth
factor | 14372 | 4985 | 27
solve(K, y) | 3194 | 1344 | 31
logdet(K) | 842 | 439 | 28
checks | 10872 | 5097 | 102
solve(K, y)
  woodbury  (K)  [update K.terms[1]]
```

The `checks` row includes verifying the solve against K as written and checking that
both answers are finite.

## Set limits, get options

By default a plan may form no matrix larger than your largest input array.
[`stx.Limits(form=0)`][structax.Limits] forbids forming any matrix at all. When no plan fits, Structax
refuses before running anything, and says what would work.

```python
import jax.numpy as jnp
import numpy as np

import structax as stx

rng = np.random.default_rng(0)
d, U = rng.uniform(1, 2, 200), rng.standard_normal((200, 5))
K = stx.diag(d, stx.positive_definite) + stx.low_rank(U)

try:
    stx.plan(stx.solve(K, jnp.ones(200)), limits=stx.Limits(form=0))
except stx.PlanningError as error:
    print(error)
```

```text
cannot answer  solve(K, y)
  at       K
  missing  lu: forming the matrix needs 25 entries; the limit is 0
           woodbury [update K.terms[1]]: unmet Apply
  options  limits=stx.Limits(form=25)
           limits=stx.Limits(form=40000)
           stx.solve(K, y, method=stx.BiCGSTAB())
           stx.solve(K, y, method=stx.Chebyshev())
           stx.solve(K, y, method=stx.FlexibleCG())
           stx.solve(K, y, method=stx.FlexibleGMRES())
           stx.solve(K, y, method=stx.BlockCG())
           stx.solve(K, y, method=stx.BlockGMRES())
           stx.solve(K, y, method=stx.CG())
           stx.solve(K, y, method=stx.MINRES())
           stx.solve(K, y, method=stx.GMRES())
```

The first option admits the 5 × 5 core and the second the whole matrix; the others solve
without forming anything, by an iteration you name. Structax never switches to an
iterative method by itself.

## Reuse a factorization

Queries passed to one [`stx.compute`][structax.compute] share their work. To reuse a factorization across
calls, [`stx.factor`][structax.api.factor.factor] returns the operator already factored for the kinds of query you
name.

```python
import jax
import jax.numpy as jnp
import numpy as np

import structax as stx

jax.config.update("jax_enable_x64", True)
rng = np.random.default_rng(0)
blocks = rng.standard_normal((50, 3, 3))
diagonal = blocks @ blocks.transpose(0, 2, 1) + 6 * np.eye(3)
lower = 0.5 * rng.standard_normal((49, 3, 3))
P = stx.block_tridiagonal(diagonal, lower, stx.positive_definite, upper=None)

with stx.inspect() as report:
    F = stx.factor(P, serve=(stx.solve, stx.logdet))
    y1, y2 = jnp.ones(150), jnp.asarray(rng.standard_normal(150))
    x1 = stx.compute(stx.solve(F, y1))
    x2 = stx.compute(stx.solve(F, y2))
    logdet = stx.compute(stx.logdet(F))

dense = np.asarray(stx.to_dense(P))
np.testing.assert_allclose(x2.value, np.linalg.solve(dense, y2), rtol=1e-10)
np.testing.assert_allclose(logdet.value, np.linalg.slogdet(dense)[1], rtol=1e-12)
print(x1.status_name, x2.status_name, logdet.status_name)
print(len(report.calls), "calls, duplicate factorizations:", report.duplicate_factorizations)
```

```text
OK OK OK
4 calls, duplicate factorizations: ()
```

[`stx.inspect()`][structax.inspect] records every call inside the block; here it confirms that the
factorization ran once. Solves on `F` still measure their backward error against `P` as
written.

## Starting from a dense array

If you already have a dense array, [`stx.diagnose_structure`][structax.diagnose_structure] inspects its entries and
suggests builders and promises for you to check before you use them.

```python
import numpy as np

import structax as stx

n = 6
T = 2 * np.eye(n) - np.eye(n, k=1) - np.eye(n, k=-1)
print(stx.diagnose_structure(T))
```

```text
StructureReport(shape=(6, 6), dtype=float64, density=44.4%, bandwidth=(1, 1))
Observed: symmetric, hermitian, positive_definite
Suggestions (check before promising):
  stx.toeplitz(..., stx.positive_definite)
  stx.banded(..., ..., stx.positive_definite)
  stx.dense(..., stx.positive_definite)
```

## Next

<div class="grid cards" markdown>

-   **[Examples](examples/index.md)**

    Worked problems, from Gaussian processes to PDEs, with JAX, Flax, Equinox and
    PyTorch.

-   **[Guides](guide/operators-and-queries.md)**

    Every operator and query, limits, derivatives, and the other libraries.

-   **[How it works](concepts/how-it-works.md)**

    How a plan is chosen, from the expression to the program that runs.

</div>
