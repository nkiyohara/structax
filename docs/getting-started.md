# Get started

This page installs Structax, builds a structured matrix, plans and runs two queries on
it, and reads the answers. It takes about ten minutes.

## Install

Structax needs Python 3.11 or later and JAX.

```sh
pip install structax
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

import structax as sx

jax.config.update("jax_enable_x64", True)
rng = np.random.default_rng(0)

d, U = rng.uniform(1, 2, 6), rng.standard_normal((6, 2))
K1 = sx.diag(d, sx.positive_definite) + sx.low_rank(U)  # diag(d) + U Uᵀ

A, B = rng.standard_normal((3, 3)), rng.standard_normal((4, 4))
K2 = sx.kron(sx.dense(A), sx.dense(B))  # A ⊗ B

blocks = rng.standard_normal((5, 2, 2))
diagonal = blocks @ blocks.transpose(0, 2, 1) + 4 * np.eye(2)
lower = 0.5 * rng.standard_normal((4, 2, 2))
K3 = sx.block_tridiagonal(diagonal, lower, sx.positive_definite, upper=None)

np.testing.assert_allclose(sx.to_dense(K1), np.diag(d) + U @ U.T)
np.testing.assert_allclose(sx.to_dense(K2), np.kron(A, B))
print(K1.shape, K2.shape, K3.shape)
```

```text
(6, 6) (12, 12) (10, 10)
```

`sx.positive_definite` is a promise: Structax takes it on trust, uses it to choose
algorithms, and reports a false one as `VIOLATED` when the plan's work checks it, such
as a Cholesky factorization that fails.
`sx.to_dense` forms the matrix when you ask for it, here to check the expressions; the
[operators guide](guide/operators-and-queries.md) lists every builder.

## Ask for what you need

A query is a quantity of an operator: `sx.solve(K, y)` is $K^{-1} y$ and `sx.logdet(K)`
is $\log\det K$. `sx.compute` plans the queries together and runs them.

```python
import jax
import jax.numpy as jnp
import numpy as np

import structax as sx

jax.config.update("jax_enable_x64", True)
rng = np.random.default_rng(0)
d, U = rng.uniform(1, 2, 200), rng.standard_normal((200, 5))
K = sx.diag(d, sx.positive_definite) + sx.low_rank(U)
y = jnp.asarray(rng.standard_normal(200))

x, logdet = sx.compute((sx.solve(K, y), sx.logdet(K)))
print(x.status_name, logdet.status_name)
x_value, logdet_value = sx.unwrap((x, logdet))  # the arrays, or an error if a status is not OK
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
which both queries share. Each answer is a `Result` with a `value` and a `status`; a
failed answer is NaN with a status that says why, never a plausible wrong number.
`sx.unwrap` returns the values and raises if any status is not `OK`. See
[results and failures](guide/results-and-failures.md).

## See the plan before it runs

A plan depends only on the structure of the queries and the promises, never on the
numbers, so Structax can show it and cost it first. `sx.cost` gives the work of each
stage; `sx.explain` prints the rules chosen, as [how it works](concepts/how-it-works.md)
describes.

```python
import jax.numpy as jnp
import numpy as np

import structax as sx

rng = np.random.default_rng(0)
d, U = rng.uniform(1, 2, 200), rng.standard_normal((200, 5))
K = sx.diag(d, sx.positive_definite) + sx.low_rank(U)
queries = (sx.solve(K, jnp.ones(200)), sx.logdet(K))
print(sx.cost(queries))
print("\n".join(sx.explain(queries, names={K: "K"}, brief=True).splitlines()[:2]))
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
`sx.Limits(form=0)` forbids forming any matrix at all. When no plan fits, Structax
refuses before running anything, and says what would work.

```python
import jax.numpy as jnp
import numpy as np

import structax as sx

rng = np.random.default_rng(0)
d, U = rng.uniform(1, 2, 200), rng.standard_normal((200, 5))
K = sx.diag(d, sx.positive_definite) + sx.low_rank(U)

try:
    sx.plan(sx.solve(K, jnp.ones(200)), limits=sx.Limits(form=0))
except sx.PlanningError as error:
    print(error)
```

```text
cannot answer  solve(K, y)
  at       K
  missing  lu: forming the matrix needs 25 entries; the limit is 0
           woodbury [update K.terms[1]]: unmet Apply
  options  limits=sx.Limits(form=25)
           limits=sx.Limits(form=40000)
           sx.solve(K, y, method=sx.BiCGSTAB())
           sx.solve(K, y, method=sx.Chebyshev())
           sx.solve(K, y, method=sx.FlexibleCG())
           sx.solve(K, y, method=sx.FlexibleGMRES())
           sx.solve(K, y, method=sx.BlockCG())
           sx.solve(K, y, method=sx.BlockGMRES())
           sx.solve(K, y, method=sx.CG())
           sx.solve(K, y, method=sx.MINRES())
           sx.solve(K, y, method=sx.GMRES())
```

The first option admits the 5 × 5 core; the last three solve without forming anything,
by an iteration you name. Structax never switches to an iterative method by itself.

## Reuse a factorization

Queries passed to one `sx.compute` share their work. To reuse a factorization across
calls, `sx.factor` returns the operator already factored for the kinds of query you
name.

```python
import jax
import jax.numpy as jnp
import numpy as np

import structax as sx

jax.config.update("jax_enable_x64", True)
rng = np.random.default_rng(0)
blocks = rng.standard_normal((50, 3, 3))
diagonal = blocks @ blocks.transpose(0, 2, 1) + 6 * np.eye(3)
lower = 0.5 * rng.standard_normal((49, 3, 3))
P = sx.block_tridiagonal(diagonal, lower, sx.positive_definite, upper=None)

with sx.inspect() as report:
    F = sx.factor(P, serve=(sx.solve, sx.logdet))
    y1, y2 = jnp.ones(150), jnp.asarray(rng.standard_normal(150))
    x1 = sx.compute(sx.solve(F, y1))
    x2 = sx.compute(sx.solve(F, y2))
    logdet = sx.compute(sx.logdet(F))

dense = np.asarray(sx.to_dense(P))
np.testing.assert_allclose(x2.value, np.linalg.solve(dense, y2), rtol=1e-10)
np.testing.assert_allclose(logdet.value, np.linalg.slogdet(dense)[1], rtol=1e-12)
print(x1.status_name, x2.status_name, logdet.status_name)
print(len(report.calls), "calls, duplicate factorizations:", report.duplicate_factorizations)
```

```text
OK OK OK
4 calls, duplicate factorizations: ()
```

`sx.inspect()` records every call inside the block; here it confirms that the
factorization ran once. Solves on `F` still measure their backward error against `P` as
written.

## Starting from a dense array

If you already have a dense array, `sx.diagnose_structure` inspects its entries and
suggests builders and promises for you to check before you use them.

```python
import numpy as np

import structax as sx

n = 6
T = 2 * np.eye(n) - np.eye(n, k=1) - np.eye(n, k=-1)
print(sx.diagnose_structure(T))
```

```text
StructureReport(shape=(6, 6), dtype=float64, density=44.4%, bandwidth=(1, 1))
Observed: symmetric, hermitian, positive_definite
Suggestions (check before promising):
  sx.toeplitz(..., sx.positive_definite)
  sx.banded(..., ..., sx.positive_definite)
  sx.dense(..., sx.positive_definite)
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
