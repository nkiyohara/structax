# ![](assets/icon-light.svg#only-light){ .hero-icon width="42" height="42" style="vertical-align:-0.24em" }![](assets/icon-dark.svg#only-dark){ .hero-icon width="42" height="42" style="vertical-align:-0.24em" } Structax

Structax is in active pre-1.0 development. APIs may change cleanly between minor versions.

**Structured linear algebra for JAX, planned from the structure of the problem.**

Write a matrix the way you think of it, as a diagonal plus a low-rank term, a Kronecker
product, a sparse pattern or a state-space layer, and ask for what you need: solves, log
determinants, variances, samples. Structax chooses the algorithm from the structure,
shares work between the quantities you ask for together, checks every answer, and
differentiates the mathematics rather than the factorization.

```sh
pip install structax
```

## A first example

```python
import jax
import jax.numpy as jnp
import numpy as np

import structax as stx

jax.config.update("jax_enable_x64", True)
rng = np.random.default_rng(0)
n, k = 100_000, 50
d = rng.uniform(1, 2, n)
U = rng.standard_normal((n, k))
y = jnp.asarray(rng.standard_normal(n))


@jax.jit
def solve_and_logdet(d, U, y):
    K = stx.diag(d, stx.positive_definite) + stx.low_rank(U)  # diag(d) + U Uᵀ
    return stx.compute((stx.solve(K, y), stx.logdet(K)))


x, logdet = solve_and_logdet(d, U, y)
print(x.status_name, logdet.status_name)
```

```text
OK OK
```

??? success "The same by hand, with the Woodbury identity and the matrix determinant lemma"

    ```python
    W = U / d[:, None]
    L = np.linalg.cholesky(np.eye(k) + U.T @ W)
    z = np.linalg.solve(L.T, np.linalg.solve(L, W.T @ y))
    np.testing.assert_allclose(x.value, y / d - W @ z, rtol=1e-10, atol=1e-12)
    np.testing.assert_allclose(logdet.value, np.log(d).sum() + 2 * np.log(np.diag(L)).sum())
    ```

K is 100,000 × 100,000 and would take 80 GB stored densely. Structax plans once when
`jax.jit` traces `solve_and_logdet`, applies the Woodbury identity and the matrix
determinant lemma, factors one 50 × 50 matrix that both answers share, and checks the
solve against K as written.

![Two queries on one expression, the rule chosen for each, and the work they share](figures/plan-light.svg#only-light)
![Two queries on one expression, the rule chosen for each, and the work they share](figures/plan-dark.svg#only-dark)

Change the expression for K, and Structax chooses different rules while the
`stx.compute` call stays the same. With n from 10³ to 10⁶:

![Time per call against matrix size for Structax and dense JAX](figures/scaling-light.svg#only-light)
![Time per call against matrix size for Structax and dense JAX](figures/scaling-dark.svg#only-dark)

## What you get

<div class="grid cards" markdown>

-   **Plans from structure**

    Diagonal, low-rank, Kronecker, banded, sparse, Toeplitz, hierarchical, state-space
    and tensor-train operators, and their sums, products, blocks and inverses.
    [Operators and queries](guide/operators-and-queries.md)

-   **The plan before it runs**

    `stx.explain` prints the rules chosen and `stx.cost` their work. A plan over your
    limits is refused with the options that would work.
    [Planning and limits](guide/planning-and-limits.md)

-   **Checked answers**

    Every result has a status, and a direct solve is checked against the matrix as you
    wrote it. [Results and failures](guide/results-and-failures.md)

-   **Real derivatives**

    `jax.jit`, `jax.grad`, `jax.jvp` and `jax.vmap` work, and the derivative of a solve
    is another solve. [Derivatives](guide/derivatives.md)

-   **Your framework**

    JAX, Flax, Equinox, PyTorch, NumPy, SciPy and Lineax.
    [Frameworks and backends](guide/frameworks-and-backends.md)

-   **Proved identities**

    Every rule cites a Lean 4 theorem, and a plan exports its identities as Lean source.
    [Lean proofs](concepts/lean-proofs.md)

</div>

## Where to start

<div class="grid cards" markdown>

-   **[Get started](getting-started.md)**

    Install, build a matrix, plan and run two queries, read the answers.

-   **[Examples](examples/index.md)**

    Worked problems: Gaussian processes, Kalman smoothing, PDEs, graphs, second-order
    training.

-   **[How it works](concepts/how-it-works.md)**

    From the expression to the program that runs, in five steps.

-   **[API reference](reference/core.md)**

    Every public name.

</div>
