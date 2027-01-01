# ![](assets/icon-light.svg#only-light){ .hero-icon width="42" height="42" style="vertical-align:-0.24em" }![](assets/icon-dark.svg#only-dark){ .hero-icon width="42" height="42" style="vertical-align:-0.24em" } Structax

Structax is structured linear algebra for JAX, PyTorch and NumPy. Write a linear operator
from its structure and state the quantities you need: solves, log determinants, inverse
diagonals, samples and exact derivatives. Structax plans them together while `jax.jit` or
`torch.compile` traces, so the 80 GB dense problem below needs only small core factors:
one $20 \times 20$ Cholesky for the queries, plus a $40 \times 40$ LU for `jax.grad`.

```sh
pip install structax
```

A solve, a log determinant, the precision diagonal $\operatorname{diag}(K^{-1})$ and a
gradient for a $100{,}000 \times 100{,}000$ covariance matrix $K$:

```python
import jax
import structax as stx

jax.config.update("jax_enable_x64", True)


@jax.jit
@stx.compute
def gp_terms(d, U, y):
    K = stx.diag(d, stx.positive_definite) + stx.low_rank(U)  # diag(d) + U Uᵀ
    K_inv = stx.inv(K)
    return K_inv @ y, stx.logdet(K), stx.diagonal(K_inv)


n = 100_000  # dense K would take 80 GB
key = jax.random.key(0)
d = jax.random.uniform(key, (n,), minval=1.0, maxval=2.0)
U = jax.random.normal(jax.random.fold_in(key, 1), (n, 20))
y = jax.random.normal(jax.random.fold_in(key, 2), (n,))

alpha, logdet, precision_diag = gp_terms(d, U, y)
print(f"n = {n:,}  yᵀK⁻¹y = {float(y @ alpha):.2f}  log|K| = {float(logdet):.2f}")


def nll(d, U):
    alpha, logdet, _ = gp_terms(d, U, y)
    return 0.5 * (y @ alpha + logdet)


grad_d, grad_U = jax.grad(nll, argnums=(0, 1))(d, U)
print("grad shapes:", grad_d.shape, grad_U.shape)
```

```text
n = 100,000  yᵀK⁻¹y = 69464.82  log|K| = 38688.98
grad shapes: (100000,) (100000, 20)
```

The dense matrix is never formed. Through the Woodbury identity and the matrix
determinant lemma, a `gp_terms` call computes one $20 \times 20$ Cholesky factor and
shares it across the three outputs. A `jax.grad` call computes the same factor once for
the value and the gradient, plus a $40 \times 40$ LU for the derivative of the log
determinant.
For $U$ of size $n \times k$ the work is $O(n k^2 + k^3)$ and the storage $O(n k)$, rather
than $O(n^3)$ and $O(n^2)$. The diagram shows a solve and a log determinant sharing one
factor.

![Solve and log determinant sharing one core factorization](figures/plan-light.svg#only-light)
![Solve and log determinant sharing one core factorization](figures/plan-dark.svg#only-dark)

A different structure for $K$ gives a different plan for the same queries;
[Get started](getting-started.md#swap-the-structure) shows a Kronecker product and a
block-tridiagonal matrix. To inspect a plan before execution, build it with
[`plan = stx.plan(queries)`](guide/planning-and-limits.md#reading-explain) and call
`plan.explain()`, `plan.cost()`, `plan.diagram()` or `plan.program()`. The same
decorators work under `torch.compile` for PyTorch tensors, as
[frameworks and backends](guide/frameworks-and-backends.md) shows.

## Performance

On one CPU core, a diagonal plus rank-50 solve and log determinant took 1.1 s at
$n = 1{,}000{,}000$, compared with 35 s for dense JAX at $n = 16{,}000$
([measurement details](guide/benchmarks.md#cpu-scaling)).

![Time per call against matrix size for Structax and dense JAX](figures/scaling-light.svg#only-light)
![Time per call against matrix size for Structax and dense JAX](figures/scaling-dark.svg#only-dark)

Warm timings on an NVIDIA GeForce RTX 3090 under `jax.jit`, in float64 with the default
`verify_residuals=True`, are medians of five fresh processes. JAX LOC counts lines of
code, Structax / hand-written.

| Workload | Structax default (ms) | Same method by hand (ms) | General alternative (ms) | JAX LOC |
|---|---:|---:|---:|---:|
| Kronecker product + noise + rank 16, order 16,384 | 13.101 | 12.985 (Woodbury) | 25.645 (PCG + SLQ) | 3 / 12 |
| Kronecker sum, order 16,384 | 12.382 | 12.325 (Two eigh) | not timed | 2 / 6 |
| Four-state Kalman filter (means, covs, log-lik), 16,384 steps | 11.994 | 3.420 (Parallel scan) | 507.880 (Sequential scan) | 3 / 39 |
| Online Gaussian, 128 updates in 256 dimensions | 12.533 | 5.034 (Potter update) | 46.935 (Full rebuild) | 6 / 11 |
| Diagonal + rank-20 GP NLL + `jax.grad`, order 100,000 | 3.922 | 2.085 (Woodbury + AD) | not run (80 GB dense) | 9 / 11 |

On the two Kronecker workloads, Structax took 0.5–0.9% longer than hand-written exact
implementations with default residual checks (`verify_residuals=True`). Against general
alternatives, it was 2.0× faster than PCG + SLQ (with an exact log determinant instead of
a 0.0394% SLQ error), 42.3× faster than a sequential scan on the Kalman filter and 3.7×
faster than full rebuild on online updates.

On the other three workloads, hand-written code without checks is faster (checked /
unchecked / hand-written: 11.994 / 8.749 / 3.420 ms for the filter, 12.533 / 12.542 /
5.034 ms for online updates and 3.922 / 3.623 / 2.085 ms for the GP gradient), while
Structax retains per-step checks and status tracking.

Median first-call latency, including planning and compilation, was 4.7 s on the filter
and 1.5–4.3 s on the other four workloads. See
[RTX 3090 benchmarks](guide/benchmarks.md#rtx-3090-benchmarks)
for provenance, unchecked timings, PyTorch results and reproduction commands.

## When to use it

Structax is intended for matrices too large to form densely whose structure is known,
for computing several quantities of one matrix (solves, log determinants, variances,
draws), and for differentiating through them. For a small or unstructured dense matrix,
or a single solve, `jnp.linalg` or `numpy.linalg` is usually sufficient.

Operators compose from diagonal, low-rank, Kronecker, banded, block-tridiagonal, sparse,
Toeplitz, hierarchical, state-space and tensor-network parts, and from sums, products,
blocks and inverses of these. Structax does not detect structure in a dense array.
[`stx.api.suggest_structure`](getting-started.md#starting-from-a-dense-array) inspects an
existing array and suggests builders and promises to check.

## Limits and correctness

By default a plan forms no matrix with more entries than the largest input array or the
longest vector dimension of the query; requesting a dense result also allows space for
that result. A query with no plan within the limits raises `stx.PlanningError` before
any computation and lists options that fit.

With the default `verify_residuals=True`, a direct square solve is checked by applying
$K$ as written, as defined in
[residual checks](guide/results-and-failures.md#what-a-solve-checks). Use
[`stx.certify`](reference/certification.md) to check a returned solve or action with
exact dyadic or vectorized floating-point bounds.

Structax is in pre-1.0 development. APIs may change between minor versions; see the
[migration guide](guide/migration.md).

## Documentation

- [Get started](getting-started.md): the terms of a Gaussian likelihood for three
  structured covariance matrices, their derivatives, and the plan Structax chose.
- [Examples](examples/index.md): Gaussian processes, Kalman smoothing, PDEs, graphs and
  second-order training.
- [Operators and queries](guide/operators-and-queries.md) and
  [tensors and networks](guide/tensors-and-networks.md): the builders, queries and
  contractions.
- [Planning and limits](guide/planning-and-limits.md): `plan.explain()`,
  `plan.cost()`, `plan.diagram()`, `plan.program()` and the limits on formed matrices
  and work.
- [Derivatives](guide/derivatives.md) and
  [results and failures](guide/results-and-failures.md): derivative plans, statuses and
  the residual checks.
- [Distributions](guide/distributions.md) and
  [state space and control](guide/state-space-and-control.md): Gaussian and Student-t
  models, state-space models and Riccati equations.
- [Frameworks and backends](guide/frameworks-and-backends.md) and
  [benchmarks](guide/benchmarks.md): the JAX, PyTorch and NumPy integrations, and the
  timings with their provenance.
- [Contracts](concepts/contracts.md), [how it works](concepts/how-it-works.md) and
  [Lean proofs](concepts/lean-proofs.md): the guarantees, the planner, and the
  experimental Lean 4 verification of supported programs.
- [API reference](reference/index.md): the public names, page by page.
- [llms.txt](llms.txt): a plain-text summary of this version for coding agents.
