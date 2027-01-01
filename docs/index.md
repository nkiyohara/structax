# ![](assets/icon-light.svg#only-light){ .hero-icon width="42" height="42" style="vertical-align:-0.24em" }![](assets/icon-dark.svg#only-dark){ .hero-icon width="42" height="42" style="vertical-align:-0.24em" } Structax

Structax is structured linear algebra for JAX, PyTorch and NumPy. Describe a matrix from
its structure and ask for solves, log determinants, inverse diagonals, samples and exact
derivatives. Structax plans them together, so the 80 GB dense problem below reduces to
small shared factors.

```sh
pip install structax
```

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

The dense matrix is never formed: the three queries share one $20 \times 20$ Cholesky factor.
A `jax.grad` call computes that factor once for the value and the gradient, plus a
$40 \times 40$ LU for the derivative of the log determinant.
[`stx.plan`](guide/planning-and-limits.md#reading-explain)
shows the chosen rules before anything runs.

![Solve and log determinant sharing one core factorization](figures/plan-light.svg#only-light)
![Solve and log determinant sharing one core factorization](figures/plan-dark.svg#only-dark)

## What is Structax?

![The layers of Structax between applications and the JAX, PyTorch and NumPy backends](figures/stack-light.svg#only-light)
![The layers of Structax between applications and the JAX, PyTorch and NumPy backends](figures/stack-dark.svg#only-dark)

| Layer | Role |
|---|---|
| [Operators and queries](guide/operators-and-queries.md) | Build a matrix from diagonal, low-rank, Kronecker, block-tridiagonal, sparse, Toeplitz and other parts, and state the quantities you need |
| [Query planner](guide/planning-and-limits.md) | Choose algebraic rules for all queries together and share factors between them |
| [Exact derivatives](guide/derivatives.md) | Differentiate the mathematical query in JAX and PyTorch, reusing its factors |
| [Safety and verification](concepts/contracts.md) | Bound formed matrices with `stx.Limits`, check solves with `verify_residuals`, and optionally bound errors with `stx.certify` or check NumPy plans in Lean 4 |

Structax suits matrices that are too large to form and whose structure is known. For a
small or unstructured matrix, `jnp.linalg` or `numpy.linalg` is usually sufficient.
Structax does not detect structure in a dense array;
[`stx.api.suggest_structure`](getting-started.md#starting-from-a-dense-array)
inspects one and suggests builders.

## Examples

<table class="showcase" markdown>
<tr markdown>
<td markdown>[![Random-feature GP fitted by L-BFGS on 10,000 points](figures/examples/gp-hypers-posterior-light.svg#only-light)![Random-feature GP fitted by L-BFGS on 10,000 points](figures/examples/gp-hypers-posterior-dark.svg#only-dark)Gaussian processes](examples/gp-hyperparameters.md)</td>
<td markdown>[![Matérn-3/2 posterior from the state-space smoother](figures/examples/state-space-gp-posterior-light.svg#only-light)![Matérn-3/2 posterior from the state-space smoother](figures/examples/state-space-gp-posterior-dark.svg#only-dark)State-space GPs & Kalman smoothing](examples/state-space-gp.md)</td>
<td markdown>[![Laplace predictive uncertainty of a trained tanh network](figures/examples/laplace-predictive-light.svg#only-light)![Laplace predictive uncertainty of a trained tanh network](figures/examples/laplace-predictive-dark.svg#only-dark)Neural network uncertainty](examples/laplace-uncertainty.md)</td>
</tr>
<tr markdown>
<td markdown>[![Shortcuts carry heat across the grid at once](figures/examples/graphs-heat-light.svg#only-light)![Shortcuts carry heat across the grid at once](figures/examples/graphs-heat-dark.svg#only-dark)Diffusion on graphs](examples/graphs.md)</td>
<td markdown>[![Matrix-free Gauss–Newton against Adam](figures/examples/second-order-loss-light.svg#only-light)![Matrix-free Gauss–Newton against Adam](figures/examples/second-order-loss-dark.svg#only-dark)Second-order training](examples/second-order-training.md)</td>
<td markdown>[![The Bures–Wasserstein geodesic between two Gaussians](figures/examples/bures-geodesic-light.svg#only-light)![The Bures–Wasserstein geodesic between two Gaussians](figures/examples/bures-geodesic-dark.svg#only-dark)Optimal transport & geometry](examples/optimal-transport-bures.md)</td>
</tr>
</table>

See [all 25 examples](examples/index.md), each a notebook that opens in Colab.

## Performance

On one CPU core, a diagonal plus rank-50 solve and log determinant took 1.1 s at
$n = 1{,}000{,}000$, compared with 35 s for dense JAX at $n = 16{,}000$
([measurement details](guide/benchmarks.md#cpu-scaling)).

![Time per call against matrix size for Structax and dense JAX](figures/scaling-light.svg#only-light)
![Time per call against matrix size for Structax and dense JAX](figures/scaling-dark.svg#only-dark)

We timed commit `3c1d0ff6` on an NVIDIA GeForce RTX 3090 with JAX 0.12.1 and CUDA 12.
Warm times are medians across five fresh processes using `jax.jit` and float64.
Structax uses `verify_residuals=True`. JAX LOC compares the lines of calling code
using Structax with those in the hand-written baseline.

| Workload | Structax default (ms) | Same method by hand (ms) | General alternative (ms) | JAX LOC |
|---|---:|---:|---:|---:|
| Kronecker product + noise + rank 16, order 16,384 | 13.115 | 13.044 (Woodbury) | 25.965 (PCG + SLQ) | 3 / 12 |
| Kronecker sum, order 16,384 | 12.446 | 12.332 (Two eigh) | not timed | 2 / 6 |
| Four-state Kalman filter (means, covs, log-lik), 16,384 steps | 12.225 | 3.870 (Parallel scan) | 507.575 (Sequential scan) | 3 / 39 |
| Online Gaussian, 128 updates in 256 dimensions | 12.910 | 5.132 (Potter update) | 46.859 (Full rebuild) | 6 / 11 |
| Diagonal + rank-20 GP NLL + `jax.grad`, order 100,000 | 3.941 | 2.024 (Woodbury + AD) | not run (80 GB dense) | 9 / 11 |

On the two Kronecker workloads, Structax took 0.5–0.9% longer than hand-written exact
implementations with default residual checks (`verify_residuals=True`). Structax was
2.0× faster than PCG + SLQ (exact log determinant vs. 0.0394% SLQ error),
41.5× faster than a sequential scan on the Kalman filter and 3.6× faster than full
rebuild on online updates.

The hand-written parallel scan, Potter update and GP gradient were faster than
Structax. They omit its status checks. See the
[RTX 3090 benchmarks](guide/benchmarks.md#rtx-3090-benchmarks)
for timings without residual checks, first-call latency, legacy PyTorch results and
reproduction commands.

## Guarantees

A query with no plan within `stx.Limits` raises `stx.PlanningError` before any
computation, so Structax never forms a larger dense matrix silently, and it adds no jitter
or truncation. Direct square solves check their backward error by default
(`verify_residuals=True`), and every result has an explicit status. Backward error alone
does not bound the forward error; [`stx.certify`](reference/certification.md)
checks a returned solve or action with exact dyadic or vectorized floating-point error
bounds. Optional experimental Lean 4 checkers verify supported NumPy plans, and ordinary
execution needs no Lean. See
[contracts](concepts/contracts.md),
[residual checks](guide/results-and-failures.md#what-a-solve-checks)
and [Lean proofs](concepts/lean-proofs.md).

## Ecosystem

| Use with | Support |
|---|---|
| JAX, Flax, Equinox | `jit`, `vmap`, `jvp` and `grad`; on NVIDIA GPUs, `pip install "jax[cuda12]" structax` |
| PyTorch, NumPy, SciPy, Lineax | Autograd and `torch.compile`, eager NumPy, SciPy sparse matrices and Lineax operators; see [frameworks and backends](guide/frameworks-and-backends.md) |
| Domain modules | [Distributions](guide/distributions.md), [state space and control](guide/state-space-and-control.md), [curvature](guide/curvature.md) and [implicit differentiation](guide/derivatives.md) |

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

Structax is pre-1.0, and APIs may change between minor versions; see the
[migration guide](guide/migration.md).
