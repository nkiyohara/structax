<div align="center">

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="https://nkiyohara.github.io/structax/latest/assets/logo-dark.svg">
  <img alt="Structax" height="56" src="https://nkiyohara.github.io/structax/latest/assets/logo-light.svg">
</picture>

[![CI](https://github.com/nkiyohara/structax/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/nkiyohara/structax/actions/workflows/ci.yml)
[![Docs](https://github.com/nkiyohara/structax/actions/workflows/docs.yml/badge.svg?branch=main)](https://nkiyohara.github.io/structax/)
[![PyPI](https://img.shields.io/pypi/v/structax)](https://pypi.org/project/structax/)
[![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-257de0)](https://pypi.org/project/structax/)
[![License: Apache-2.0](https://img.shields.io/badge/license-Apache--2.0-257de0)](https://github.com/nkiyohara/structax/blob/main/LICENSE)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25662948.svg)](https://doi.org/10.5281/zenodo.25662948)

[Documentation](https://nkiyohara.github.io/structax/) ·
[Get started](https://nkiyohara.github.io/structax/latest/getting-started/) ·
[Examples](https://nkiyohara.github.io/structax/latest/examples/) ·
[API reference](https://nkiyohara.github.io/structax/latest/reference/) ·
[llms.txt](https://nkiyohara.github.io/structax/llms.txt)

</div>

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

The dense matrix is never formed: the three queries share one 20 × 20 Cholesky factor.
A `jax.grad` call computes that factor once for the value and the gradient, plus a
40 × 40 LU for the derivative of the log determinant.
[`stx.plan`](https://nkiyohara.github.io/structax/latest/guide/planning-and-limits/#reading-explain)
shows the chosen rules before anything runs.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="https://nkiyohara.github.io/structax/latest/figures/plan-dark.svg">
  <img alt="Solve and log determinant sharing one core factorization" src="https://nkiyohara.github.io/structax/latest/figures/plan-light.svg">
</picture>

## Direct calls and decorated functions

The example above decorates a function that builds the queries. `stx.compute` also takes
the queries themselves, one at a time or several together:

```python
import numpy as np
import structax as stx

d = np.array([1.0, 2.0, 4.0])
U = np.ones((3, 1))
y = np.array([1.0, 2.0, 3.0])
K = stx.diag(d, stx.positive_definite) + stx.low_rank(U)

x = stx.compute(stx.inv(K) @ y)
print(x.round(4))

x, logdet = stx.compute((stx.inv(K) @ y, stx.logdet(K)))  # planned together
print(f"{logdet:.4f}")
```

```text
[0.  0.5 0.5]
3.0910
```

| Style | Suited to |
|---|---|
| `stx.compute(query)`, `stx.compute((q1, q2))` | One-off queries, notebooks, and queries chosen at run time |
| `@stx.compute` | Functions called repeatedly, such as a loss in a training loop: call `.explain(...)` on the decorated function to see its plan, and compile it with `jax.jit` |

Both styles use the same planner and work with `jax.jit` and `jax.grad`. The function that
`jax.jit` returns has no `.explain`, so keep the decorated function under its own name if
you want both: `fast_terms = jax.jit(terms)`. Queries share factors only within one call,
so pass related queries together.
[Get started](https://nkiyohara.github.io/structax/latest/getting-started/#direct-calls) shows both.

## What is Structax?

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="https://nkiyohara.github.io/structax/latest/figures/stack-dark.svg">
  <img alt="The layers of Structax between applications and the JAX, PyTorch and NumPy backends" src="https://nkiyohara.github.io/structax/latest/figures/stack-light.svg">
</picture>

| Layer | Role |
|---|---|
| [Operators and queries](https://nkiyohara.github.io/structax/latest/guide/operators-and-queries/) | Build a matrix from diagonal, low-rank, Kronecker, block-tridiagonal, sparse, Toeplitz and other parts, and state the quantities you need |
| [Query planner](https://nkiyohara.github.io/structax/latest/guide/planning-and-limits/) | Choose algebraic rules for all queries together and share factors between them |
| [Exact derivatives](https://nkiyohara.github.io/structax/latest/guide/derivatives/) | Differentiate the mathematical query in JAX and PyTorch, reusing its factors |
| [Safety and verification](https://nkiyohara.github.io/structax/latest/concepts/contracts/) | Bound formed matrices with `stx.Limits`, check solves with `verify_residuals`, and optionally bound errors with `stx.certify` or check NumPy plans in Lean 4 |

Structax suits matrices that are too large to form and whose structure is known. For a
small or unstructured matrix, `jnp.linalg` or `numpy.linalg` is usually sufficient.
Structax does not detect structure in a dense array;
[`stx.api.suggest_structure`](https://nkiyohara.github.io/structax/latest/getting-started/#starting-from-a-dense-array)
inspects one and suggests builders.

## Examples

<table>
<tr>
<td align="center">

[<picture><source media="(prefers-color-scheme: dark)" srcset="https://nkiyohara.github.io/structax/latest/figures/examples/gp-hypers-posterior-dark.svg"><img alt="Random-feature GP fitted by L-BFGS on 10,000 points" src="https://nkiyohara.github.io/structax/latest/figures/examples/gp-hypers-posterior-light.svg" width="260"></picture><br>Gaussian processes](https://nkiyohara.github.io/structax/latest/examples/gp-hyperparameters/)

</td>
<td align="center">

[<picture><source media="(prefers-color-scheme: dark)" srcset="https://nkiyohara.github.io/structax/latest/figures/examples/state-space-gp-posterior-dark.svg"><img alt="Matérn-3/2 posterior from the state-space smoother" src="https://nkiyohara.github.io/structax/latest/figures/examples/state-space-gp-posterior-light.svg" width="260"></picture><br>State-space GPs & Kalman smoothing](https://nkiyohara.github.io/structax/latest/examples/state-space-gp/)

</td>
<td align="center">

[<picture><source media="(prefers-color-scheme: dark)" srcset="https://nkiyohara.github.io/structax/latest/figures/examples/laplace-predictive-dark.svg"><img alt="Laplace predictive uncertainty of a trained tanh network" src="https://nkiyohara.github.io/structax/latest/figures/examples/laplace-predictive-light.svg" width="260"></picture><br>Neural network uncertainty](https://nkiyohara.github.io/structax/latest/examples/laplace-uncertainty/)

</td>
</tr>
<tr>
<td align="center">

[<picture><source media="(prefers-color-scheme: dark)" srcset="https://nkiyohara.github.io/structax/latest/figures/examples/graphs-heat-dark.svg"><img alt="Shortcuts carry heat across the grid at once" src="https://nkiyohara.github.io/structax/latest/figures/examples/graphs-heat-light.svg" width="260"></picture><br>Diffusion on graphs](https://nkiyohara.github.io/structax/latest/examples/graphs/)

</td>
<td align="center">

[<picture><source media="(prefers-color-scheme: dark)" srcset="https://nkiyohara.github.io/structax/latest/figures/examples/second-order-loss-dark.svg"><img alt="Matrix-free Gauss–Newton against Adam" src="https://nkiyohara.github.io/structax/latest/figures/examples/second-order-loss-light.svg" width="260"></picture><br>Second-order training](https://nkiyohara.github.io/structax/latest/examples/second-order-training/)

</td>
<td align="center">

[<picture><source media="(prefers-color-scheme: dark)" srcset="https://nkiyohara.github.io/structax/latest/figures/examples/bures-geodesic-dark.svg"><img alt="The Bures–Wasserstein geodesic between two Gaussians" src="https://nkiyohara.github.io/structax/latest/figures/examples/bures-geodesic-light.svg" width="260"></picture><br>Optimal transport & geometry](https://nkiyohara.github.io/structax/latest/examples/optimal-transport-bures/)

</td>
</tr>
</table>

See [all 25 examples](https://nkiyohara.github.io/structax/latest/examples/), each a notebook that opens in Colab.

## Performance

On one CPU core, a diagonal plus rank-50 solve and log determinant took 1.1 s at
n = 1,000,000, compared with 35 s for dense JAX at n = 16,000
([measurement details](https://nkiyohara.github.io/structax/latest/guide/benchmarks/#cpu-scaling)).

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="https://nkiyohara.github.io/structax/latest/figures/scaling-dark.svg">
  <img alt="Time per call against matrix size for Structax and dense JAX" src="https://nkiyohara.github.io/structax/latest/figures/scaling-light.svg">
</picture>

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
[RTX 3090 benchmarks](https://nkiyohara.github.io/structax/latest/guide/benchmarks/#rtx-3090-benchmarks)
for timings without residual checks, first-call latency, legacy PyTorch results and
reproduction commands.

## Guarantees

A query with no plan within `stx.Limits` raises `stx.PlanningError` before any
computation, so Structax never forms a larger dense matrix silently, and it adds no jitter
or truncation. Direct square solves check their backward error by default
(`verify_residuals=True`), and every result has an explicit status. Backward error alone
does not bound the forward error; [`stx.certify`](https://nkiyohara.github.io/structax/latest/reference/certification/)
checks a returned solve or action with exact dyadic or vectorized floating-point error
bounds. Optional experimental Lean 4 checkers verify supported NumPy plans, and ordinary
execution needs no Lean. See
[contracts](https://nkiyohara.github.io/structax/latest/concepts/contracts/),
[residual checks](https://nkiyohara.github.io/structax/latest/guide/results-and-failures/#what-a-solve-checks)
and [Lean proofs](https://nkiyohara.github.io/structax/latest/concepts/lean-proofs/).

## Ecosystem

| Use with | Support |
|---|---|
| JAX, Flax, Equinox | `jit`, `vmap`, `jvp` and `grad`; on NVIDIA GPUs, `pip install "jax[cuda12]" structax` |
| PyTorch, NumPy, SciPy, Lineax | Autograd and `torch.compile`, eager NumPy, SciPy sparse matrices and Lineax operators; see [frameworks and backends](https://nkiyohara.github.io/structax/latest/guide/frameworks-and-backends/) |
| Domain modules | [Distributions](https://nkiyohara.github.io/structax/latest/guide/distributions/), [state space and control](https://nkiyohara.github.io/structax/latest/guide/state-space-and-control/), [curvature](https://nkiyohara.github.io/structax/latest/guide/curvature/) and [implicit differentiation](https://nkiyohara.github.io/structax/latest/guide/derivatives/) |

## Related work

- [Lineax](https://github.com/patrick-kidger/lineax) ([arXiv:2311.17283](https://arxiv.org/abs/2311.17283)): unified linear solves in JAX/Equinox; Structax promises and statuses follow it.
- [CoLA](https://github.com/wilson-labs/cola) ([arXiv:2309.03060](https://arxiv.org/abs/2309.03060)): compositional structure for automatic numerical linear algebra.
- [GPyTorch](https://gpytorch.ai) ([arXiv:1809.11165](https://arxiv.org/abs/1809.11165)): blackbox matrix-matrix Gaussian process inference on GPUs.
- [Linnea](https://github.com/HPAC/linnea) ([doi:10.1145/3446632](https://doi.org/10.1145/3446632)): automatic generation of linear algebra programs.

## Contributing

Contributions are welcome. See [CONTRIBUTING.md](https://github.com/nkiyohara/structax/blob/main/CONTRIBUTING.md).

## Citing Structax

If Structax is useful in your research, please consider citing it:

```bibtex
@software{kiyohara_structax,
  author = {Kiyohara, Naoki},
  title  = {Structax},
  url    = {https://github.com/nkiyohara/structax},
  doi    = {10.5281/zenodo.25662948},
  year   = {2027},
}
```

Machine-readable metadata is also in [CITATION.cff](https://github.com/nkiyohara/structax/blob/main/CITATION.cff).

## License

Apache-2.0.

Structax is pre-1.0, and APIs may change between minor versions; see the
[migration guide](https://nkiyohara.github.io/structax/latest/guide/migration/).
