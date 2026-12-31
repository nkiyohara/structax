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
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25662949.svg)](https://doi.org/10.5281/zenodo.25662949)

[Documentation](https://nkiyohara.github.io/structax/) ·
[Get started](https://nkiyohara.github.io/structax/latest/getting-started/) ·
[Examples](https://nkiyohara.github.io/structax/latest/examples/) ·
[API reference](https://nkiyohara.github.io/structax/latest/reference/) ·
[llms.txt](https://nkiyohara.github.io/structax/llms.txt)

</div>

Structax plans and executes solves, log determinants, diagonals of inverses, samples and
exact derivatives for structured linear operators in JAX, PyTorch and NumPy. Operators
compose from diagonal, low-rank, Kronecker, banded, block-tridiagonal, sparse, Toeplitz,
hierarchical, state-space and tensor-network parts, and from sums, products, blocks and
inverses of these. A planner chooses shared factorizations and query-level derivatives
from that structure at trace time under `jax.jit` or `torch.compile`. For
K = diag(d) + U Uᵀ with U of shape n × k, a solve, log det K and diag(K⁻¹) together take
O(n k² + k³) operations and O(n k) storage rather than dense O(n³) / O(n²).

By default a plan forms no matrix with more entries than the largest input array or the
longest vector dimension of the query; requesting a dense result also allows space for
that result. A query with no plan within the limits raises `stx.PlanningError` before
any computation and lists options that fit.

```sh
pip install structax
# For NVIDIA GPUs, install CUDA-enabled JAX alongside Structax:
pip install "jax[cuda12]" structax
```

Structax is in pre-1.0 development. APIs may change between minor versions.

## Example

The operator and queries live inside `@stx.compute`, which takes and returns ordinary
arrays:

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

alpha, logdet, variances = gp_terms(d, U, y)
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

The 100,000 × 100,000 matrix is never formed. During `jax.jit` tracing, Structax plans
Woodbury, the matrix determinant lemma and `diag(K⁻¹)` around one 20 × 20 Cholesky
factor shared by all three outputs and `jax.grad`; `plan.explain()` inspects the chosen
rules before running. With the default `verify_residuals=True`, the solve is checked by
applying K as written. The diagram below illustrates how a solve and a log determinant
share that core factorization.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="https://nkiyohara.github.io/structax/latest/figures/plan-dark.svg">
  <img alt="Solve and log determinant sharing one core factorization" src="https://nkiyohara.github.io/structax/latest/figures/plan-light.svg">
</picture>

## Performance

On one CPU core, a diagonal plus rank-50 solve and log determinant took 1.4 s at
n = 1,000,000, compared with 22 s for dense JAX at n = 16,000 (Structax 0.1.0, float64,
post-compilation median of five calls, two for dense JAX; `uv run python -m benchmarks.scaling`).

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="https://nkiyohara.github.io/structax/latest/figures/scaling-dark.svg">
  <img alt="Time per call against matrix size for Structax and dense JAX" src="https://nkiyohara.github.io/structax/latest/figures/scaling-light.svg">
</picture>

Warm timings below were measured on an NVIDIA GeForce RTX 3090 (24 GB) under
`jax.jit` (JAX 0.12.1 CUDA 12, float64, checkout `783f5729`, Structax 0.6.0, default
`verify_residuals=True`): median of five fresh process medians (15 warm calls each).
JAX LOC gives Structax / hand-written baseline.

| Workload | Structax default (ms) | Same method by hand (ms) | General alternative (ms) | JAX LOC |
|---|---:|---:|---:|---:|
| Kronecker product + noise + rank 16, order 16,384 | 13.101 | 12.985 (Woodbury) | 25.645 (PCG + SLQ) | 3 / 12 |
| Kronecker sum, order 16,384 | 12.382 | 12.325 (Two eigh) | not timed | 2 / 6 |
| Four-state Kalman filter (means, covs, log-lik), 16,384 steps | 11.994 | 3.420 (Parallel scan) | 507.880 (Sequential scan) | 3 / 39 |
| Online Gaussian, 128 updates in 256 dimensions | 12.533 | 5.034 (Potter update) | 46.935 (Full rebuild) | 6 / 11 |
| Diagonal + rank-20 GP NLL + `jax.grad`, order 100,000 | 3.922 | 2.085 (Woodbury + AD) | OOM (80 GB dense) | 9 / 11 |

On the two Kronecker workloads, Structax took 0.5–0.9% longer than hand-written exact
implementations with default residual checks (`verify_residuals=True`), and 2.2–2.3%
longer with `verify_residuals=False` (within process variation on the shared server,
while the hand-written baselines omit residual checks, status tracking and custom AD).
Against general alternatives, Structax was 2.0× faster than PCG + SLQ on the Kronecker
product with an exact log determinant (vs 0.0394% SLQ error), 42.3× faster than a
sequential scan on the full-output Kalman filter, and 3.7× faster than full rebuild on
online updates. On the order-100,000 diagonal plus rank-20 GP log-likelihood and
gradient, where a dense float64 matrix would take 80 GB, Structax ran in 3.922 ms
default (3.623 ms with `verify_residuals=False`, 274 MiB peak) vs 2.085 ms for an
unchecked hand-written Woodbury + AD baseline.

Hand-written unchecked code remained faster on warm parallel filter calls (11.994 ms
checked / 8.749 ms unchecked vs 3.420 ms for a 39-line full-output associative scan,
because Structax retains per-step solve, status and symmetry checks inside the blocked
scan) and on warm online Gaussian updates (12.533 ms checked / 12.542 ms unchecked vs
5.034 ms, ~2.5× due to launch-bound per-step checks and `lax.cond` overhead).

Median default first-call latency (tracing, planning, compilation, initialization and
first run) was 1.5–4.3 s on the four other workloads and 4.7 s on the 16,384-step
filter (2.3 s with `verify_residuals=False`, down ~28.7× from 133.7 s in 0.5.0 and
faster to compile than the 5.6 s hand-written parallel baseline). On CPU PyTorch
2.15/2.16, `torch.compile(fullgraph=True, backend="inductor")` runs 73×–85× faster
than baseline eager on `OnlineGaussian` and `LinearGaussianStateSpace.filter`; because
PyTorch >= 2.15 CUDA wheels require CUDA 13.2 and this RTX 3090 host runs driver 535
(CUDA 12.2), the guide reports legacy eager PyTorch 2.14.1+cu126 separately. See
[RTX 3090 benchmarks](https://nkiyohara.github.io/structax/latest/guide/frameworks-and-backends/#rtx-3090-benchmarks)
for the full JAX and PyTorch tables, checked vs unchecked ratios, peak memory, and
reproduction commands.

## When to use it

Use Structax when a matrix is too large to form densely, its structure is known, and you
need multiple queries or derivatives through them. For a small or unstructured matrix,
`jnp.linalg` or `numpy.linalg` is usually sufficient. Structax does not detect structure
in a dense array; `stx.api.suggest_structure` inspects an array and suggests builders.

| Expression | Plan | Guide |
|---|---|---|
| `diag(d) + low_rank(U)` | Woodbury and determinant lemma on one small Cholesky factor | [Get started](https://nkiyohara.github.io/structax/latest/getting-started/) |
| `kron(A, B) + low_rank(u)` | Woodbury around Kronecker factors | [Gaussian processes](https://nkiyohara.github.io/structax/latest/examples/gaussian-processes/) |
| `structures.block_tridiagonal(...)` | Block Cholesky for mean, variances, logdet and draws | [Kalman smoothing](https://nkiyohara.github.io/structax/latest/examples/kalman-smoothing/) |
| `einsum(...)`, `sparsity.static_sparse(...)`, `toeplitz(c)`, `structures.hodlr(...)` | Contractions, sparse Cholesky, superfast Toeplitz and hierarchical factors | [Operators](https://nkiyohara.github.io/structax/latest/guide/operators-and-queries/) |
| `structures.lti_state_space(...)`, `structures.tensor_train(cores)` | Scans, FFTs and core-by-core tensor-train products | [State-space](https://nkiyohara.github.io/structax/latest/examples/state-space-layers/) |

| Library / Package | Role |
|---|---|
| JAX, Flax NNX, Flax Linen, Equinox | Main backend (`jit`, `vmap`, `jvp`, `grad`, float32/64, complex64/128) and model curvature; JAX has no CUDA lowering for `schur` or `hessenberg`, so those paths require CPU placement |
| PyTorch, NumPy / SciPy, Lineax | Eager, autograd, `torch.compile`, SciPy sparse and Lineax interop (`pip install "structax[torch]"`, `flax`, `equinox`, `lineax`) |
| `stx.distributions`, `stx.state_space`, `stx.riccati`, `stx.curvature`, `stx.implicit` | Structured [distributions](https://nkiyohara.github.io/structax/latest/guide/distributions/), [state space and control](https://nkiyohara.github.io/structax/latest/guide/state-space-and-control/), [curvature](https://nkiyohara.github.io/structax/latest/guide/curvature/) and [implicit differentiation](https://nkiyohara.github.io/structax/latest/guide/derivatives/) |

## Correctness

Plans are assembled from explicit rules without adding jitter, truncation or unrequested
iterative or randomized methods, and plans over `stx.Limits` fail with `stx.PlanningError`
before execution. By default (`verify_residuals=True`), direct square solves check the
backward error against the operator as written. This does not bound the forward error of
an ill-conditioned system. Every answer carries a status: `stx.compute` masks failed
floating-point results with NaN (`errors="raise"` raises `stx.NumericalError`),
`stx.results` returns statuses and diagnostics, and `plan.relied_on` lists unchecked promises.

Use [`stx.certify`](https://nkiyohara.github.io/structax/latest/reference/certification/)
to check a returned solve or action with exact dyadic or vectorized floating-point
bounds. The Lean library contains 868 public theorems, including conditional bounds
for rounding and compensated residuals.

Derivatives differentiate the mathematical query with the same factors rather than through
factorizations or iterations (except the square-root factor of a sample). Optional
experimental Lean 4 checkers (`lean.check`, `lean.plan`) verify supported NumPy plans;
ordinary execution does not require Lean. See
[contracts](https://nkiyohara.github.io/structax/latest/concepts/contracts/),
[residual checks](https://nkiyohara.github.io/structax/latest/guide/results-and-failures/#what-a-solve-checks)
and [Lean proofs](https://nkiyohara.github.io/structax/latest/concepts/lean-proofs/).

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
  doi    = {10.5281/zenodo.25662949},
  year   = {2026},
}
```

Machine-readable metadata is also in [CITATION.cff](https://github.com/nkiyohara/structax/blob/main/CITATION.cff).

## License

Apache-2.0.
