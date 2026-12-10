<div align="center">

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="https://nkiyohara.github.io/structax/latest/assets/logo-dark.svg">
  <img alt="Structax" height="56" src="https://nkiyohara.github.io/structax/latest/assets/logo-light.svg">
</picture>

**Write the matrix you mean. Get its solves, log determinants, variances and gradients
at the cost its structure allows, planned once at trace time and never by a silent
dense fallback.**

[![CI](https://github.com/nkiyohara/structax/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/nkiyohara/structax/actions/workflows/ci.yml)
[![Docs](https://github.com/nkiyohara/structax/actions/workflows/docs.yml/badge.svg?branch=main)](https://nkiyohara.github.io/structax/)
[![PyPI](https://img.shields.io/pypi/v/structax)](https://pypi.org/project/structax/)
[![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-257de0)](https://pypi.org/project/structax/)
[![License: Apache-2.0](https://img.shields.io/badge/license-Apache--2.0-257de0)](https://github.com/nkiyohara/structax/blob/main/LICENSE)

**[Documentation](https://nkiyohara.github.io/structax/)** ·
[Get started](https://nkiyohara.github.io/structax/latest/getting-started/) ·
[Examples](https://nkiyohara.github.io/structax/latest/examples/) ·
[API reference](https://nkiyohara.github.io/structax/latest/reference/)

</div>

- **One model, any structure.** Your likelihood code stays the same when the covariance
  changes from a diagonal plus low rank to a Kronecker product to a block-tridiagonal
  matrix; Structax chooses the algorithm for each.
- **No planning cost in the loop.** Under `jax.jit` or `torch.compile`, the plan is made
  once while the function is traced. The compiled program holds the factorizations,
  shared by every quantity you asked for, and nothing else.
- **Gradients you would otherwise derive by hand**, and answers that report a failure
  instead of returning a plausible wrong number.

Structax runs on JAX, PyTorch, and NumPy.

```sh
pip install structax
# For NVIDIA GPUs, install CUDA-enabled JAX alongside Structax:
pip install "jax[cuda12]" structax
```

Structax is in pre-1.0 development: APIs may change between minor versions.

## One model, three structures

The function below asks for K⁻¹y, log det K and the variances diag(K⁻¹) of a Gaussian
model, written as you would write them on paper. The same function then runs on three
covariance matrices that would each take tens of gigabytes to store.

```python
import jax
import jax.numpy as jnp
import numpy as np

import structax as stx

jax.config.update("jax_enable_x64", True)


@jax.jit
@stx.compute
def gaussian_terms(K, y):
    K_inv = stx.inv(K)
    return K_inv @ y, stx.logdet(K), stx.diagonal(K_inv)


def negative_log_likelihood(K, y):
    alpha, logdet, variances = gaussian_terms(K, y)
    return 0.5 * (y @ alpha + logdet + y.size * np.log(2 * np.pi)), variances


rng = np.random.default_rng(0)


def spd(n):
    g = rng.standard_normal((n, n))
    return stx.dense(g @ g.T / n + np.eye(n), stx.positive_definite)


n = 100_000
low_rank = stx.diag(rng.uniform(1, 2, n), stx.positive_definite) + stx.low_rank(
    rng.standard_normal((n, 20))
)  # diag(d) + U Uᵀ
kronecker = stx.kron(spd(300), spd(400))  # A ⊗ B on a 300 × 400 grid
blocks = rng.standard_normal((10_000, 4, 4))
markov = stx.structures.block_tridiagonal(
    blocks @ blocks.transpose(0, 2, 1) + 4 * np.eye(4),
    0.5 * rng.standard_normal((9_999, 4, 4)),
    None,  # upper blocks: the transposes of the lower ones
    stx.positive_definite,
)  # 10,000 time steps of a 4-dimensional state

structures = {"diag + rank 20": low_rank, "300 ⊗ 400": kronecker, "block tridiagonal": markov}
for name, K in structures.items():
    n = K.shape[0]
    y = jnp.asarray(rng.standard_normal(n))
    value, variances = negative_log_likelihood(K, y)
    print(f"{name:18} n = {n:>7,}   dense K = {8e-9 * n**2:>3.0f} GB   nll = {value:.6g}")
```

```text
diag + rank 20     n = 100,000   dense K =  80 GB   nll = 145921
300 ⊗ 400          n = 120,000   dense K = 115 GB   nll = 202735
block tridiagonal  n =  40,000   dense K =  13 GB   nll = 78582.6
```

None of the three matrices is formed. For the diagonal plus low rank, Structax applies
the Woodbury identity and the matrix determinant lemma around one 20 × 20 Cholesky
factor; for the Kronecker product, it factors the 300 × 300 and 400 × 400 factors; for
the block-tridiagonal matrix, it runs one block Cholesky and reads the variances by
selected inversion. The three answers share each factorization, and every solve is
checked against K as written.

| | By hand | With Structax |
|---|---|---|
| Diagonal plus low rank | Woodbury, the determinant lemma, and a separate formula for diag(K⁻¹) | `negative_log_likelihood(K, y)` |
| Kronecker product | An eigendecomposition per factor, and diagonals in the Kronecker basis | The same function |
| Block tridiagonal | A block Cholesky factorization and the selected-inversion recurrence | The same function |
| `jax.grad` | A derivative per structure, derived and tested by hand | `jax.grad`, which reuses the factorizations and never differentiates them |
| A failure | NaN, or a plausible wrong number | A status that says what failed |

`jax.jit` traces `gaussian_terms` once per structure, and Structax plans during the
trace; later calls with new numbers run only the compiled program. The same decorators
stack under `torch.compile` for PyTorch tensors, and a bare `@stx.compute` runs
eagerly on NumPy arrays.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="https://nkiyohara.github.io/structax/latest/figures/plan-dark.svg">
  <img alt="Two queries on one expression, the rule chosen for each, and the work they share" src="https://nkiyohara.github.io/structax/latest/figures/plan-light.svg">
</picture>

## How far it scales

On one NVIDIA RTX 6000 Ada (48 GB) in float64, after compilation, median of 15 calls,
with every check included:

| Problem | Size | Structax | Without structure |
|---|---|---|---|
| Diagonal + rank-50 solve and log determinant | n = 1,000,000 | 36 ms | Out of memory: the dense matrix needs 8 TB |
| Sum of two Kronecker products, solve and log determinant | n = 16,384 | 11 ms | 1,351 ms, dense JAX |
| 2D five-point Laplacian solve | n = 1,000,000 | 3.5 ms, exact, by sine transforms | 141 ms by matrix-free CG |
| Kalman filter, 4 states, `parallel=True` | T = 32,768 | 9.0 ms | 3,891 ms by a sequential scan |

On one CPU core in float64, measured by `uv run python -m benchmarks.run`:

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="https://nkiyohara.github.io/structax/latest/figures/scaling-dark.svg">
  <img alt="Time per call against matrix size for Structax and dense JAX" src="https://nkiyohara.github.io/structax/latest/figures/scaling-light.svg">
</picture>

## When it pays off

| Structax helps when | Plain `jnp.linalg` is enough when |
|---|---|
| n is large enough that an n × n matrix hurts, and you know its structure | the matrix is dense and unstructured, or small |
| you need several quantities of one matrix: solves, log determinants, variances, draws | you need one solve, once |
| you differentiate through log determinants or solves | you never differentiate it |
| the structure changes between experiments | the structure is fixed and you have a tuned routine for it |
| a silent dense fallback or a NaN in a training loop is expensive | an occasional NaN is acceptable |

Structax does not find structure in a dense array; you write it. `stx.suggest_structure`
can suggest some for an array you already have.

## Structures

| You write | The plan | Example |
|---|---|---|
| `diag(d) + low_rank(U)` | Woodbury and the determinant lemma on one small Cholesky factor | [Get started](https://nkiyohara.github.io/structax/latest/getting-started/) |
| `kron(A, B) + low_rank(u)` | Woodbury around a Kronecker product, factoring only the factors and the core | [Gaussian processes](https://nkiyohara.github.io/structax/latest/examples/gaussian-processes/) |
| `structures.block_tridiagonal(diagonal, lower)` | One block Cholesky for the mean, variances, log determinant and a draw | [Kalman smoothing](https://nkiyohara.github.io/structax/latest/examples/kalman-smoothing/) |
| `einsum("ij,kl->ik\|jl", A, B)`, any contraction | The same plans as the structured builders, through one e-graph | [Tensors and networks](https://nkiyohara.github.io/structax/latest/guide/tensors-and-networks/) |
| `sparsity.static_sparse(...)`, `toeplitz(c)`, `structures.hodlr(...)` | Sparse Cholesky, superfast Toeplitz, hierarchical factorizations | [Operators and queries](https://nkiyohara.github.io/structax/latest/guide/operators-and-queries/) |
| `state_space.lti_state_space(...)`, `structures.tensor_train(cores)` | Scans and FFTs for state-space layers; core-by-core tensor-train products | [State-space layers](https://nkiyohara.github.io/structax/latest/examples/state-space-layers/) |

Expressions nest: sums, products, Kronecker products, blocks and inverses of these are
operators too. The [operators guide](https://nkiyohara.github.io/structax/latest/guide/operators-and-queries/) lists every
builder and query.

## Works with

| Library | What you get | Tested |
|---|---|---|
| JAX | The main backend | `jit`, `vmap`, `jvp`, `grad`; float32, float64, complex64, complex128 |
| Flax NNX, Flax Linen, Equinox | Parameter coordinates, Jacobians and Hessians of models as operators | `nnx.jit`, `nnx.value_and_grad`, `jax.jit` over Linen `apply`, `eqx.filter_jit` |
| PyTorch | Tensors, modules and sparse tensors, with derivatives through `torch.autograd` | Eager, autograd, `torch.func.jvp`, `torch.compile` over `@stx.compute` and `Plan.compile()` |
| NumPy / SciPy | An eager NumPy backend, and SciPy sparse matrices in and out | Eager |
| Lineax | Lineax operators in and out, so a Lineax solver can use a Structax plan | `jax.grad` |

CI tests every backend on CPU. CUDA has been verified on GPU for JAX and PyTorch,
except where JAX has no CUDA lowering for `schur` and `hessenberg`: matrix functions of
non-Hermitian operators and Bartels–Stewart Sylvester and Lyapunov solves. TPU is
untested. Install an integration as an extra, as in `pip install "structax[torch]"`;
the extras are `torch`, `flax`, `equinox` and `lineax`. See
[frameworks and backends](https://nkiyohara.github.io/structax/latest/guide/frameworks-and-backends/).

## Domains

| Package | What it answers |
|---|---|
| [`stx.distributions`](https://nkiyohara.github.io/structax/latest/guide/distributions/) | Gaussian and Student-t laws on structured covariances or precisions: densities, draws, conditioning, marginals, KL divergences and Bures–Wasserstein distances |
| [`stx.state_space`](https://nkiyohara.github.io/structax/latest/guide/state-space-and-control/) | Linear-Gaussian state-space models: filtering by a sequential or parallel scan, smoothing, bridges, likelihoods and draws |
| [`stx.riccati`](https://nkiyohara.github.io/structax/latest/guide/state-space-and-control/) | Algebraic Riccati equations, Lyapunov factors and finite-horizon LQR |
| [`stx.curvature`](https://nkiyohara.github.io/structax/latest/guide/curvature/) | K-FAC, EK-FAC, Gauss–Newton, Fisher and BFGS curvature as structured operators |
| [`stx.implicit`](https://nkiyohara.github.io/structax/latest/guide/derivatives/) | Roots, minima and fixed points, differentiated by the implicit function theorem |

## Correctness

- **Plans from rules.** A plan is assembled from 910 small rules, such as
  `(A ⊗ B)⁻¹ = A⁻¹ ⊗ B⁻¹`, Woodbury's identity and a Cholesky factorization.
  `plan.explain()` prints the plan, `plan.cost` its work and `plan.diagram()` its
  program before anything runs.
- **Checked answers.** Every result has a status, and a direct solve is checked against
  K as written. Properties such as `stx.positive_definite` are your promises; a false
  one is reported when the plan's work checks it.
- **Bounded memory.** No matrix larger than your inputs is formed unless you allow it,
  and a plan over your limits is refused before it runs, with the options that would
  work. Structax adds no jitter, truncates nothing, and never switches to an iteration
  on its own.
- **Derivatives of the mathematics.** No factorization or iteration is differentiated,
  except the chosen square-root factor of a sample.
- **Proved identities.** All 910 default rules cite a Lean 4 theorem: 902 cite one of
  the 610 theorems in `lean/`, and 8 cite Mathlib directly. The library has no `sorry`
  and no axioms of its own. For a plan, `interop.lean.prove(plan, root)` writes Lean
  certificates for its exact steps, lists the premises they assume, and reports the
  iterative and randomized steps it leaves to run-time checks.

[![Lean 4: 910/910 rules, 610 theorems](https://img.shields.io/badge/Lean%204-910%2F910%20rules%2C%20610%20theorems-257de0)](https://nkiyohara.github.io/structax/latest/concepts/lean-proofs/)

The [contracts](https://nkiyohara.github.io/structax/latest/concepts/contracts/) state these precisely, and
[Lean proofs](https://nkiyohara.github.io/structax/latest/concepts/lean-proofs/) says what is proved and what is not.

## Inspired by

- [Lineax](https://github.com/patrick-kidger/lineax): Jason Rader, Terry Lyons and
  Patrick Kidger, *Lineax: unified linear solves and linear least-squares in JAX and
  Equinox*, 2023. [arXiv:2311.17283](https://arxiv.org/abs/2311.17283). Promises and
  statuses in Structax follow it.
- [CoLA](https://github.com/wilson-labs/cola): Andres Potapczynski, Marc Finzi, Geoff
  Pleiss and Andrew Gordon Wilson, *CoLA: Exploiting Compositional Structure for
  Automatic and Efficient Numerical Linear Algebra*, NeurIPS 2023.
  [arXiv:2309.03060](https://arxiv.org/abs/2309.03060)
- [GPyTorch](https://gpytorch.ai): Jacob Gardner, Geoff Pleiss, David Bindel, Kilian
  Weinberger and Andrew Gordon Wilson, *GPyTorch: Blackbox Matrix-Matrix Gaussian Process
  Inference with GPU Acceleration*, NeurIPS 2018.
  [arXiv:1809.11165](https://arxiv.org/abs/1809.11165)
- [Linnea](https://github.com/HPAC/linnea): Henrik Barthels, Christos Psarras and Paolo
  Bientinesi, *Linnea: Automatic Generation of Efficient Linear Algebra Programs*, ACM
  TOMS 2021. [doi:10.1145/3446632](https://doi.org/10.1145/3446632)

Each rule that implements a published method cites it, and `plan.explain()` prints the
sources of the rules in a plan.

## Contributing

Contributions are welcome: see [CONTRIBUTING.md](https://github.com/nkiyohara/structax/blob/main/CONTRIBUTING.md).

## License

Apache-2.0.
