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

## Write the matrix you mean

Put the matrix structure and the quantities you need inside `@stx.compute`. Regular
arrays go in, regular arrays come out, and every `stx.*` expression stays inside one
traced boundary:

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
the Woodbury identity, the matrix determinant lemma and `diag(K⁻¹)` around a single
20 × 20 Cholesky factor, shared across all three outputs and reused by `jax.grad`. Every
solve is checked against K as written.

Change `K = ...` inside `@stx.compute` — or pass a structured operator `K` when one
function serves several structures — and Structax re-plans automatically:

| Structure | By hand | With Structax |
|---|---|---|
| `diag(d) + low_rank(U)` | Woodbury, determinant lemma, separate `diag(K⁻¹)` | One `@stx.compute` function |
| `kron(A, B)` | Eigendecompositions per factor, diagonals in the Kronecker basis | Swap `K = ...` |
| `structures.block_tridiagonal(...)` | Block Cholesky and selected-inversion recurrence | Swap `K = ...` |
| `jax.grad` | Hand-derived reverse rules per structure | `jax.grad` reuses the factors |
| A failure | NaN, or a plausible wrong number | `stx.results` reports the status |

The same decorators stack under `torch.compile` for PyTorch tensors, and a bare
`@stx.compute` runs eagerly on NumPy arrays.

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

- **Plans from rules.** A plan is assembled from 921 small rules, such as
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
- **Theorem references.** 915 rules cite a Lean 4 theorem. Of these, 907 cite one of
  the 639 theorems in `lean/`, and 8 cite Mathlib directly. The other six rules
  propose numerical preconditioners. A citation can be a conditional lemma,
  including one that assumes a property is preserved by a transformation.
  The counts measure references only. The library has no `sorry`
  and no axioms of its own. `interop.lean.prove(plan, root)` exports Lean source
  and lists open obligations. Checking the source requires a separate Lean run.
- **Optional checked execution.** With a built Lean project, `interop.lean.plan`
  selects a verified implementation for supported real NumPy diagonal solves
  and products. Dedicated checkers cover selected dense actions and Woodbury
  programs, including a solve and log determinant sharing one factorization.
  Ordinary planning and execution require no Lean installation.

[![Lean 4 library, 639 theorems](https://img.shields.io/badge/Lean%204%20library-639%20theorems-257de0)](https://nkiyohara.github.io/structax/latest/concepts/lean-proofs/)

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
