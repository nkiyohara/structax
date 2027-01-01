# Benchmarks

Structax is timed against dense JAX on one CPU core, and against hand-written
implementations of five workloads on an NVIDIA RTX 3090. Each section states the commit,
the hardware and the software versions that produced its numbers, and the command that
reproduces them. The raw results are in
[`benchmarks/results`](https://github.com/nkiyohara/structax/tree/main/benchmarks/results).

## CPU scaling

The benchmark computes a solve and the log determinant of a diagonal plus rank-50 matrix
in float64 under `jax.jit`. Dense JAX forms the matrix and factors it with Cholesky.

![Time per call against matrix size for Structax and dense JAX](../figures/scaling-light.svg#only-light)
![Time per call against matrix size for Structax and dense JAX](../figures/scaling-dark.svg#only-dark)

| n | Structax (ms) | Dense JAX (ms) |
|---:|---:|---:|
| 1,000 | 1.0 | 15.4 |
| 2,000 | not timed | 125.7 |
| 3,000 | 1.6 | not timed |
| 4,000 | not timed | 754.1 |
| 8,000 | not timed | 4,954.0 |
| 10,000 | 5.1 | not timed |
| 16,000 | not timed | 34,545.0 |
| 30,000 | 19.3 | not timed |
| 100,000 | 103.1 | not timed |
| 300,000 | 306.6 | not timed |
| 1,000,000 | 1,068.0 | not timed |

Each time is the median of five calls after compilation, or of two for dense JAX. The
calls ran on one core of an AMD EPYC 7402P with single-threaded BLAS and XLA, on a
Slurm node shared with other jobs. The checkout at
`b30340437c43cb7b7566b9397690f3d5e9760503` reports Structax 0.6.0 (pre-0.7.0 development
branch) and ran with JAX 0.12.1 and Python 3.13.18. The
[raw results](https://github.com/nkiyohara/structax/blob/main/benchmarks/results/cpu_scaling.json)
record these settings with the unrounded times.

Reproduce them on a Slurm cluster, or omit the `srun` prefix on another machine:

```sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 JAX_PLATFORMS=cpu
export XLA_FLAGS="--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1"
srun -c 1 --mem=32G -t 00:30:00 uv run python -m benchmarks.scaling \
  --json benchmarks/results/cpu_scaling.json --svg docs/figures/scaling.svg
uv run python -m benchmarks.figure  # the light and dark variants
```

## RTX 3090 benchmarks

We ran commit `3c1d0ff634c00417ae5fa71b612a68b86d694865` on NVIDIA GeForce
RTX 3090 cards (24 GB each) in float64 with Python 3.13.7 and CUDA toolkit
12.6.68. This pre-0.8 checkout reports Structax 0.7.0. The JAX runs used
JAX 0.12.1 and CUDA runtime 12.9, pinned in `benchmarks/gpu-jax-cu12.txt`.

!!! note "The PyTorch CUDA results use a legacy version"

    The eager timings and capture attempts use PyTorch 2.14.1+cu126, below the
    supported minimum of 2.15. Driver 535.183.01 on the benchmark host reports a
    maximum CUDA version of 12.2. The PyTorch >= 2.15 wheels require CUDA 13.2, so we
    deferred compiled PyTorch GPU benchmarks to v0.9 on a CUDA 13.2 host. See the
    [CPU benchmarks](#pytorch-inductor-on-cpu) for supported PyTorch versions.

The [raw JSON lines](https://github.com/nkiyohara/structax/blob/main/benchmarks/results/rtx3090.jsonl)
record `structax_version` and exact `commit` SHA in every row, use index zero for
Structax and number the baselines in table order.

### How the calls were timed

Each row uses five fresh Python processes on the same seeded inputs. For each
workload we ran the methods in table order once per round for five rounds.
Within a process the first call includes tracing, planning, compilation where
applicable, library initialization and one execution. We timed the next 15
calls separately, waiting for `jax.block_until_ready` or
`torch.cuda.synchronize` on every call. Inputs were already on the GPU.

**Warm ms is the median of five process medians.** First ms is the median
of the five first calls. Peak MiB and each error are the largest observed
across the five processes. The JSON lines retain all five samples per row.
These are descriptive measurements on a shared server. Process variation
can exceed a small difference between methods.

JAX peak is the device allocator's process high-water mark
(`memory_stats()["peak_bytes_in_use"]`) including the first call, with
preallocation disabled. PyTorch resets peak statistics after the first call
and reports `max_memory_allocated()` over warm calls. Both include live inputs.
The counters cover different intervals and exclude some driver and library
allocations. Compare memory within a backend. Reference computations ran
after measuring timing and memory.

### How the errors are defined

The Kronecker error columns give the relative residual
$\lVert Kx-b\rVert_2/\lVert b\rVert_2$ followed by relative log determinant error. We
apply the operator without assembling it.

The product reference uses the determinant lemma in the shifted eigenbasis for Structax
and the exact Structax answer for SLQ. The sum reference uses eigenvalues alone.

Filter errors compare all three outputs (filtered means, filtered covariances and exact
marginal log-likelihood) in relative norm against the full-output sequential filter.
Stream errors compare the entire array of means in relative Frobenius norm with prefix
rebuild. The JAX stream reference solves all zero-padded prefix systems in a batch after
timing.

Grad errors report relative NLL value error followed by the maximum relative gradient
error across $(\nabla_d \mathcal{L}, \nabla_U \mathcal{L})$ against an independent
analytical Woodbury gradient reference.

Verify denotes `verify_residuals`.

### Results

#### JAX CUDA with `jax.jit`

| Workload | Method | Verify | Warm ms | First ms | Peak MiB | Relative error | JAX LOC |
|---|---|---|---:|---:|---:|---|---:|
| product | Structax | True | 13.115 | 4224.8 | 148.625 | 3.04e-15, 0 | 3 |
| product | Structax | False | 13.241 | 3364.3 | 148.625 | 3.04e-15, 0 | 3 |
| product | Woodbury | n/a | 13.044 | 3394.5 | 132.500 | 3.04e-15, 0 | 12 |
| product | PCG + SLQ | n/a | 25.965 | 4753.7 | 150.380 | 9.72e-16, 3.94e-4 | 41 |
| sum | Structax | True | 12.446 | 4198.3 | 288.501 | 2.53e-15, 0 | 2 |
| sum | Structax | False | 12.623 | 3521.0 | 256.501 | 2.53e-15, 0 | 2 |
| sum | eigh | n/a | 12.332 | 2865.4 | 128.500 | 2.53e-15, 0 | 6 |
| filter | Structax | True | 12.225 | 4767.7 | 256.126 | 4.12e-16, 2.45e-16, 0 | 3 |
| filter | Structax | False | 7.014 | 2212.0 | 256.126 | 4.12e-16, 2.45e-16, 0 | 3 |
| filter | Sequential | n/a | 507.575 | 1139.3 | 256.126 | 0, 0, 0 | 15 |
| filter | Parallel | n/a | 3.870 | 5646.4 | 256.126 | 4.23e-16, 4.73e-16, 0 | 39 |
| stream | Structax | True | 12.910 | 1501.1 | 192.751 | 1.10e-15 | 6 |
| stream | Structax | False | 12.297 | 1480.1 | 192.751 | 1.10e-15 | 6 |
| stream | Root update | n/a | 5.132 | 377.2 | 144.753 | 1.11e-15 | 11 |
| stream | Rebuild | n/a | 46.859 | 2701.5 | 129.251 | 6.39e-16 | 7 |
| grad | Structax | True | 3.941 | 3669.9 | 274.000 | 0, 3.63e-16 | 9 |
| grad | Structax | False | 3.603 | 3221.0 | 274.000 | 0, 3.97e-16 | 9 |
| grad | Woodbury + AD | n/a | 2.024 | 1803.2 | 274.000 | 0, 7.68e-16 | 11 |

#### PyTorch Inductor on CPU

On supported PyTorch 2.15 and 2.16 (verified on CPU in CI and on Slurm float64
benchmarks), `torch.compile(fullgraph=True, backend="inductor")` captures `product`,
`sum`, `LinearGaussianStateSpace.filter`, `OnlineFilter.step`, and `OnlineGaussian`
updates in a single graph with zero graph breaks. Warm execution is 48×–51× faster than
same-revision eager at small problem sizes:

| Problem | Eager (ms) | Inductor (ms) | Speedup |
|---|---:|---:|---:|
| Dense `OnlineGaussian`, `n=16, m=4` | 7.702 | 0.159 | 48.4× |
| Sequential `LinearGaussianStateSpace.filter`, `T=16` | 72.740 | 1.428 | 50.9× |

#### PyTorch CUDA eager (legacy)

| Workload | Method | Verify | Warm ms | First ms | Peak MiB | Relative error | JAX LOC |
|---|---|---|---:|---:|---:|---|---:|
| product | Structax | True | 22.131 | 2123.7 | 16.426 | 3.00e-15, 0 | 3 |
| product | Structax | False | 19.263 | 2076.4 | 16.286 | 3.00e-15, 0 | 3 |
| product | Woodbury | n/a | 13.147 | 199.1 | 19.377 | 3.04e-15, 0 | 12 |
| product | PCG + SLQ | n/a | 36.101 | 296.4 | 43.522 | 9.66e-16, 3.94e-4 | 41 |
| sum | Structax | True | 18.633 | 1550.5 | 11.499 | 2.51e-15, 0 | 2 |
| sum | Structax | False | 16.214 | 1597.3 | 11.398 | 2.51e-15, 0 | 2 |
| sum | eigh | n/a | 12.085 | 140.7 | 9.628 | 2.53e-15, 0 | 6 |
| filter | Structax | True | 793.046 | 4268.0 | 107.731 | 5.01e-16, 1.72e-16, 1.43e-16 | 3 |
| filter | Structax | False | 281.200 | 3529.3 | 107.731 | 5.01e-16, 1.72e-16, 1.43e-16 | 3 |
| filter | Sequential | n/a | 4074.389 | 4682.7 | 34.879 | 0, 0, 0 | 15 |
| filter | Parallel | n/a | 50.493 | 1578.2 | 52.127 | 5.12e-16, 3.16e-16, 0 | 39 |
| stream | Structax | True | 678.322 | 1988.7 | 21.708 | 1.18e-15 | 6 |
| stream | Structax | False | 680.624 | 1993.4 | 21.708 | 1.18e-15 | 6 |
| stream | Root update | n/a | 21.471 | 229.7 | 11.133 | 1.18e-15 | 11 |
| stream | Rebuild | n/a | 49.596 | 193.6 | 9.754 | 0 | 7 |
| grad | Structax | True | 41.678 | 1969.0 | 156.498 | 0, 4.73e-16 | 9 |
| grad | Structax | False | 34.556 | 1906.9 | 155.723 | 0, 4.73e-16 | 9 |
| grad | Woodbury + AD | n/a | 4.408 | 218.7 | 116.833 | 0, 7.50e-16 | 11 |

On this legacy version, `torch.compile(fullgraph=True, backend="inductor")` fails
capture before warm measurements are possible:

| Structax call | Median time to failure (ms) | Capture failure |
|---|---:|---|
| product | 1739.4 | `nonstrict_trace` input |
| sum | 1724.2 | `nonstrict_trace` input |
| filter | 1727.1 | `nonstrict_trace` input |
| stream | 1776.5 | `nonstrict_trace` input |
| grad | 1621.3 | `queries.Apply` dataclass fields |

#### Warm timing summary

Each timing gives Structax default / Structax with residual verification off /
hand-written baseline in milliseconds (warm median of five processes, 15 calls
each). JAX LOC gives Structax / baseline.

| Problem | Hand-written baseline | JAX CUDA (JIT) | PyTorch CUDA (legacy eager) | JAX LOC |
|---|---|---:|---:|---:|
| Kronecker product + noise + rank 16, order 16,384 | Exact Woodbury | 13.115 / 13.241 / 13.044 | 22.131 / 19.263 / 13.147 | 3 / 12 |
| Kronecker sum, order 16,384 | Two eigendecompositions | 12.446 / 12.623 / 12.332 | 18.633 / 16.214 / 12.085 | 2 / 6 |
| Four-state Kalman filter (means, covs, log-lik), 16,384 steps | Parallel scan (full output) | 12.225 / 7.014 / 3.870 | 793.046 / 281.200 / 50.493 | 3 / 39 |
| Online Gaussian, 128 updates in 256 dimensions | Potter root update | 12.910 / 12.297 / 5.132 | 678.322 / 680.624 / 21.471 | 6 / 11 |
| Diagonal + rank-20 GP NLL + `jax.grad`, order 100,000 | Woodbury + AD | 3.941 / 3.603 / 2.024 | 41.678 / 34.556 / 4.408 | 9 / 11 |

On the two Kronecker workloads, Structax took 0.5–0.9% longer than the exact
hand-written JAX implementations with `verify_residuals=True` (the default) and
1.5–2.4% longer with `verify_residuals=False`. The product took 3 lines of calling code vs. 12 for
Woodbury, and the sum took 2 vs. 6. With default checks, the product was
2.0× faster than PCG + SLQ and computed the log determinant directly. SLQ had
0.0394% relative error.

Median first-call latency for Structax on JAX CUDA, including planning and compilation,
was 4.8 s on the filter and 1.5–4.2 s on the other four workloads with default checks.

The filter returned all means and covariances and the marginal log-likelihood.
Its first call took 2.2 s without residual checks and 5.6 s for the hand-written
parallel scan. On warm calls, Structax took 12.225 ms by default and
7.014 ms without residual checks. The default was 41.5× faster than the sequential
scan (507.575 ms). The hand-written parallel scan (3.870 ms) was
3.2× faster than the default. It omits the solve, status and symmetry checks.

Online updates took 12.910 ms on JAX by default, 3.6× faster than rebuilding
at every step (46.859 ms). The hand-written Potter update took 5.132 ms.
On legacy eager PyTorch, Structax took 678.322 ms and rebuilding took 49.596 ms.

For the order-100,000 GP, Structax computed the negative log-likelihood and both
gradients in 3.941 ms by default (274 MiB peak, maximum relative gradient error
3.63e-16) and 3.603 ms without residual checks. The hand-written Woodbury
implementation with automatic differentiation took 2.024 ms. We did not run the
dense version, which would need 80 GB for the matrix alone.

### What residual verification checks

With `verify_residuals=True` (the default), a direct square solve applies
the original structured operator to each solution column. The compiled
program compares the norm of $Ax-b$ with a scaled tolerance using array
operations, without a host branch or extra synchronization. The scale
uses a lower bound on the operator norm times the solution norm plus the
right-hand-side norm. When the bound is unavailable the check uses the
norm of $Ax$ in the first term.

A failed residual check gives `Result.status` of `UNRESOLVED` for an
otherwise valid column. A detected violation of a structural promise gives
`VIOLATED`. Only columns passing all applicable checks get `OK`. The
default error policy masks failed columns with NaN. This test measures
backward error and cannot guarantee small forward error for an
ill-conditioned system.

`verify_residuals=False` skips the extra residual matvec. Factorization,
promise, finiteness and iterative convergence checks remain. A filter can
contain many checked solves. The scalar Potter update acts on a covariance
root directly and has no per-step solve residual to skip. Both online runs
set the option on the Gaussian prior. Timing differences near one include
run-to-run variation.

Each ratio divides the warm median with verification on by the median with
it off. These are separate process measurements, so small ratios near one
need not indicate a reproducible improvement.

| Workload | JAX CUDA | PyTorch CUDA (legacy eager) |
|---|---:|---:|
| Kronecker product | 0.991× | 1.149× |
| Kronecker sum | 0.986× | 1.149× |
| Parallel filter | 1.743× | 2.820× |
| Online Gaussian | 1.050× | 0.997× |
| GP NLL + grad | 1.094× | 1.206× |

### What the algorithms compute

#### Kronecker product and sum

Both Kronecker problems use two 128 by 128 positive definite factors and return a solve
and a log determinant at order 16,384. A full matrix would take 2 GiB. Neither plan
forms it. The product adds isotropic noise 0.5 and a rank-16 update.

The product plan shares the factor eigendecompositions and uses Woodbury. The planner
counts the dense 16 by 16 correction, so a zero formation cap rejects the query. We set
`max_dense_entries=256` for that core. The exact Woodbury baseline transforms the
right-hand side and update together, factors the core once and uses the determinant
lemma.

The sum uses `max_dense_entries=0`. The hand-written sum divides in the joint eigenbasis
and sums the logs of pairwise eigenvalue sums.

The matrix-free product baseline preconditions CG with the shifted Kronecker product. It
takes 17 steps (rank plus one) and estimates the log determinant by stochastic Lanczos
quadrature (SLQ) with 32 fixed Rademacher probes and 20 steps per probe. Probe
generation precedes timing. The estimate has sampling error even when the solve is
accurate.

#### Kalman filter

The filter returns all 16,384 filtered means, all 16,384 four-by-four filtered
covariances, and the exact scalar marginal log-likelihood of a four-state system with
scalar observations so all three implementations compute identical outputs. The
sequential baseline runs a full-output Kalman recurrence. The parallel baseline composes
the five filtering elements of Särkkä and García-Fernández with
`jax.lax.associative_scan` or PyTorch iterative doubling and evaluates the innovation
log-likelihood from the resulting filtered moments.

#### Online Gaussian

The online comparison returns all 128 posterior means for a 256-dimensional Gaussian
with scalar observations and unit noise. Structax and the incremental baseline use
Potter updates of a covariance root. Structax also checks projection, gain and state
validity. Rebuild solves the observation system from scratch at each prefix.

JAX uses `lax.scan` for all three methods and the sequential filter. To keep fixed
shapes, the JAX rebuild zeros future design rows in a 128-row system. PyTorch uses
Python loops and rebuilds only the observed prefix.

#### Gaussian likelihood and gradient

The gradient workload evaluates the Gaussian negative log-likelihood
$\tfrac{1}{2}(y^{\mathsf T} K^{-1} y + \log\det K)$ and its exact gradients with respect
to $(d, U)$ for $K = \operatorname{diag}(d) + U U^{\mathsf T}$ at order $n = 100{,}000$
and rank $k = 20$ (matching the front-page example, where dense float64 storage would
take 80 GB).

Structax shares the 20 by 20 Woodbury Cholesky factor across solve, log determinant and
query-level reverse-mode differentiation without differentiating Cholesky; the
hand-written baseline differentiates through Woodbury and Cholesky with
`jax.value_and_grad` or `torch.autograd.grad` and omits residual, PD and status checks.

#### Lines of code and scope

The [benchmark source](https://github.com/nkiyohara/structax/blob/main/benchmarks/gpu_strong_baselines.py)
counts nonblank, non-comment physical lines from the first statement of
each JAX function body. Nested functions and continuations count. Decorators,
outer signatures, input generation and the harness do not. Both tables use
the same JAX LOC column. The functions default to JAX operations and scans.
The harness binds PyTorch operations and separate loop implementations
outside those bodies. The counts describe calling code, excluding library
internals, backend selection and any extra PyTorch code.

Structax shares factors across queries, propagates status and provides exact
query-level differentiation rules for supported operations. The exact
hand-written solvers also reuse factors. The baselines omit explicit residual
verification, status handling and custom derivative rules.

### Reproduce the RTX 3090 measurements

Run from commit `3c1d0ff634c00417ae5fa71b612a68b86d694865` with idle RTX 3090 cards.
Each call uses one GPU. On this host all five JAX workloads ran on GPU 0 while GPU 1 ran
the legacy eager PyTorch calls and the Inductor capture checks. Every method in a given
workload and backend ran on the same device.

```sh
export XLA_PYTHON_CLIENT_PREALLOCATE=false JAX_ENABLE_X64=1
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 TORCHINDUCTOR_COMPILE_THREADS=1
export TORCHINDUCTOR_CACHE_DIR="$(mktemp -d)"
uv venv --python 3.13.7 /tmp/stx-jax
uv venv --python 3.13.7 /tmp/stx-torch
(
  . /tmp/stx-jax/bin/activate
  uv pip install -r benchmarks/gpu-jax-cu12.txt
  uv pip install --no-deps -e .
)
(
  . /tmp/stx-torch/bin/activate
  uv pip install torch==2.14.1+cu126 --extra-index-url https://download.pytorch.org/whl/cu126 \
    jax==0.12.1 numpy==2.5.5 scipy==1.18.1 array-api-compat==1.16.0
  uv pip install --no-deps -e .
)
module=benchmarks.gpu_strong_baselines
CUDA_VISIBLE_DEVICES=0 /tmp/stx-jax/bin/python -m "$module" --mode jax --processes 5 > jax.jsonl &
jax_pid=$!
export CUDA_VISIBLE_DEVICES=1
/tmp/stx-torch/bin/python -m "$module" --mode eager --processes 5 > eager.jsonl
: > inductor.jsonl
for case in product sum filter stream grad; do
  /tmp/stx-torch/bin/python -m "$module" --mode inductor --processes 5 "$case" 0 >> inductor.jsonl
done
wait "$jax_pid"
cat jax.jsonl eager.jsonl inductor.jsonl > benchmarks/results/rtx3090.jsonl
```

For a PyTorch 2.15 or newer installation with CUDA 13.2 on a compatible
driver, run the following from the benchmark checkout. The sequential
PyTorch filter has a 16,384-step Python loop, so full-graph tracing may
require substantial time and memory. Append a case and index to restrict
the attempt to one method, for example `filter 0` for Structax.

```sh
CUDA_VISIBLE_DEVICES=0 python -m benchmarks.gpu_strong_baselines --mode inductor --processes 5
```
