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

These calls use float64 on a single NVIDIA GeForce RTX 3090 (24 GB) per call, driver
535.183.01 (CUDA 12.2), CUDA toolkit 12.6.68 and Python 3.13.7. The checkout at
`783f57299356eac3f05df682f74830b8b18fdb9a` reports Structax 0.6.0 (pre-0.7.0 development
branch). The JAX environment uses JAX 0.12.1 with CUDA runtime 12.9, pinned in
`benchmarks/gpu-jax-cu12.txt`.

!!! note "The PyTorch CUDA results use a legacy version"

    The PyTorch environment on this host uses 2.14.1+cu126, which is below the project's
    2.15 minimum. PyTorch >= 2.15 CUDA wheels require CUDA 13.2 and a newer driver than
    the host's 535. Every PyTorch CUDA number on this page, and the capture failures,
    are measurements of that legacy configuration only. Supported PyTorch versions are
    measured [on the CPU](#pytorch-inductor-on-cpu). Measuring compiled PyTorch on CUDA
    requires a host with a CUDA 13.2 driver and PyTorch >= 2.15.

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
| product | Structax | True | 13.101 | 4284.0 | 148.625 | 3.04e-15, 0 | 3 |
| product | Structax | False | 13.286 | 3348.6 | 148.625 | 3.04e-15, 0 | 3 |
| product | Woodbury | n/a | 12.985 | 3256.1 | 132.500 | 3.04e-15, 0 | 12 |
| product | PCG + SLQ | n/a | 25.645 | 4668.0 | 150.380 | 9.72e-16, 3.94e-4 | 41 |
| sum | Structax | True | 12.382 | 4096.4 | 288.501 | 2.53e-15, 0 | 2 |
| sum | Structax | False | 12.600 | 3436.4 | 256.501 | 2.53e-15, 0 | 2 |
| sum | eigh | n/a | 12.325 | 2908.1 | 128.500 | 2.53e-15, 0 | 6 |
| filter | Structax | True | 11.994 | 4663.0 | 256.126 | 4.32e-16, 2.74e-16, 1.43e-16 | 3 |
| filter | Structax | False | 8.749 | 2250.7 | 256.126 | 4.32e-16, 2.74e-16, 1.43e-16 | 3 |
| filter | Sequential | n/a | 507.880 | 1084.8 | 256.126 | 0, 0, 0 | 15 |
| filter | Parallel | n/a | 3.420 | 5568.2 | 256.126 | 4.23e-16, 4.73e-16, 0 | 39 |
| stream | Structax | True | 12.533 | 1489.0 | 144.753 | 1.10e-15 | 6 |
| stream | Structax | False | 12.542 | 1481.5 | 144.753 | 1.10e-15 | 6 |
| stream | Root update | n/a | 5.034 | 375.5 | 144.753 | 1.12e-15 | 11 |
| stream | Rebuild | n/a | 46.935 | 2633.6 | 129.251 | 6.39e-16 | 7 |
| grad | Structax | True | 3.922 | 3682.2 | 274.000 | 0, 4.51e-16 | 9 |
| grad | Structax | False | 3.623 | 3195.3 | 274.000 | 0, 3.11e-16 | 9 |
| grad | Woodbury + AD | n/a | 2.085 | 1809.3 | 274.000 | 0, 7.68e-16 | 11 |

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
| product | Structax | True | 23.163 | 2194.4 | 16.298 | 3.00e-15, 0 | 3 |
| product | Structax | False | 19.607 | 2103.9 | 16.159 | 3.00e-15, 0 | 3 |
| product | Woodbury | n/a | 13.107 | 185.5 | 19.377 | 3.04e-15, 0 | 12 |
| product | PCG + SLQ | n/a | 36.227 | 300.9 | 43.522 | 9.66e-16, 3.94e-4 | 41 |
| sum | Structax | True | 19.190 | 1622.5 | 11.371 | 2.51e-15, 0 | 2 |
| sum | Structax | False | 16.472 | 1540.8 | 11.272 | 2.51e-15, 0 | 2 |
| sum | eigh | n/a | 12.089 | 144.0 | 9.628 | 2.53e-15, 0 | 6 |
| filter | Structax | True | 802.506 | 4115.9 | 108.731 | 5.01e-16, 1.72e-16, 1.43e-16 | 3 |
| filter | Structax | False | 288.767 | 3513.0 | 108.731 | 5.01e-16, 1.72e-16, 1.43e-16 | 3 |
| filter | Sequential | n/a | 4086.758 | 4838.6 | 34.879 | 0, 0, 0 | 15 |
| filter | Parallel | n/a | 50.485 | 1518.2 | 52.127 | 5.12e-16, 3.16e-16, 0 | 39 |
| stream | Structax | True | 678.065 | 1944.2 | 21.543 | 1.18e-15 | 6 |
| stream | Structax | False | 669.000 | 1926.6 | 21.543 | 1.18e-15 | 6 |
| stream | Root update | n/a | 22.041 | 236.7 | 11.133 | 1.18e-15 | 11 |
| stream | Rebuild | n/a | 49.768 | 185.5 | 9.754 | 0 | 7 |
| grad | Structax | True | 40.244 | 1916.7 | 155.732 | 0, 4.73e-16 | 9 |
| grad | Structax | False | 35.319 | 1885.9 | 155.723 | 0, 4.73e-16 | 9 |
| grad | Woodbury + AD | n/a | 4.232 | 222.7 | 116.833 | 0, 7.50e-16 | 11 |

On this legacy version, `torch.compile(fullgraph=True, backend="inductor")` fails
capture before warm measurements are possible:

| Structax call | Median time to failure (ms) | Capture failure |
|---|---:|---|
| product | 1685.8 | `nonstrict_trace` input |
| sum | 1666.2 | `nonstrict_trace` input |
| filter | 1707.2 | `nonstrict_trace` input |
| stream | 1757.0 | `nonstrict_trace` input |
| grad | 1597.8 | `queries.Apply` dataclass fields |

#### Warm timing summary

Each timing gives Structax default / Structax with residual verification off /
hand-written baseline in milliseconds (warm median of five processes, 15 calls
each). JAX LOC gives Structax / baseline.

| Problem | Hand-written baseline | JAX CUDA (JIT) | PyTorch CUDA (eager) | JAX LOC |
|---|---|---:|---:|---:|
| Kronecker product + noise + rank 16, order 16,384 | Exact Woodbury | 13.101 / 13.286 / 12.985 | 23.163 / 19.607 / 13.107 | 3 / 12 |
| Kronecker sum, order 16,384 | Two eigendecompositions | 12.382 / 12.600 / 12.325 | 19.190 / 16.472 / 12.089 | 2 / 6 |
| Four-state Kalman filter (means, covs, log-lik), 16,384 steps | Parallel scan (full output) | 11.994 / 8.749 / 3.420 | 802.506 / 288.767 / 50.485 | 3 / 39 |
| Online Gaussian, 128 updates in 256 dimensions | Potter root update | 12.533 / 12.542 / 5.034 | 678.065 / 669.000 / 22.041 | 6 / 11 |
| Diagonal + rank-20 GP NLL + `jax.grad`, order 100,000 | Woodbury + AD | 3.922 / 3.623 / 2.085 | 40.244 / 35.319 / 4.232 | 9 / 11 |

On JAX CUDA, both Kronecker workloads stay close to hand-written exact
implementations: Structax took 0.5–0.9% longer with default residual checks
(`verify_residuals=True`, 1.005×–1.009×) and 2.2–2.3% longer with
`verify_residuals=False`, in 3 lines instead of 12 for the product and 2
instead of 6 for the sum. Both Structax product configurations beat PCG plus
SLQ (2.0× faster by default), while computing an exact log determinant instead
of SLQ's 0.0394% relative error.

Median first-call latency, including planning and compilation, was 4.7 s on the filter
and 1.5–4.3 s on the other four workloads (JAX CUDA, default checks).

On the full-output Kalman filter (means, covariances and marginal log-likelihood),
median first-call latency (tracing, planning, compilation, initialization and first run)
on JAX was 4.7 s by default and 2.3 s with verification off, compared with 5.6 s for the
hand-written full-output parallel baseline.

Warm JAX execution of the filter took 11.994 ms by default (8.749 ms unchecked), 42.3×
faster than the full-output sequential filter (507.880 ms). The unchecked 39-line
hand-written parallel scan remained faster on warm calls (3.420 ms, 3.5× vs checked /
2.6× vs unchecked) because Structax retains per-step solve, status and symmetry checks
inside the blocked scan.

For online updates, Structax took 12.533 ms by default on JAX (3.7× faster than full
rebuild at 46.935 ms), while the unchecked hand-written Potter recurrence remained ~2.5×
faster (5.034 ms) due to launch-bound per-step checks and `lax.cond` overhead. On eager
PyTorch, online updates were slower than full rebuild (678.065 vs 49.768 ms).

On the order-100,000 diagonal plus rank-20 GP NLL + `jax.grad` workload (where dense
float64 storage would take 80 GB and was not run), Structax computed value and exact
query-level gradients (without differentiating through Cholesky) in 3.922 ms default /
3.623 ms unchecked (274 MiB peak, max gradient error 4.5e-16) vs 2.085 ms for an
unchecked hand-written Woodbury + AD baseline.

Across all five workloads, eager PyTorch had much larger Python dispatch gaps against
specialized baselines than compiled JAX.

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

| Workload | JAX CUDA | PyTorch CUDA eager |
|---|---:|---:|
| Kronecker product | 0.986× | 1.181× |
| Kronecker sum | 0.983× | 1.165× |
| Parallel filter | 1.371× | 2.779× |
| Online Gaussian | 0.999× | 1.014× |
| GP NLL + grad | 1.083× | 1.139× |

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

Run from commit `783f57299356eac3f05df682f74830b8b18fdb9a` with idle RTX 3090 cards.
Each call uses one GPU. On this host all five JAX workloads ran on GPU 0 while GPU 1 ran
the legacy eager PyTorch calls and the Inductor capture checks. Every method in a given
workload and backend ran on the same device.

```sh
export XLA_PYTHON_CLIENT_PREALLOCATE=false JAX_ENABLE_X64=1
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 TORCHINDUCTOR_COMPILE_THREADS=1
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
CUDA_VISIBLE_DEVICES=0 python -m benchmarks.gpu_strong_baselines --mode inductor
```
