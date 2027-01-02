# Matched profiles for #258, phase 1

These are single-process diagnostics for #257. The published five-process suite and
its files remain separate. [Raw profiles](results/w44-profiles.jsonl) contain one
JSON report per invocation, including all timed samples. The four full runs used
`ffb1465e`. Two additional JAX runs at `882ec093` isolated the logdet derivative
and tested a guarded tridiagonal kernel. Both commits have the library from
`fb002b57` (version 0.8.0).

## Reproduction

Use a fresh environment on node-local storage. From the repo root on the
appropriate compute node, set `mode` to `jax-cpu`, `jax-gpu`, `eager` or
`inductor`. For GPU, check `nvidia-smi` first and export `CUDA_VISIBLE_DEVICES`
with one idle index. For CPU use a Slurm allocation. When copying the tree
without Git, pass `--commit` with the full SHA from the source checkout.

```bash
set -eu
export UV_CACHE_DIR=/tmp/w44-uv-cache XDG_CACHE_HOME=/tmp/w44-xdg
export JAX_COMPILATION_CACHE_DIR=/tmp/w44-jax-cache TORCHINDUCTOR_CACHE_DIR=/tmp/w44-inductor
export MPLCONFIGDIR=/tmp/w44-mpl TRITON_CACHE_DIR=/tmp/w44-triton
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 TORCHINDUCTOR_COMPILE_THREADS=2
work=$(mktemp -d /tmp/w44.XXXXXX)
trap 'rm -rf "$work"' EXIT
uv venv --python 3.13 "$work/env"
source "$work/env/bin/activate"
case "$mode" in
  jax-gpu)
    : "${CUDA_VISIBLE_DEVICES:?pin an idle GPU}"
    export JAX_PLATFORMS=cuda XLA_PYTHON_CLIENT_PREALLOCATE=false
    uv pip install -r benchmarks/matched-jax.txt -r benchmarks/gpu-jax-cu12.txt ;;
  jax-cpu|eager|inductor)
    export JAX_PLATFORMS=cpu
    export XLA_FLAGS="--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1"
    if [ "$mode" = jax-cpu ]; then
      uv pip install -r benchmarks/matched-jax.txt
    else
      uv pip install -r benchmarks/matched-torch.txt
    fi ;;
esac
uv pip install --no-deps -e .
python -m benchmarks.matched --mode "$mode" --repeat 9 --profile \
  --json "$mode.json" > "$mode.md"
```

Use `--small --repeat 1` for smoke tests or `--cases logdet-grad grad tridiagonal`
for the JAX probes. For independent replicates, start fresh Python processes with
distinct output paths. Profiles run after the timed calls. JAX reports static
optimized HLO counts (including conditional branches), compiler FLOP estimates
when available (negative means unknown), and scratch bytes. Torch reports event
counts and the highest self CPU times in microseconds for one instrumented call.
Neither profile measures individual kernels' contributions to the warm median.

## Measurement contract

Inputs are seeded (165, plus 166 for the exponential RHS), float64 and on device
before warm-up. One untimed call precedes nine timed calls per method, in the
recorded order. Each JIT call synchronizes the whole output. Torch CPU is
synchronous and uses one intra-op thread. Inductor uses `fullgraph=True`, with a
fresh Dynamo cache per method. For gradients the compiled scalar forward and its
autograd backward both run inside every timed call. GPyTorch 1.16 is eager only.
A full-graph capture probe stopped at `_pickle.dumps` in operator memoization.
Driver 535.183.01 on nvidia5 precludes the Torch CUDA 13.2 wheel.

**First JAX sample.** In each recorded JAX process, the first timed call of
the first Structax method includes a recompile. The pre-existing lazy import
of `jax.extend.random` during warm-up changes the JIT cache state. In a fresh
GPU process, compilation logs showed two traces of `noisy`, including a
persistent-cache hit on the second call. Preloading the module reduced this
to one trace. The full GPU run recorded 138 ms for that first product sample
and about 13 ms thereafter. All nine samples, including the first, contribute
to the reported median. Use a second synchronized warm-up for future runs.

All compared methods return the same mathematical outputs. The runner checks the
entire output tree, shapes, dtype, finiteness and elementwise agreement at
`rtol=1e-9, atol=1e-10`. `structax-off` only disables residual verification.
The baselines omit Structax's status, promise and recovery contracts.

- Product and sum return a solution and logdet at order 16,384. Product adds
  0.5 I and a rank-16 update. Both also check the original equation and an
  independent determinant identity. Stochastic SLQ is outside this exact suite.
- The GP uses K = diag(d) + UUᵀ, n = 100,000 and rank 20. Compare logdet,
  and half the sum of logdet and yᵀK⁻¹y with gradients in both d and U.
  GPyTorch rebuilds its low-rank-plus-diagonal operator every call. Gradient
  checks use analytic inverse actions. The JAX logdet-only gradient probe
  excludes the quadratic term.
- Both four-state filters return every filtered mean and covariance and the
  scalar innovation log likelihood. The scalar online updates return every
  posterior mean for a 256-dimensional prior. References use sequential
  filtering and prefix solves respectively. JAX uses 16,384 steps and 128
  updates. Both Torch modes use 8 steps and 4 updates to bound graph unrolling.
- The exponential action on a 128×128 symmetric matrix uses spectral and dense
  references. Lineax 0.1.1 solves an 8,192-row symmetric strictly diagonally
  dominant tridiagonal system, checked against SciPy banded pivoting.

## Warm time ratios

Each cell divides Structax default time by the named alternative. Smaller is
better for Structax. The serial row uses serial Structax. Compare within columns
only. GPU 2 was an RTX 3090, JAX CPU ran on an EPYC 7552, and both Torch modes
ran on the same EPYC 7272 node. Maximum absolute difference over 122 rows was
2.91e-11. Small differences need repeated measurements.

| Workload / alternative | JAX GPU | JAX CPU | Torch eager | Inductor |
|---|---:|---:|---:|---:|
| Tridiagonal / Lineax | 946.90 | 1.70 | — | — |
| Product / Woodbury | 1.00 | 1.04 | 1.68 | 1.62 |
| Sum / spectral | 1.01 | 1.15 | 3.20 | 1.70 |
| Logdet / determinant lemma | 0.68 | 1.05 | 1.37 | 1.01 |
| Logdet / GPyTorch | — | — | 1.30 | — |
| NLL + gradients / Woodbury AD | 1.67 | 2.58 | 2.46 | 1.96 |
| NLL + gradients / GPyTorch | — | — | 2.40 | — |
| Parallel filter / associative | 2.58 | 3.39 | 84.94 | 2.66 |
| Serial filter / sequential | 5.81 | 45.88 | 67.07 | 5.60 |
| Online / Potter | 2.03 | 0.75 | 9.77 | 3.05 |
| Online / rebuild | 0.27 | 0.17 | 46.20 | 5.75 |
| exp(A)b / spectral | 1.01 | 1.09 | 2.25 | 1.18 |
| exp(A)b / dense exp | 5.67 | 1.18 | 1.86 | 0.95 |

## W5-1 priorities for #257

Paths below are relative to `src/structax/`. Gaps estimate headroom on these
inputs. Any change needs to preserve status, limits, input identity and AD.

1. **Scalar Kalman innovations.** Specialize the 1×1 solve and logdet in
   `state_space/_numerics.py:_innovation` while preserving scaling, per-column
   residuals, failure handling and the Joseph update. The current `_pd` path
   issues 16 triangular solves and 11 Cholesky calls over eight serial Inductor
   steps. Separate review probes reduced serial JAX CPU time from 74.8 to
   3.9 ms and measured a 2.1× GPU speedup at T = 2,048.
2. **Width-one SPD solves on accelerators.** Prefer the existing
   `families/banded/laws.py:solve_banded_cyclic` for eligible systems and
   refine the substitution range check described below. The 947× gap to
   Lineax comes from default plan selection and sequential fallbacks.
   Structax already has a sub-millisecond route without a vendor gtsv kernel.
3. **GP backward, #319.** `calculus/derivatives.py:jacobi_variation` enters
   `calculus/second.py:woodbury_trace`. Rank 20 takes the bordered route here.
   Both logdet-only AD and NLL AD add a 40×40 LU to the 20×20 Cholesky.
   The large contractions around the border dominate. A separate Torch shape
   trace saw three (20×100000)(100000×20) and three (100000×20)(20×20)
   batched products. Inductor spent 51 ms across six bmm calls. GPU compiler
   estimates for logdet AD alone were 706 vs 174 MFLOP, and 784 vs 280 for
   NLL AD. CPU logdet AD alone cost 109 vs 24 ms. Reuse the capacitance
   Cholesky factor on safe inputs, retaining cancellation handling.
   Full NLL gaps were 1.58 ms GPU, 72 ms JAX CPU and 65 ms Inductor.
4. **Torch Kronecker layouts.** Trace `generic/closure_apply.py:apply_kron`
   through `operators/expressions.py:apply_axis` and `backends/torch.py:_matmul`.
   An eager shape trace shows 128 batched 128×128 by 128×17 products versus
   17 square products per call for Woodbury. Inductor's two bmm calls cost
   11.17 vs 4.55 ms. Even with verification off the product gap is 6.56 ms.
   Test packing by RHS. The sum also emits 128 narrow matrix-vector products
   in eager. In Inductor its two eigensolves match at 3.1 ms. Residuals explain
   1.70 ms of the 2.63 ms sum gap. JAX CPU adds two dots for sum verification
   and four for product, with matching eigensolver counts.

### Why the default tridiagonal plan loses

The hardware-independent default chooses banded Cholesky followed by two
triangular substitutions. Only the factorization always scans all 8,192 rows.
On GPU, `backends/jax_parallel.py:_reduce_rows` first tries O(log n) depth
cyclic reduction for each substitution. Products of nonzero multipliers
underflow on these inputs. The `_in_range` check at `safe_product` rejects
both candidates, so both substitutions fall back to scans. The three loops
in static HLO include these conditional branches.

Separate RTX 3090 probes at `8ececa19` used the same inputs, residual checks
and zero dense-formation cap. Times are medians after two synchronized calls,
with seven solves or five gradients per method. These probes are outside the
JSONL table.

- **Fallback isolation.** Accepting finite multiplier products just for this
  diagnostic changed both candidate flags from false to true. Time fell from
  329.64 to 83.24 ms with a maximum solution error of 5.55e-16 against SciPy.
  The Cholesky scan remains. A production fix must still detect underflow
  that affects the solution.
- **Plan selection.** Excluding `banded_cholesky` and `banded_lu` from the
  probe's rule set selected `solve_banded_cyclic` for the whole system. It
  took 0.57 ms. Gradients of ½ bᵀA⁻¹b with respect to both bands and b fell
  from 449.79 to 0.59 ms. With all rules enabled, `stx.explain` showed the
  same rule under the calibrated limits below. That solve took 0.48 ms.
  Both cyclic solves agreed with SciPy within 6.67e-16.

  ```python
  profile = stx.api.calibrate_hardware(backend="jax", dtype=jnp.float64)
  limits = stx.Limits(max_dense_entries=0, cost_model=profile)
  ```

- **Failure semantics.** Setting the first diagonal entry to −1 made both
  plans reject the input. The cyclic plan returned `UNRESOLVED` and the
  Cholesky plan returned `VIOLATED`. Resolve that distinction before changing
  the default.

## Structural costs and tradeoffs

- **Filter schedule and checks.** `state_space/parallel.py:_combine` checks
  both transfer equations, masks failed lanes and symmetrizes. The blocked
  scan runs 34 iterations. Verification costs about 3.21 ms GPU and 38.81 ms
  JAX CPU by paired on/off timings. GPU parallel is still 53× faster than
  the sequential reference. Torch eager recorded 13,192 events vs 1,023 for
  associative. Compiling cuts 78.05 ms to 0.97 ms but leaves 20 triangular
  solves and 36 bmm calls. The baseline composes with unchecked inverses.
- **Online checks.** `distributions/online.py:_dense_factor` and
  `_domain.py:_clear_pd` factor the actual and shifted matrices for distinct
  purposes. Inductor spends 1.46 ms on two Cholesky/triangle pairs vs 0.74 ms
  on one. `distributions/_online_rows.py:potter_row` checks projection,
  gain, overflow and underflow. GPU HLO has 45 reductions vs 4 for Potter,
  unchanged by the residual switch. Four Torch prefixes are cheap to rebuild.
  At 128 updates JAX beats rebuilding by 3.66× GPU and 5.99× CPU.
- **Matrix exponential.** `functions/matrix_functions/exact.py` uses one
  Hermitian eigensolve, matching the spectral GPU control (5.71 vs 5.65 ms).
  Dense scaling and squaring uses LU and matrix products (1.01 ms). This is
  a size-dependent algorithm choice. Consider a separate costed dense route
  only when formation limits and accuracy contracts permit. Inductor's
  eigensolver takes 1.53 vs 1.55 ms, with checks and dispatch around it.
- **Eager dispatch.** `backends/torch.py:_EagerImplicit` accounts for
  1.51 ms self time on logdet and 0.98 ms on the exponential. Compiled logdet
  uses one addmm at 7.83 ms on both sides. Status work and eager Python
  overhead remain distinct from the GP derivative and layout issues above.
