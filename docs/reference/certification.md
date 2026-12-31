# Numerical certification

Pass the original query and its concrete `Result` to `stx.certify` after execution.
The update below is never formed.

```python
import numpy as np
import structax as stx

with stx.use_backend("numpy"):
    a = stx.diag(np.array([2.0, 3.0])) + stx.low_rank(np.ones((2, 1)))
    query = stx.solve(a, np.array([1.0, 2.0]))
    report = stx.certify(query, stx.results(query), rtol=1e-12)
assert report.certified and report.columns[0].forward.upper < 1e-12
```

!!! note "Call outside JIT"

    `stx.certify` reads concrete arrays on the host. Call it after a function compiled
    with `jax.jit` or `torch.compile` has returned, and outside tracing and
    differentiation. Inaccessible traced storage gives `UNRESOLVED`.

| `mode` | Arithmetic | Use it for |
|---|---|---|
| `"dyadic"` (default) | Exact integer arithmetic on the stored bits | Small problems, and comparisons that are exact at the tolerance |
| `"rump"` | Vectorized binary64 with rounding bounds | Larger problems. Dense contractions run on the result's device |
| `"eft"` | Vectorized binary64 on the host with compensated products and sums | Residuals with heavy cancellation |

## Reading a report

`report.certified` means every column has level `CertificationLevel.BOUND`.
Both the residual and forward enclosures must have a verified trust tier.
An unverified enclosure gives the column level `DIAGNOSTIC` and cannot
satisfy a bound requirement.
A global refusal has level `UNRESOLVED`, a `reason` and no columns. When
only some columns fail, inspect each column's `level` and `reason`. A refused
column has no `residual` or `forward` enclosure. Certification leaves the
original status, diagnostics and value unchanged.

For a solve with returned column $y$, `residual` encloses $\|b-Ay\|_2$ and
`forward` encloses $\|y-A^{-1}b\|_2$. If $s>0$ bounds the smallest singular
value from below and $M$ bounds the operator norm from above, the forward
error lies between $\|b-Ay\|_2/M$ and $\|b-Ay\|_2/s$. A small residual
can still mean a large forward error. For an action both enclosures measure
$\|y-Ab\|_2$. Endpoints are exact Python fractions.

The acceptance test is $\|r\|_2 \le \mathrm{atol} + \mathrm{rtol}\,\|t\|_2$,
where $t=b$ for a solve and $t=Ab$ for an action. The default `mode="dyadic"` compares
squares exactly, including at equality. Choose the tolerances independently of the
solver. The defaults are `rtol=1e-5` and `atol=0`. To check the forward
error against a separate tolerance, use `column.forward.decide(tolerance)`
with a `fractions.Fraction`.

## Vectorized bounds

Pass `mode="rump"` for a rounding-mode-free check with binary64 arithmetic.
An action propagates a center and componentwise absolute errors through
the factors. For a length $k$ dot product, the relative contribution is
$\gamma_k \sum_i |a_i x_i|$, where $\gamma_k = ku/(1-ku)$ and $u=2^{-53}$.
The check requires $ku<1$. It also covers up to $2k$ absolute rounding
errors, each amplified by at most $1+\gamma_k$. On the host the allowance
per operation is at least $\eta=2^{-1074}$. Device contractions allow
flushed intermediates and separately bound discarded subnormal operands.
The checker rounds bounds outward and compares the residual upper bound
to the tolerance using a lower bound for the reference norm. A close
call can be unresolved even when the exact check passes.

For heavy cancellation, `mode="eft"` uses host TwoProd and pairwise
TwoSum to carry the low parts of dense products and sums. Outside the
safe splitting range the product retains its full rounding allowance.
Overflow or nonfinite intermediates invalidate the affected check.
Both floating modes also support block, static sparse, permutation and
selection actions. A general block solve still needs stability evidence.

All modes read array words on the host. Storage in `float16` or `bfloat16`
gives diagnostic enclosures without finite upper bounds in every mode.
Only `rump` and `eft` check the backend execution profile. They give the
same diagnostic result for unverified settings such as XLA fast math,
PyTorch TF32 or autocast. Dense Rump contractions run on the result
device. JAX uses explicit `HIGHEST` precision even under a reduced
default. PyTorch requires the highest matmul precision. Inspect
`report.explain()` or pass `require="bound"` to raise `ValueError` on
any diagnostic or unresolved column. No mode retries with a different
arithmetic method.

## Scope and cost

Use real float32 or float64 vectors or column matrices with an unbatched
`stx.solve` or `stx.apply` query. NumPy, JAX and PyTorch arrays are read on
the host, including device results from iterative solvers. The expected
output precision comes from the stored query arrays, so a change in
backend context leaves it unchanged.
When JAX converts host float64 inputs to float32, the check still uses
the original float64 values for the residual.
Keep inputs fixed during the check.
The report describes the supplied numbers. It cannot authenticate their
origin or establish a program proof. Recheck after changing any array.

The checker reads dense, triangular, diagonal, banded, sparse, identity and
zero leaves. It composes weighted sums, products, direct sums and Kronecker
products using vector actions. It can undo inverse distribution over square
factors. A scaled inverse $w A^{-1}$ is checked against $Ay=wb$ using the
weight stored in the query. Unsupported expressions, including opaque
callbacks, are unresolved.

Stability evidence comes from diagonal margins, products, block minima,
coercive sums and shared dense Gram factors. These tests are sufficient.
Even an invertible matrix can be unresolved. No solver convergence flag or
declared property supplies missing stability. Each column also requires
`Status.OK`, finite inputs and output, and the correct output shape and dtype.

For a positive definite declaration, the checker rejects contradictions
such as asymmetric leaf entries or a known nonpositive diagonal entry.
It combines exact diagonals through weighted sums, Kronecker products and
block diagonals of square factors. For a general matrix product the diagonal
remains unknown. The checker never probes basis vectors to recover it.
These checks also apply through inversion. A declared positive definite scaled inverse
requires a positive scale. Passing these checks does not establish positive
definiteness. An action can still be bounded when the diagonal margins
are inconclusive, and a shift can establish stability for a solve.

`max_work` defaults to $2^{21}$. It limits the combined cost of traversing
operator dimensions, reading storage and evaluating vector actions across
columns. Floating modes charge vectorized work in blocks of 64 entries
per operation. Exhaustion stops the affected check. No dense composite is built.
The check trusts Python integer arithmetic,
the implementation of the inequalities and the host transfer of array words.
Floating modes additionally trust the backend rounding model and host
round-to-nearest arithmetic with gradual underflow. It starts no Lean
process. For verification of a selected program see [Interop](interop.md).

::: structax.certify

::: structax.Certification

::: structax.CertificationLevel
