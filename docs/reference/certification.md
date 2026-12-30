# Numerical certification

Pass the original query and its concrete `Result` to `stx.certify` after execution.
For example, check a solve without forming its low-rank update.

```python
import numpy as np
import structax as stx

with stx.use_backend("numpy"):
    a = stx.diag(np.array([2.0, 3.0])) + stx.low_rank(np.ones((2, 1)))
    q = stx.solve(a, np.array([1.0, 2.0]))
    result = stx.results(q)
    report = stx.certify(q, result, rtol=1e-12)

assert report.certified
column = report.columns[0]
assert column.forward.upper < 1e-12
```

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
where $t=b$ for a solve and $t=Ab$ for an action. It compares squares
exactly, including at equality. Choose the tolerances independently of the
solver. The defaults are `rtol=1e-5` and `atol=0`. To check the forward
error against a separate tolerance, use `column.forward.decide(tolerance)`
with a `fractions.Fraction`.

## Scope and cost

Use real float32 or float64 vectors or column matrices with an unbatched
`stx.solve` or `stx.apply` query. NumPy, JAX and PyTorch arrays are read on
the host, including device results from iterative solvers. Call outside
JIT, tracing and differentiation. Inaccessible traced storage gives
`UNRESOLVED`. The expected output precision comes from the stored query
arrays, so a change in backend context leaves it unchanged.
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
columns. Exhaustion stops the affected check. No dense composite is built.
The independent check trusts Python integer arithmetic, the implementation
of the inequalities and the host transfer of array words. It starts no Lean
process. For verification of a selected program see [Interop](interop.md).

::: structax.certify

::: structax.Certification

::: structax.CertificationLevel
