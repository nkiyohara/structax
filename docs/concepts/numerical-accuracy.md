# Numerical accuracy

Structax decides at run time whether an answer, or a derivative, is accurate enough to
return. This page explains the tests behind those decisions and their limits. The
guides say what to do about a failure: [results and failures](../guide/results-and-failures.md)
for the statuses, and [derivatives](../guide/derivatives.md) for NaN derivatives.

To bound the error of one answer instead of testing it against a cutoff, use
[`stx.certify`](../reference/certification.md).

## The residual check of a solve

For an ordinary square solve, verification applies the original operator once
more to the computed $x$. The independent residual is $r=b-Ax$. A direct
solve reports the per-column diagnostic

$$
\eta = \frac{\|r\|_2}{M\|x\|_2 + \|b\|_2},
\qquad 0 \leq M \leq \|A\|_2 .
$$

A lower bound $M$ makes this an upper estimate of joint backward error.

### Lower bounds on the norm

For a stored $m \times n$ matrix the check uses
$M=\max(\max_{ij}|a_{ij}|,\|A\|_F/\sqrt{\min(m,n)})$. Each entry is a component of
$A e_j$, and the sum of squared singular values is at most $\min(m,n)\|A\|_2^2$.

The check scales entries before squaring and keeps the largest entry magnitude if it is
subnormal or if the stronger endpoint would overflow. Rounding a subnormal norm to the
nearest representable value can substantially overstate the lower bound.

The same estimates apply to disjoint subsets of stored entries, including the main
diagonal blocks of a block-banded matrix. Direct sums take the largest available block
bound and Kronecker products multiply factor bounds when all the necessary endpoints are
known.

Products of independent factors combine binary exponents before rescaling. If the final
product exceeds the finite range, the largest finite value is still a valid lower bound.
The corresponding upper bound is positive infinity.

If the lower endpoint is unknown the check reuses $\|Ax\|_2$ in place of $M\|x\|_2$.
These implications assume exact arithmetic and the stated structural promises. A loose
upper bound cannot justify acceptance. A zero numerator and denominator give zero.

### The acceptance cutoff

The default direct check measures the returned solution in working
precision. Let $n$ be the larger matrix dimension and $\epsilon$ the machine
epsilon of the returned dtype. For $n>0$ the acceptance policy is

$$
\frac{\eta}{8n\epsilon}+\frac{\eta}{\sqrt{\epsilon}}\leq 1
\quad\Longleftrightarrow\quad
\eta \leq \tau(n, \mathrm{dtype}) = \frac{8n\epsilon}{1+8n\sqrt{\epsilon}}.
$$

The first term allows for roundoff accumulating with dimension. The second asks for
about half the significand bits of relative accuracy in the measured residual.

At this scale $\eta^2\leq\epsilon$. Adding the two fractions enforces both requirements
and avoids switching policies at a particular dimension. The cutoff increases
monotonically with $n$. It is close to $8n\epsilon$ when $8n\sqrt{\epsilon}\ll1$ and
increases smoothly toward $\sqrt{\epsilon}$. At $n=0$ it is zero.

Execution and the program check use the same cutoff rounded to the real
component dtype. Adjacent dimensions can share a cutoff. The limit stays
well below one, so a zero solution for a nonzero right-hand side fails
with $\eta=1$. This is an acceptance policy. It neither bounds the
roundoff of every solver nor predicts the forward error. A loose lower
norm estimate or cancellation may still leave a column unresolved.

### Least squares

Direct least squares uses the same dimensionless cutoff for stationarity.
It compares $\|B r\|_2/(M\|x\|_2+\|b\|_2)$ to the cutoff. Ordinarily
$B=A^\mathsf{H}/M$ with $M$ the operator norm estimate. With a singular
value cutoff, $B=U_\mathrm{kept}^\mathsf{H}$ and $M=\sigma_\mathrm{max}$.
Both tests measure the part of the residual relevant to the fit, in
residual units. They can vanish for a nonzero residual and do not give
the square solve's joint backward-error bound.

## Scales in iterative methods

For CG the independent check requires
$\|r\|_2 \leq \mathrm{rtol}\,\|b\|_2+\mathrm{atol}$.
The absolute term matters for a small or zero right-hand side. Least squares
can additionally apply $A^\mathsf{H}$ to test stationarity.

The residual norm, `rtol` times the norm of the right-hand side and `atol` are compared
at their own scales, so a small row cannot disappear beside a large one. With a
right-hand side of $(10^{25}, 10^{-22})$ in float32, `rtol=0` and `atol=1e-24`, a solution that
leaves the second row unsolved is `NOT_CONVERGED`. The recurrences of CG, MINRES,
GMRES and LSMR divide each right-hand side by its largest entry. A row more than the
range of the dtype below it is lost there, and further iterations cannot recover it. Use
a wider dtype or scale the equations.

Least squares applies $A^H$ to the large and the small rows of the residual separately,
each at its own scale. If a product could still leave the range of the dtype, the solve is
`NOT_CONVERGED` unless its tolerances cover the possible loss. This can reject an exact
minimizer when $A$ has entries near the limits of the dtype.

## Small multipliers and subnormal inputs

Pivoted band LU divides each entry below the pivot by the pivot after
the row swap. If a nonzero entry would give a multiplier smaller in
magnitude than the smallest normal number of the working precision,
the factor and answers that use it report `UNRESOLVED`. This check also
applies to entries created during elimination. For example, in float32
the ratio $2^{-120}/2^{40}$ rounds to zero even though both inputs are
normal. An exact zero entry and a multiplier of $2^{-126}$ both pass
this check. The default failure value and its active derivatives are NaN.

On CPUs, flush-to-zero (FTZ) discards subnormal results and
denormals-are-zero (DAZ) treats subnormal inputs as zero. JAX on XLA CPU
and PyTorch with `torch.set_flush_denormal(True)` can therefore read a
subnormal tangent or cotangent as zero before arithmetic. The band
inverse sweep cannot recover a direction already lost on input. Scale
the direction into the normal range before passing it to the backend,
then undo the scale on the derivative.

## Derivatives of a Woodbury log determinant

A handle from [`stx.factor`](../guide/derivatives.md#factor-handles) on a diagonal plus a
thin update keeps the factor of the small matrix C = I + V D⁻¹ U. Its solves need no
further test. The log determinant does, as follows.

### Leverage and cancellation

The derivatives of the log determinant of a Woodbury handle contract A⁻¹ itself. Row i
of A = D + U V keeps hᵢ (1 − ℓᵢ) of its diagonal entry of A⁻¹, a share 1 − ℓᵢ relative
to hᵢ = 1/dᵢ, with leverage ℓᵢ = uᵢ C⁻¹ vᵢ / dᵢ.

Rounding in ℓᵢ costs that entry a relative error of about δᵢ = ε (1 + |uᵢ| |C⁻¹| |vᵢ| /
|dᵢ|) / |1 − ℓᵢ|. This is ε / cancelᵢ, with cancelᵢ = |1 − ℓᵢ| / (1 + |ℓᵢ|), unless the
entries of C⁻¹ cancel among themselves. A leverage far from one, whether negative,
complex or above one, cancels nothing.

A first derivative of the log determinant loses about δᵢ and a second about δᵢ /
cancelᵢ. Where a row would lose more than ε^¼ or ε^⅕ respectively, that derivative is
NaN.

A rank-one update borders in closed form its row with the smallest cancel score, the
most cancellation. The first derivatives of a Gram update of rank one or two delete
that row in closed form. Neither limit applies to that row.

### Scaling

A power of two scales the bordered 2x2 system so that the pivot and the product of the
row's update entries are at most one in magnitude.

A handle that retained its capacitance factor also writes D + U V as S (D₀ + U₀ V₀) S,
with S = diag(2ᵏ) chosen from D alone so that each entry of D₀ lies between ½ and 2 in
magnitude. Both scalings are exact, and C = I + V D⁻¹ U is unchanged, so the handle's
factor of C serves as it is.

The inverse M = (D₀ + U₀ V₀)⁻¹ forms in those units, and A⁻¹ = S⁻¹ M S⁻¹ meets the
variations of U and V in their own units. Only where two variations of D pair with each
other are they scaled by S⁻², to meet M itself. Neither scaling balances U against V. A
rank-one update reads A⁻¹ U and V A⁻¹ from its bordered system directly.

Products of an unbalanced U₀ and V₀ can still leave the range of the dtype: an overflow
makes the second derivative NaN or infinite, and a processor that flushes subnormal
numbers to zero can lose an intermediate that underflows.
