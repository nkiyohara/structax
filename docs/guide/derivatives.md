# Derivatives

The derivative of a query is the derivative of the quantity it names, written as
further queries on the same operator. Structax does not differentiate through a
factorization or an iteration, except the chosen root of a sample: the derivative of a
solve is an adjoint solve with the factors the plan already holds. Directions that break a promised property are outside
the mathematical derivative contract, though forward and reverse mode remain transposes
on every direction and derivative rules do not apply an operand's promise to its
variation.

The default [planning objective](planning-and-limits.md#choosing-the-optimization-objective)
is `optimize="forward"`. You can still use `jax.grad`, `jax.jvp` and PyTorch
`backward()` on supported plans. Use `optimize="joint"` to include a reverse
pass when choosing the plan. In a report, `derivative="forward"` requests a
directional derivative (JVP).

## Reverse and forward mode

For $x = K^{-1} b$ and $\ell = \log\det K$,

$$
\mathrm{d}x = K^{-1}(\mathrm{d}b - \mathrm{d}K\,x), \qquad
\mathrm{d}\ell = \operatorname{tr}(K^{-1}\,\mathrm{d}K).
$$

These are the rules `jax.grad` and `jax.jvp` run; [Giles, *Collected Matrix Derivative
Results for Forward and Reverse Mode Algorithmic Differentiation*, AD 2008](https://doi.org/10.1007/978-3-540-68942-3_4)
collects them. Below, $K$ is a diagonal plus a rank-5
term. The plan answers both queries with the Woodbury identity and the matrix
determinant lemma, and the derivatives are further solves with $K$. The block checks
them against dense JAX.

```python
import jax
import jax.numpy as jnp
import numpy as np

import structax as stx

jax.config.update("jax_enable_x64", True)
rng = np.random.default_rng(0)
d, y = jnp.asarray(rng.uniform(1.0, 2.0, 200)), jnp.asarray(rng.standard_normal(200))
U = jnp.asarray(rng.standard_normal((200, 5)) / np.sqrt(200))


def loss(d, U):
    K = stx.diag(d, stx.positive_definite) + stx.low_rank(U)
    fit, logdet = stx.compute((stx.quadratic_form(stx.inv(K), y), stx.logdet(K)))
    return 0.5 * (fit + logdet)


def dense_loss(d, U):
    K = jnp.diag(d) + U @ U.T
    return 0.5 * (y @ jnp.linalg.solve(K, y) + jnp.linalg.slogdet(K)[1])


for got, want in zip(jax.grad(loss, (0, 1))(d, U), jax.grad(dense_loss, (0, 1))(d, U)):
    np.testing.assert_allclose(got, want, rtol=1e-10)

direction = (jnp.asarray(rng.standard_normal(200)), jnp.asarray(rng.standard_normal((200, 5))))
_, tangent = jax.jvp(loss, (d, U), direction)
np.testing.assert_allclose(tangent, jax.jvp(dense_loss, (d, U), direction)[1], rtol=1e-10)
```

A plan depends only on structure, so the same plan serves the primal and both
derivatives, and `stx.compute` can sit inside `jax.jit`. `stx.explain` with
`derivative="reverse"` shows what the reverse pass reuses before anything runs:

```python
import jax
import jax.numpy as jnp
import numpy as np

import structax as stx

jax.config.update("jax_enable_x64", True)
rng = np.random.default_rng(0)
d, y = jnp.asarray(rng.uniform(1.0, 2.0, 200)), jnp.asarray(rng.standard_normal(200))
U = jnp.asarray(rng.standard_normal((200, 5)) / np.sqrt(200))
K = stx.diag(d, stx.positive_definite) + stx.low_rank(U)
queries = (stx.quadratic_form(stx.inv(K), y), stx.logdet(K))
report = stx.explain(queries, derivative="reverse", brief=True, names={K: "K"})
print(report[report.index("Reverse mode") :])
```

```text
Reverse mode (cost includes a 3× estimate for backend VJP work)
quadratic_form(inv(K), y)
  quadratic_form_pullback  (K)
logdet(K)
  logdet_pullback  (K)
Reused tensor contractions: product
```

The quadratic form pullback reuses the saved product $K^{-1}y$. The log determinant
pullback solves a separate $10 \times 10$ bordered system to avoid cancellation at
small diagonal entries. Both pullbacks take linear work at fixed rank.

A weight written as a Python number, as in `2.0 * A`, is part of the structure.
Pass a weight you differentiate with respect to as an array.

When a result is not `OK`, its value and its active derivatives are NaN. If all
inputs to that answer are frozen, forward mode skips its derivative and returns
a zero tangent even when the value is NaN.

## Hessian products and materialized Hessians

For a scalar loss `f`, use `jax.jvp(jax.grad(f), (x,), (v,))[1]` for a
Hessian-vector product (HVP) and `jax.hessian(f)(x)` for all columns.
For instance, the positive diagonal log determinant has gradient $1/d$
and product $-v/d^2$. The HVP takes linear work and storage.

The mixed pullback receives the original input direction independently of
the saved numerical factors. For a solve $Ax=b$ with output seed $c$, it
solves $A\,dx=db-dA\,x$ and $A^*d\lambda=-dA^*\lambda$ at fixed $c$,
where $A^*\lambda=c$. A changing seed contributes its own pullback.
The derivative of a selected inverse comes from $-A^{-1}dA A^{-1}$
on the required support. No derivative of a pivot decision is needed.

Supported real examples include diagonal and dense solves, positive diagonal and dense
log determinants (including repeated positive eigenvalues), Kronecker products of such
factors, and a diagonal plus a thin update $UV^T$. For a rank-$r$ update, the Woodbury
variation keeps the $r$ smallest diagonal magnitudes in a bordered system of order at
most $2r$. This avoids cancellation from dividing by those pivots and takes linear work
and storage at fixed rank.

Kronecker log determinants sum the individual factor variations with their
multiplicities. Positive scalar bands in plain orientation and positive block
tridiagonals use saved Cholesky roots. Static sparse determinants require a compatible
Hermitian factor and filled pattern.

Methods, gauge-dependent spectral coordinates, precision conversions and rules without a
mixed variation raise `stx.Unsupported`. A failed active output contributes NaNs. An
unseeded output contributes nothing.

Both planning objectives use these derivatives. Builder `argnums` and bound `wrt` price
the joint objective only. Use `cost` or `explain` with `derivative="hvp"` for one scalar
contraction over all differentiable query slots. The estimate includes a gradient, a
tangent, a mixed pullback, a pullback of the seed change and their accumulation. Backend
fusion and zero seeds can reduce this work.

For $p$ stored input coordinates, `derivative="hessian"` charges $p$ batched sweeps and
a separate $p^2$ output. For `stx.batch`, $p$ counts the original coordinates before
broadcasting. The full output includes cross-lane blocks, even when zero. For example,
summing three independent length-four diagonal log determinants gives a Hessian of shape
`(3, 4, 3, 4)` with 144 entries. Costs exclude transformations in the caller outside the
query.

For outputs of any shape, such as solves, JAX supports forward over reverse
and reverse over forward. Reverse over forward transposes the mixed pullback,
which is symmetric, with one sweep per cotangent. Nested JVPs take one sweep
per output entry. Reverse over reverse raises `stx.Unsupported` for vector
outputs and for variations whose status depends on the direction, including
the selected inverse sweep for a banded log determinant. Use `jax.hessian`
for those Hessians. On supported scalar queries, a failed active primal gives NaNs
under reverse over reverse as well.
Scalar diagonal log determinants also support `jax.jacrev(jax.grad(f))`.

| Interface | Second-order protocol |
|---|---|
| JAX eager, JIT and `vmap` | Forward over reverse, reverse over forward and nested JVPs, including `jax.hessian` and `jax.jacrev(jax.jacfwd(f))`, for results of any shape. A plan with an estimated output keeps forward over reverse alone. |
| PyTorch eager, one real scalar result | Call `torch.autograd.grad(loss, x, create_graph=True)`, then `torch.autograd.grad(gradient, x, grad_outputs=v)`, or use `torch.autograd.functional.vhp`. Factor handles are included. Use basis directions to obtain individual columns. |
| PyTorch eager vector results, nested `torch.func`, or building a third graph as in `torch.autograd.functional.hvp` | `stx.Unsupported` at the higher-order boundary. |
| PyTorch `Plan.compile()` | Ordinary backward only. Graph-building backward and outer `torch.func` transforms raise `stx.Unsupported`. Direct external `torch.compile` capture has no higher-order contract. |
| NumPy | Symbolic cost inspection only. |

### Factor handles

A handle from `stx.factor` keeps its factorization under second derivatives. The mixed
pullback varies the operator the handle holds and solves with the held factors, so
`jax.jvp` over `jax.grad`, `jax.grad` over `jax.jvp`, `jax.hessian` and
`jax.jacrev(jax.jacfwd(f))` add no factorization to the primal one.

This holds for dense, diagonal, Kronecker and diagonal plus thin update operands. A
Kronecker handle reuses the factor of each part. A Woodbury handle reuses its retained
capacitance factor in place of the bordered system, for Gram and general updates of any
rank, and varies its thin factors as well as its diagonal.

Solves, log determinants, `quadratic_form(stx.inv(F), b)`, `apply` and several queries
on one handle differentiate in the operator, the right-hand side or both. The handle can
be built inside the differentiated function or passed in. A passed handle varies with
the arrays of its operator. Its stored factors receive no variation and a zero gradient.
Solves and their derivatives use the handle's own solves.

In PyTorch, double backward covers a plan on a handle with one floating output, a real
scalar such as `logdet` or `quadratic_form`. A plan with a sibling output raises
`stx.Unsupported`.

The log determinant of a Woodbury handle is the exception. Its derivative is NaN when
rounding in the saved factor would lose too much of it: more than a relative
$\epsilon^{1/4}$ for a first derivative and $\epsilon^{1/5}$ for a second. This happens when
the low-rank part nearly cancels a diagonal entry of the inverse. Double precision moves
both limits. See
[derivatives of a Woodbury log determinant](../concepts/numerical-accuracy.md#derivatives-of-a-woodbury-log-determinant).

The next example differentiates a solve and a log determinant twice and counts the
factorizations:

```python
import jax
import jax.numpy as jnp
import numpy as np

import structax as stx

jax.config.update("jax_enable_x64", True)
a = jnp.array([[4.0, 1.0, 0.5], [1.0, 3.0, 0.2], [0.5, 0.2, 2.0]])
b = jnp.array([1.0, -2.0, 0.5])


def loss(m, rhs):
    f = stx.factor(stx.dense(m, stx.positive_definite), for_queries=(stx.solve, stx.logdet))
    x, value = stx.compute((stx.solve(f, rhs), stx.logdet(f)))
    return jnp.sum(jnp.sin(x)) + value


def dense(m, rhs):
    return jnp.sum(jnp.sin(jnp.linalg.solve(m, rhs))) + jnp.linalg.slogdet(m)[1]


v = (jnp.ones((3, 3)), jnp.cos(b))
forward = jax.jvp(jax.grad(lambda p: loss(*p)), ((a, b),), (v,))[1]
reverse = jax.grad(lambda p: jax.jvp(lambda q: loss(*q), (p,), (v,))[1])((a, b))
expected = jax.jvp(jax.grad(lambda p: dense(*p)), ((a, b),), (v,))[1]
for got in (forward, reverse):
    for x, y in zip(got, expected):
        np.testing.assert_allclose(x, y, rtol=1e-12, atol=1e-14)
graph = jax.make_jaxpr(lambda p: jax.jvp(jax.grad(lambda q: loss(*q)), (p,), (v,))[1])((a, b))
print(str(graph).count("cholesky"))
```

```text
1
```

A handle whose factorization failed gives NaN second derivatives. In JAX, after
`stx.recover`, the stored factors of a failed trial receive no cotangent, so the
kept lane differentiates as if it were the only one. A banded handle supports
solves. Its log determinant raises `stx.Unsupported`. A draw from `stx.sample`
on a handle still differentiates its factor to first order.

## Freezing part of a model

`stx.stop_gradient` returns the same array, operator, factor handle, result or
distribution, held constant by every derivative. It also accepts tuples, lists,
dicts and registered PyTrees of these. Only the returned object is constant, so
one use of `K` can be frozen while another stays live. NumPy trees come back
unchanged.

```python
import jax
import jax.numpy as jnp
import numpy as np

import structax as stx

jax.config.update("jax_enable_x64", True)
a = jnp.array([[3.0, 0.5], [0.5, 2.0]])
b = jnp.array([1.0, 2.0])


def frozen(a, b):
    K = stx.dense(a, stx.positive_definite)
    return stx.compute(stx.solve(stx.stop_gradient(K), b)).sum()


da, db = jax.grad(frozen, (0, 1))(a, b)
np.testing.assert_allclose(da, 0)
np.testing.assert_allclose(db, jnp.linalg.solve(a, jnp.ones(2)))
```

First-order reverse and forward AD skip inactive operator pullbacks and
tangents when the backend identifies a frozen input. In the solve above,
the RHS derivative still needs a solve with the fixed coefficient. A failure
confined to the skipped operator derivative cannot invalidate that result.
Failures in the primal solve or the active derivative still count. A numerical
zero tangent can still be active. The same plan can differentiate different
inputs on the next call. Derivative reports and second-order programs still
cover all differentiable inputs.

Two arrays with equal values are still two inputs, so asking about `K` and
`stop_gradient(K)` together plans two factorizations. Factor once and stop the
handle instead:

```python
import jax
import jax.numpy as jnp
import numpy as np

import structax as stx

jax.config.update("jax_enable_x64", True)
a, b = jnp.array([[3.0, 0.5], [0.5, 2.0]]), jnp.array([1.0, 2.0])


def shared(a):
    F = stx.factor(stx.dense(a, stx.positive_definite), for_queries=(stx.solve, stx.logdet))
    x, logdet = stx.compute((stx.solve(F, b), stx.logdet(stx.stop_gradient(F))))
    return b @ x + logdet


x = jnp.linalg.solve(a, b)
np.testing.assert_allclose(jax.grad(shared)(a), -jnp.outer(x, x))
print(str(jax.make_jaxpr(shared)(a)).count("cholesky"))
```

```text
1
```

Stopping the state of an `OnlineGaussian` truncates backpropagation through a
stream. Its PyTree structure stays the same, so it can remain a `lax.scan` carry:

```python
import jax
import jax.numpy as jnp
import numpy as np

import structax as stx

jax.config.update("jax_enable_x64", True)
prior = stx.distributions.Gaussian.from_covariance(stx.dense(jnp.eye(2)), mean=jnp.zeros(2))
rows = jnp.array([[1.0, 2.0], [0.3, -1.0], [0.4, 0.2]])


def filtered(y):
    def step(state, observation):
        row, value = observation
        state = stx.stop_gradient(state)
        return state.condition(stx.dense(row[None]), value[None], noise=1.0), None

    return jax.lax.scan(step, prior.online(), (rows, y))[0].mean().sum()


gradient = jax.grad(filtered)(jnp.array([1.0, 2.0, 3.0]))
print(np.flatnonzero(gradient))
```

```text
[2]
```

A function given to `stx.linear`, `stx.jacobian` or `stx.hessian` is differentiated
only through the arrays it receives. Pass trainable arrays in `inputs=` or `*params`:

```python
import jax
import jax.numpy as jnp
import numpy as np

import structax as stx

jax.config.update("jax_enable_x64", True)
a, b = jnp.array([[3.0, 0.5], [0.5, 2.0]]), jnp.array([1.0, 2.0])


def action(a):
    K = stx.linear(lambda v, a: a @ v, (2, 2), a.dtype, inputs=(a,))
    return stx.compute(K @ b).sum()


np.testing.assert_allclose(jax.grad(action)(a), jnp.outer(jnp.ones(2), b))
```

Closing over `a` instead raises an error. JAX reports a leaked tracer. In PyTorch,
Structax raises `ValueError` if the result depends on a captured tensor or module
parameter whose gradient is recorded. The check reads the output of the callback when
an answer is computed, so a map built under `torch.no_grad()` is checked too. To hold a
captured array constant, close over `stx.stop_gradient(a)`.

Stop the inputs of a query or its computed answer. A query that has not been computed
is refused, and so is a shape-only slice inside `stx.batch`: stop the arrays before
the call.

## Inverses and matrix functions inside an expression

An inverse may sit inside a larger expression, such as $A B^{-1}$. Its derivative uses
$\mathrm{d}(B^{-1}) = -B^{-1}\,\mathrm{d}B\,B^{-1}$, with the one LU factorization of
$B$ that the plan computed.

```python
import jax
import jax.numpy as jnp
import numpy as np

import structax as stx

jax.config.update("jax_enable_x64", True)
rng = np.random.default_rng(1)
a, da, db = (jnp.asarray(rng.standard_normal((4, 4))) for _ in range(3))
b = jnp.asarray(rng.standard_normal((4, 4)) + 4 * np.eye(4))
x = jnp.asarray(rng.standard_normal(4))


def structured(a, b):
    M = stx.dense(a) @ stx.inv(stx.dense(b))
    action, trace = stx.compute((M @ x, stx.trace(M)))
    return action.sum() + trace


def dense(a, b):
    M = a @ jnp.linalg.inv(b)
    return (M @ x).sum() + jnp.trace(M)


_, tangent = jax.jvp(structured, (a, b), (da, db))
np.testing.assert_allclose(tangent, jax.jvp(dense, (a, b), (da, db))[1], rtol=1e-10)
for got, want in zip(jax.grad(structured, (0, 1))(a, b), jax.grad(dense, (0, 1))(a, b)):
    np.testing.assert_allclose(got, want, rtol=1e-10)
```

B may be structured. Here it is a tridiagonal matrix plus a diagonal, which the plan
combines into one banded matrix. $A B^{-1} x$ and $\log\det B$ share one banded
Cholesky factor, and the gradient reuses it: the reverse pass solves with $B^{\mathsf H}$
through the same triangular factors, and no factorization is differentiated.

```python
import jax
import jax.numpy as jnp
import numpy as np

import structax as stx

jax.config.update("jax_enable_x64", True)
rng = np.random.default_rng(3)
n = 200
off = jnp.full(n - 1, -1.0)
a = jnp.asarray(rng.standard_normal((n, n)) / np.sqrt(n))
x = jnp.asarray(rng.standard_normal(n))
d = jnp.asarray(rng.uniform(0.5, 1.0, n))


def operator(d):
    tridiagonal = stx.banded((off, jnp.full(n, 2.0), off), (-1, 0, 1))
    return stx.assume(tridiagonal + stx.diag(d), stx.positive_definite)


def structured(d):
    B = operator(d)
    queries = (stx.dense(a) @ stx.inv(B) @ x, stx.logdet(B))
    action, logdet = stx.compute(queries, limits=stx.Limits(max_dense_entries=0))
    return action.sum() + logdet


def dense(d):
    B = jnp.diag(2.0 + d) + jnp.diag(off, 1) + jnp.diag(off, -1)
    return (a @ jnp.linalg.solve(B, x)).sum() + jnp.linalg.slogdet(B)[1]


np.testing.assert_allclose(jax.grad(structured)(d), jax.grad(dense)(d), rtol=1e-9)
B = operator(d)
M = stx.dense(a) @ stx.inv(B)
queries = (M @ x, stx.logdet(B))
tree = stx.explain(
    queries, limits=stx.Limits(max_dense_entries=0), names={B: "B", M: "M"}, brief=True
)
print(tree)
```

```text
apply(M, y)
  apply_product  (M)
    through_a_form  (B)
      through_combined_leaf  (B)  [shared by apply(M, y), logdet(B)]
        combine_terms  (B)  [shared by apply(M, y), logdet(B)]
        banded_cholesky  (the combination of B)  [shared by apply(M, y), logdet(B)]
      apply_product  (B)
        solve_banded_triangular  (the basis of B)
        solve_banded_triangular  (the basis of B, adjoint)
    apply_leaf  (M.factors[0])
logdet(B)
  through_a_form  (B)
    through_combined_leaf  (B)  [shared]
    logdet_congruent  (B)
      logabsdet_banded_triangular  (the basis of B)
        diagonal_structured  (the basis of B)
        logabsdet_leaf  (intermediate of the basis of B)
```

A matrix function of a Hermitian operator, such as `stx.expm` or `stx.linalg.sqrtm`, is
differentiated through its unitary eigenbasis with divided differences of the function
(the Daleckii–Krein formula; see [Higham, *Functions of Matrices*, SIAM 2008,
§3.2](https://doi.org/10.1137/1.9780898717778)), also when it is one factor of a
product. The mathematical derivative applies along
directions that keep the operand Hermitian; forward and reverse mode still agree as
transposes on any direction.

```python
import jax
import jax.numpy as jnp
import numpy as np

import structax as stx

jax.config.update("jax_enable_x64", True)
rng = np.random.default_rng(2)
g, c, ds, dc = (jnp.asarray(rng.standard_normal((4, 4))) for _ in range(4))
s, x = (g + g.T) / 4, jnp.asarray(rng.standard_normal(4))


@stx.compute
def structured(s, c):
    E = stx.expm(stx.dense(s, stx.hermitian))
    return stx.dense(c) @ E @ x


def dense(s, c):
    return c @ jax.scipy.linalg.expm(s) @ x


_, tangent = jax.jvp(structured, (s, c), (ds, dc))
np.testing.assert_allclose(tangent, jax.jvp(dense, (s, c), (ds, dc))[1], rtol=1e-9)
gradient = jax.grad(lambda s: structured(s, c).sum())(s)
np.testing.assert_allclose(gradient, jax.grad(lambda s: dense(s, c).sum())(s), rtol=1e-9)

# Without the Hermitian promise, the derivative can use the saved Schur form.
general_gradient = jax.grad(lambda s: stx.compute(stx.dense(c) @ stx.expm(stx.dense(s)) @ x).sum())(
    s
)
np.testing.assert_allclose(general_gradient, jax.grad(lambda s: dense(s, c).sum())(s), rtol=1e-9)
```

The derivative is planned before execution and reuses the saved eigen or Schur form.
A second derivative of this spectral action raises `stx.Unsupported`.

Least-squares solutions and pseudoinverses are differentiated with the three-term
formula of [Golub and Pereyra, *The Differentiation of Pseudo-Inverses and Nonlinear
Least Squares Problems Whose Variables Separate*, SIAM J. Numer. Anal. 1973](https://doi.org/10.1137/0710036),
written as further least-squares queries with the operator held fixed.

## Derivatives of Krylov and Taylor actions

A named method that evaluates $f(A)\,b$ approximately has the derivative of its own
approximation, which is planned like any other query.

`stx.methods.LanczosFunction` and `stx.methods.ArnoldiFunction` build an orthonormal
Krylov basis $Q_k$ and return $Q_k f(Q_k^{\mathsf H} A Q_k) Q_k^{\mathsf H} b$. The
derivative holds $Q_k$ fixed and differentiates that expression, with Fréchet divided
differences of $f$ on the small projection (repeated nodes included); no Lanczos or
Arnoldi iteration and no eigenvector is differentiated.

In exact arithmetic this is the full derivative of $f(A)\,b$ when the basis is complete,
or when the variation stays inside the held invariant subspace. Otherwise it is the
derivative of the projected model, and the directions outside the subspace are projected
out; at early breakdown, and for a zero right-hand side, whose held subspace is empty,
that loss can be large. Primal convergence alone does not certify that the derivative has
converged, and directions outside the subspace need more steps. The small projection may
be formed under `Limits(max_dense_entries=0)`; $A$ is not formed.

With `ArnoldiFunction`, more steps can also make the derivative less accurate. In floating
point its accuracy depends on the spectrum and conditioning of $Q_k^{\mathsf H} A Q_k$.
It can be lost as `num_steps` grows, for complete and partial bases alike, and earlier in
single precision or for nonnormal operators. Structax therefore checks the derivative with
respect to $A$ for each right-hand side. It evaluates the derivative again with the
eigenvalues of the projection and the divided differences perturbed at the level of
rounding, and returns NaN if the change, together with the cancellation in the sum,
exceeds $\sqrt\varepsilon$ relative to the derivative.

The check estimates conditioning from one perturbation and is not an error bound. It can
reject an accurate derivative, and a derivative near or below the rounding and underflow
levels can be finite without relative accuracy. The value and its `Status` do not change,
so `Status.OK` does not promise a finite derivative. If the derivative is NaN, take fewer
steps or use double precision. For the exponential, use `exp_action`: its derivatives and
those of `stx.linalg.phi_actions` go through the matrix exponential of the projection and
skip this check. The [`ArnoldiFunction` reference](../reference/methods.md#structax.methods.ArnoldiFunction)
states the thresholds.

`stx.linalg.rational_action` holds the poles and weights fixed. Its derivative is exact for that
rational function: $x_j = (A - \sigma_j I)^{-1} b$ changes by
$(A - \sigma_j I)^{-1} (\mathrm{d}b - \mathrm{d}A\, x_j)$, and the reverse mode solves one
adjoint system for each pole. It says nothing about the derivative of the approximation
error. A pole that depends on a traced value is refused.

`stx.linalg.phi_sum(A, B0, ..., Bp, method=stx.methods.TaylorExp(...))` differentiates through the
block Fréchet identity

$$
\mathrm{d}\big(\varphi_j(A)\big)\,B = \big[\varphi_j(\mathcal A)\big]_{12}\,B,\qquad
\mathcal A = \begin{bmatrix} A & \mathrm{d}A \\ 0 & A \end{bmatrix},
$$

applied at the Taylor degree and scaling of the primal, with operator actions and vector
storage throughout. It approximates the analytic derivative to that Taylor accuracy, and
the adaptive stopping choices are held fixed; raise `max_terms` or `num_substeps` when the
derivative needs more accuracy than the value. Complex inputs use real-Hilbert
pullbacks.

## Samples and estimators

`stx.sample(K, key)` returns $L z$, where $z$ is drawn from `key` and $L L^{H} = K$ is the
square root the plan chose. A draw is defined by that factor, so its derivative is the
derivative of the factor: for a dense positive definite $K$ the plan takes the Cholesky
factor, and the derivative is that of the Cholesky factorization with $z$ held fixed.
This is the one place where Structax differentiates a factorization. A different
structure can lead to a different square root, and so to a different derivative of
each draw, while the distribution of the draws is the same.

```python
import jax
import jax.numpy as jnp
import numpy as np

import structax as stx

jax.config.update("jax_enable_x64", True)
rng = np.random.default_rng(3)
g, h = rng.standard_normal((2, 5, 5))
base, bump = jnp.asarray(g @ g.T + 5 * np.eye(5)), jnp.asarray(h @ h.T)
key, w = jax.random.key(0), jnp.asarray(rng.standard_normal(5))


@stx.compute
def draw(t):
    return stx.sample(stx.dense(base + t * bump, stx.positive_definite), key)


def dense_draw(t):
    z = jax.random.normal(key, (5,), dtype=base.dtype)
    return jnp.linalg.cholesky(base + t * bump) @ z


np.testing.assert_allclose(draw(0.5), dense_draw(0.5), rtol=1e-12)
gradient = jax.grad(lambda t: w @ draw(t))(0.5)
np.testing.assert_allclose(gradient, jax.grad(lambda t: w @ dense_draw(t))(0.5), rtol=1e-10)
_, tangent = jax.jvp(draw, (0.5,), (1.0,))
np.testing.assert_allclose(tangent, jax.jvp(dense_draw, (0.5,), (1.0,))[1], rtol=1e-10)
print(stx.plan(stx.sample(stx.dense(base, stx.positive_definite), key)).explain(brief=True))
```

```text
sample(K)
  sample_from_sqrt_factor  (K)
    cholesky  (K)
    apply_leaf  (the square-root factor of K)
```

The same key gives the same $z$ in the primal and in both derivatives, which is the
reparameterization gradient.

### What an estimator's derivative computes

A named estimator returns a random estimate $\hat f(A; z)$ of a target $f(A)$, such as
$\operatorname{tr} A$ or $\log\det A$, from the probes $z$ its key draws. Its
derivative is one of three different quantities, and `plan.derivative_semantics` and
`plan.explain()` report which one for each output.

1.  The derivative of the stochastic approximation, reported as `"approximation"`:
    $\partial_A \hat f(A; z)$ with the key and probes fixed. `stx.methods.Hutchinson`
    differentiates its probe average, and `stx.methods.SLQ` by default differentiates
    its finite Gauss quadrature. This is the gradient of the function the plan returns
    for that key, so it composes with any consumer.

2.  The derivative of the mathematical target, reported as `"target"`: an estimate of
    $\partial_A f(A)$ that is not the derivative of the returned value.
    `SLQ(derivative="logdet")` with `inner_method=None` gives the deterministic exact
    target $\operatorname{tr}(K^{-1}\,\mathrm{d}K)$. With exact actions, HutchPP, XTrace
    and XDiag hold their sketch basis $Q$ fixed and do not differentiate a QR
    factorization.

    With $P = I - QQ^H$ and $g$ the residual probes,
    $\operatorname{tr}(Q^H\,\mathrm{d}A\,Q) + \mathbb{E}[g^H P\,\mathrm{d}A\,P g] =
    \operatorname{tr}(\mathrm{d}A)$ for a trace, and with each leave-one-out basis $Q$
    and sign probe $z$, $\operatorname{diag}(QQ^H\,\mathrm{d}A) + \mathbb{E}[\bar z
    \odot (I - QQ^H)\,\mathrm{d}A\,z] = \operatorname{diag}(\mathrm{d}A)$ for XDiag's
    diagonal, so their derivative is a stochastic unbiased estimate of the target's
    derivative.

    When XTrace or XDiag sweep every coordinate, the estimate and its derivative are
    exact and reported as `"exact"`.

3.  A surrogate gradient, reported as `"surrogate"`: the target up to inner solver
    tolerance. A named `inner_method` solves the inverse actions by an iteration, and
    `SLQ(derivative="logdet", inner_method=...)` also samples Jacobi's trace on the same
    probes, as `stx.methods.Auto()` does when it selects SLQ. A solve by an iterative
    method such as `stx.methods.CG` is reported the same way, since its derivative
    solves to the same tolerance.

Forward and reverse mode are transposes on every direction for all three.

The difference matters as soon as the estimate enters a nonlinear function. Write
$\hat\ell(\theta)$ for the SLQ estimate of $\ell(\theta) = \log\det K(\theta)$. With
`derivative="logdet"`, the chain rule gives $\hat\ell\,\nabla\ell$ as the gradient of
$\tfrac12\hat\ell^2$: the estimate multiplies the target's gradient. Its Jacobian has
the antisymmetric part
$\tfrac12(\nabla\ell\,\nabla\hat\ell^{T} - \nabla\hat\ell\,\nabla\ell^{T})$, which is
nonzero whenever the two gradients are not parallel, so the field is the gradient of no
function. A `"target"` or `"surrogate"` derivative is consistent, and unbiased for a
stochastic target, only through an affine consumer, such as the log marginal likelihood
of a Gaussian process. For a nonlinear consumer, the default fixed-key
`SLQ(derivative="quadrature")` gives the gradient of $\tfrac12\hat\ell^2$ for that key.
The block measures the curl $\partial_2 g_1 - \partial_1 g_2$ of both gradient fields
from first derivatives.

```python
import jax
import jax.numpy as jnp

import structax as stx

jax.config.update("jax_enable_x64", True)
key = jax.random.key(4)


def logdet(theta, derivative):
    a = jnp.array([[2.0 + theta[0], theta[1]], [theta[1], 3.0]])
    method = stx.methods.SLQ(1, num_steps=1, derivative=derivative)
    return stx.logdet(stx.dense(a, stx.positive_definite), method=method, key=key)


def curl(derivative, theta, h=1e-5):
    """∂g₁/∂θ₂ − ∂g₂/∂θ₁ for g, the gradient of ½ ℓ̂², by central differences."""
    g = jax.grad(lambda t: 0.5 * stx.compute(logdet(t, derivative)) ** 2)
    e1, e2 = jnp.array([h, 0.0]), jnp.array([0.0, h])
    return ((g(theta + e2) - g(theta - e2))[0] - (g(theta + e1) - g(theta - e1))[1]) / (2 * h)


theta = jnp.array([0.3, 0.4])
for derivative in ("logdet", "quadrature"):
    (entry,) = stx.plan(logdet(theta, derivative)).derivative_semantics
    print(f"{derivative}: {entry.kind}, |curl| = {abs(float(curl(derivative, theta))):.3f}")
```

```text
logdet: target, |curl| = 0.331
quadrature: approximation, |curl| = 0.000
```

Second derivatives need an exact first derivative. An output's kind is not `"exact"`
when its own method, or a method or numerical rule selected below it, approximates, even
if its own derivative rule is exact. A Hessian, a
Hessian-vector product, `jax.hessian`, `jax.jvp` over `jax.grad`, a PyTorch double
backward and `explain` or `cost` with `derivative="hvp"` or `"hessian"` raise
`stx.Unsupported` naming the estimator of each differentiated output whose kind is not
`"exact"`, before any second derivative rule runs. Another output of the same plan with
an exact derivative keeps these second derivatives when the estimated output is not
differentiated. PyTorch double backward is available only through a plan with a single
scalar output, so in PyTorch such an exact sibling has no second derivative either;
JAX's `jax.jvp` over `jax.grad` gives it one.

`jax.grad` over `jax.jvp` and nested `jax.jvp` differentiate the plan's tangent, which
does not show which outputs are used afterwards. A plan with an estimated floating output
refuses them with `second derivatives of a plan with an estimated output require a scalar
mixed variation`, and names its estimators when every floating output has a non-exact
kind. For exact second derivatives of one output of such a plan, use `jax.jvp` over
`jax.grad`.

### SLQ log determinants

`stx.methods.SLQ(num_probes, num_steps=k)` by default differentiates the value it returns: the finite
Gauss quadrature for that key and those $k$ Lanczos steps. For an operator of order $n$
the derivative stores $O(nk)$ entries per probe and works under `Limits(max_dense_entries=0)`.

??? info "Why this is the derivative"

    For a nonzero probe $z$, let $\theta_i,w_i$ be the $r$ active Gauss nodes and weights
    for its spectral measure, with $\sum_i w_i=\|z\|^2$. Fix the polynomial $p$ of
    degree at most $2r-1$ with $p(\theta_i)=\log\theta_i$ and $p'(\theta_i)=1/\theta_i$.
    The value and first variation of $\sum_i w_i(\log\theta_i-p(\theta_i))$
    vanish term by term as the nodes and weights vary. Gauss quadrature integrates
    $p$ exactly, so the fixed-probe derivative in a Hermitian direction $E$ is
    $z^H L_p(A,E)z$, where $L_p$ is the Fréchet derivative of $p$.
    See [Golub and Welsch, *Calculation of Gauss Quadrature Rules*, Math. Comp. 1969, §1](https://doi.org/10.1090/S0025-5718-69-99647-1).

    The implementation evaluates this variation in the Lanczos basis. The
    Daleckii–Krein formula gives the derivative of the small projected logarithm
    from divided differences of $\log$, using $1/\theta$ at equal nodes. A backward
    three-term recurrence accounts for the change of basis when the final Lanczos
    residual is nonzero. At invariant-subspace termination that contribution vanishes.
    See [Tropp, *Matrix Analysis*, lecture notes 2022, Theorem 14.13](https://tropp.caltech.edu/notes/Tro22-Matrix-Analysis-LN.pdf).

To differentiate the log determinant itself instead, set `derivative="logdet"`. With
`inner_method=None` this uses Jacobi's formula
$\mathrm{d}\log\det K = \operatorname{tr}(K^{-1}\,\mathrm{d}K)$ exactly; with
`inner_method=method` it estimates that trace on the same probes. For a single probe,
the two gradients can have opposite signs. When `method=stx.methods.Auto()` selects SLQ, it
sets `derivative="logdet"` and supplies the inner method.

The inner method and the derivative mode are independent:

| SLQ settings | Derivative | Kind | Inverse actions in the primal |
|---|---|---|---|
| Defaults | Finite fixed-key quadrature | `"approximation"` | Exact solves |
| `inner_method=cg` | Finite fixed-key quadrature, with CG solves | `"surrogate"` | CG solves |
| `derivative="logdet"` | Exact Jacobi trace | `"target"` | Exact solves |
| `derivative="logdet", inner_method=cg` | Jacobi trace estimated on the same probes | `"surrogate"` | CG solves |

When K has no inverse terms, `inner_method` does no work in the primal `logdet(K)`.
For `logdet(inv(K))`, it evaluates the inverse actions used by Lanczos. In either derivative mode,
inverse variations use mathematical solve identities; no iteration is differentiated.

## Roots and optima

Both `find_root` and `minimize` accept `atol=1e-10` and `max_iterations=50`. The tolerance
bounds the absolute residual norm for `find_root` and the gradient norm for `minimize`.

`structax.implicit.find_root(residual, x0, *args, jacobian=...)` solves
$F(x, \theta) = 0$ by damped Newton steps, each a Structax solve with the Jacobian you
supply as an operator. The Newton iteration is not differentiated. At a regular root
the implicit function theorem gives

$$
\frac{\partial x}{\partial \theta} = -\left(\frac{\partial F}{\partial x}\right)^{-1}
\frac{\partial F}{\partial \theta},
$$

which is one more solve with the Jacobian at the solution, or with its adjoint in
reverse mode. Pass the parameters you differentiate through `args`. Here the Jacobian
of a nonlinear 1-D boundary-value problem is tridiagonal.

```python
import jax
import jax.numpy as jnp
import numpy as np

import structax as stx
from structax.implicit import find_root

jax.config.update("jax_enable_x64", True)
rng = np.random.default_rng(4)
b, w = jnp.asarray(rng.standard_normal((2, 50)))
off = -jnp.ones(49)


def residual(x, theta):  # L x + theta x^3 - b, with L = tridiag(-1, 2, -1)
    return jnp.convolve(x, jnp.array([-1.0, 2.0, -1.0]), mode="same") + theta * x**3 - b


def jacobian(x, theta):
    return stx.banded((2 + 3 * theta * x**2, off, off), (0, -1, 1), stx.positive_definite)


def solve(theta):
    no_dense = stx.Limits(max_dense_entries=0)
    return find_root(residual, jnp.zeros(50), theta, jacobian=jacobian, limits=no_dense)


x = solve(0.3)
expected = -jnp.linalg.solve(*jax.jacobian(residual, (0, 1))(x, 0.3))
np.testing.assert_allclose(jax.jvp(solve, (0.3,), (1.0,))[1], expected, rtol=1e-9)
np.testing.assert_allclose(jax.grad(lambda t: w @ solve(t))(0.3), w @ expected, rtol=1e-9)
answer = find_root.results(residual, jnp.zeros(50), 0.3, jacobian=jacobian)
print(answer.status_name, int(answer.diagnostics.iterations) < 50)
```

```text
OK True
```

`find_root` returns the root itself, NaN if it was not found;
`find_root.results(...)` returns it with its status and diagnostics, as `stx.results`
does for queries.

`minimize(objective, x0, *args, hessian=...)` finds a minimum of a real scalar
objective in the same way, with the Hessian in place of the Jacobian. Below, a
regularized logistic-type loss has Hessian $A^{T} D A + \lambda I$, which is
written as an operator so that the solves use it as it stands. The derivative of the
optimal value with respect to $\lambda$ is $\tfrac12 \lVert x^\star \rVert^2$, by the
envelope theorem.

```python
import jax
import jax.numpy as jnp
import numpy as np

import structax as stx
from structax.implicit import minimize

jax.config.update("jax_enable_x64", True)
rng = np.random.default_rng(5)
A, y = jnp.asarray(rng.standard_normal((40, 8))), jnp.asarray(rng.standard_normal(40))


def objective(x, lam):
    return jnp.sum(jnp.logaddexp(0.0, A @ x - y)) + 0.5 * lam * x @ x


def hessian(x, lam):
    weights = jax.nn.sigmoid(A @ x - y) * jax.nn.sigmoid(y - A @ x)
    gram = stx.dense(A).H @ stx.diag(weights) @ stx.dense(A)
    return stx.assume(gram + lam * stx.identity(8), stx.positive_definite)


def fit(lam):
    return minimize(objective, jnp.zeros(8), jnp.asarray(lam), hessian=hessian)


x = fit(0.7)
expected = -jnp.linalg.solve(*jax.jacobian(jax.grad(objective), (0, 1))(x, 0.7))
np.testing.assert_allclose(jax.jvp(fit, (0.7,), (1.0,))[1], expected, rtol=1e-8)
np.testing.assert_allclose(jax.grad(lambda t: objective(fit(t), t))(0.7), 0.5 * x @ x, rtol=1e-8)
```

`minimize` checks by default that the point it returns is a minimum, not only a
stationary point, from the Hessian you supplied; `verify_minimum=False` skips that
check. A root that is not found has status `NOT_CONVERGED` or `UNRESOLVED`, a NaN value
and NaN derivatives. `find_root` and `minimize` also accept PyTorch tensors, with reverse mode
through `torch.autograd`.

## PyTorch

The same operators, queries and rules run on PyTorch tensors, and `torch.autograd`
receives the same derivative rules as JAX.

```python
import torch

import structax as stx

torch.manual_seed(0)
n, r = 100, 4
d = (torch.rand(n, dtype=torch.float64) + 1).requires_grad_()
U = (torch.randn(n, r, dtype=torch.float64) / n**0.5).requires_grad_()
y = torch.randn(n, dtype=torch.float64)

K = stx.diag(d, stx.positive_definite) + stx.low_rank(U)
fit, logdet = stx.compute((stx.quadratic_form(stx.inv(K), y), stx.logdet(K)))
grads = torch.autograd.grad(0.5 * (fit + logdet), (d, U))

dense = torch.diag(d) + U @ U.T
loss = 0.5 * (y @ torch.linalg.solve(dense, y) + torch.linalg.slogdet(dense)[1])
for got, want in zip(grads, torch.autograd.grad(loss, (d, U))):
    torch.testing.assert_close(got, want, rtol=1e-10, atol=1e-12)
print(bool(fit.detach() > 0), grads[0].shape, grads[1].shape)
```

```text
True torch.Size([100]) torch.Size([100, 4])
```

`find_root(..., inner_method=stx.methods.GMRES())` selects the Newton linear solver.
`minimize(..., method=None, inner_method=stx.methods.CG())` uses Newton steps, while
`method=BFGS()` or `method=LBFGS(history_size=10)` selects a quasi-Newton optimizer.
`derivative_method=` controls implicit differentiation independently; `"direct"`
selects exact solves with the same default formation budget as an unspecified
direct derivative. `ndims=` identifies independent leading batch axes for
`find_root`, `minimize` and `fixed_point`. See the
[implicit reference](../reference/implicit.md).
