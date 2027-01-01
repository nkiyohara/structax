# Frameworks and backends

Structax runs on JAX, PyTorch and NumPy. The input arrays select the backend: the
same operators, queries and rules plan and run on JAX arrays, PyTorch tensors and NumPy
arrays. The adapters in `structax.interop` convert model parameters to flat
coordinates, wrap linear layers as operators, and convert sparse matrices and Lineax
operators. Core Structax does not import an adapter, and each adapter depends only on
its own library.

## Compiled functions

`@stx.compute` turns a function that returns queries into one that returns their
values. It can be placed under each framework's compiler: Structax plans while the
compiler traces, and the compiled program contains only the array operations of the
plan.

=== "JAX"

    ```python
    import jax
    import jax.numpy as jnp
    import numpy as np

    import structax as stx

    jax.config.update("jax_enable_x64", True)


    @jax.jit
    @stx.compute
    def gaussian_terms(d, U, y):
        K = stx.diag(d, stx.positive_definite) + stx.low_rank(U)  # diag(d) + U Uᵀ
        K_inv = stx.inv(K)
        return K_inv @ y, stx.logdet(K), stx.diagonal(K_inv)


    rng = np.random.default_rng(0)
    n, k = 1000, 10
    d = jnp.asarray(rng.uniform(1.0, 2.0, n))
    U = jnp.asarray(rng.standard_normal((n, k)))
    y = jnp.asarray(rng.standard_normal(n))

    x, logdet, precision_diag = gaussian_terms(d, U, y)
    gradient = jax.grad(lambda d: gaussian_terms(d, U, y)[1])(d)
    print(x.shape, precision_diag.shape, gradient.shape)
    ```

    ```text
    (1000,) (1000,) (1000,)
    ```

    `jax.grad`, `jax.vmap` and `jax.jvp` go through the decorated function too.

=== "Equinox"

    ```python
    import equinox as eqx
    import jax
    import jax.numpy as jnp
    import numpy as np

    import structax as stx

    jax.config.update("jax_enable_x64", True)


    class Prior(eqx.Module):
        log_d: jax.Array
        U: jax.Array

        def covariance(self):
            return stx.diag(jnp.exp(self.log_d), stx.positive_definite) + stx.low_rank(self.U)


    @eqx.filter_jit
    @stx.compute
    def gaussian_terms(prior, y):
        K = prior.covariance()
        return stx.inv(K) @ y, stx.logdet(K)


    rng = np.random.default_rng(0)
    n, k = 1000, 10
    prior = Prior(jnp.asarray(rng.uniform(0.0, 0.7, n)), jnp.asarray(rng.standard_normal((n, k))))
    y = jnp.asarray(rng.standard_normal(n))

    x, logdet = gaussian_terms(prior, y)
    grads = eqx.filter_grad(lambda p: gaussian_terms(p, y)[1])(prior)
    print(x.shape, grads.log_d.shape, grads.U.shape)
    ```

    ```text
    (1000,) (1000,) (1000, 10)
    ```

=== "PyTorch"

    ```python
    import torch

    import structax as stx


    @torch.compile
    @stx.compute
    def gaussian_terms(d, U, y):
        K = stx.diag(d, stx.positive_definite) + stx.low_rank(U)  # diag(d) + U Uᵀ
        K_inv = stx.inv(K)
        return K_inv @ y, stx.logdet(K), stx.diagonal(K_inv)


    torch.manual_seed(0)
    n, k = 1000, 10
    d = (1 + torch.rand(n, dtype=torch.float64)).requires_grad_()
    U = torch.randn(n, k, dtype=torch.float64)
    y = torch.randn(n, dtype=torch.float64)

    x, logdet, precision_diag = gaussian_terms(d, U, y)
    logdet.backward()
    print(tuple(x.shape), tuple(precision_diag.shape), tuple(d.grad.shape))
    ```

    ```text
    (1000,) (1000,) (1000,)
    ```

    To compile one set of queries without a decorated function, plan them and call
    `Plan.compile()`. The compiled plan runs the numerical program through
    `torch.compile` (or `jax.jit` for JAX arrays) and accepts any queries of the same
    structure:

    ```python
    import torch

    import structax as stx

    torch.manual_seed(0)
    n, k = 1000, 10
    U = torch.randn(n, k, dtype=torch.float64)
    y = torch.randn(n, dtype=torch.float64)


    def queries(d):
        K = stx.diag(d, stx.positive_definite) + stx.low_rank(U)
        return stx.inv(K) @ y, stx.logdet(K)


    compiled = stx.plan(queries(1 + torch.rand(n, dtype=torch.float64))).compile()
    for scale in (1.0, 2.0, 3.0):
        x, logdet = compiled(queries(scale + torch.rand(n, dtype=torch.float64)))
    print(type(compiled).__name__, tuple(x.shape))
    ```

    ```text
    CompiledPlan (1000,)
    ```

=== "NumPy / SciPy"

    ```python
    import numpy as np

    import structax as stx


    @stx.compute
    def gaussian_terms(d, U, y):
        K = stx.diag(d, stx.positive_definite) + stx.low_rank(U)  # diag(d) + U Uᵀ
        K_inv = stx.inv(K)
        return K_inv @ y, stx.logdet(K), stx.diagonal(K_inv)


    rng = np.random.default_rng(0)
    n, k = 1000, 10
    d, U = rng.uniform(1.0, 2.0, n), rng.standard_normal((n, k))
    y = rng.standard_normal(n)

    with stx.use_backend("numpy"):
        x, logdet, precision_diag = gaussian_terms(d, U, y)
    print(type(x).__name__, x.shape, precision_diag.shape)
    ```

    ```text
    ndarray (1000,) (1000,)
    ```

    NumPy plans run eagerly and have no derivatives.

The decorated function keeps the `ComputeFunction` methods `.results(...)`,
`.plan(...)`, `.explain(...)`, `.cost(...)` and `.diagram(...)`, which take the same
arguments as the function; see [Planning and limits](planning-and-limits.md#diagrams).

### Choosing the compilation boundary

Put `@torch.compile(fullgraph=True, isolate_recompiles=True)` above
`@stx.compute` when the inputs are
tensors or module parameters and the function builds queries. A cold call can
plan during capture. Use `plan.compile()` when you already have a plan and
want to pass new queries with that structure. Different plans can have identical
tensor signatures and still execute different code.

Give each separately compiled builder its own compilation budget.
PyTorch shares a cache by Python code object. Without
[`isolate_recompiles=True`](https://docs.pytorch.org/docs/stable/generated/torch.compile.html),
different builders can exhaust the same limit and a full-graph call can fail.
`plan.compile()` supplies that option by default. The limit still applies to
changes in shape and configuration within a single compilation.

You can pass a prebuilt `stx.factor` handle to a compiled `@stx.compute` function,
including one that queries an update such as `F + stx.low_rank(U)`. The handle
keeps a snapshot of its inputs. To differentiate a loss with respect to the
current matrix on every step, build the factor inside the query builder or
in the compiled caller. The latter lets several builders share one factor.

```python
import torch
import structax as stx


@stx.compute
def solve(F, b):
    return stx.solve(F, b)


@stx.compute
def logdet(F):
    return stx.logdet(F)


@torch.compile(fullgraph=True, isolate_recompiles=True)
def loss(A, b):
    K = stx.dense(A, stx.positive_definite)
    F = stx.factor(K, for_queries=(stx.solve, stx.logdet))
    return b @ solve(F, b) + logdet(F)
```

The same pattern works for a diagonal, a Kronecker product or a diagonal
plus a low-rank update. A failed positive-definiteness check sets
`F.status` to `stx.Status.VIOLATED`. The solve and log determinant propagate
NaNs. To roll back before querying, use `F = stx.recover(F, previous)` with a
previous handle of the same structure and static metadata. You can roll back
other state at the same time with
`F, x = stx.recover((F, x), (previous, previous_x))`.

Consume a handle created inside a full graph before returning from the
compiled function. Return tensors such as the solve, log determinant or
status. PyTorch 2.15 and 2.16 cannot reconstruct a newly created `Factored`
as a graph output. Put scalar-weighted expressions such as
`stx.diag(d) + 2.5 * stx.low_rank(U)` inside the `@stx.compute` builder.
Their dtype promotion can break capture in the outer compiled caller.
With `fullgraph=False`, factor construction and recovery of handles can
run eagerly so that the handle remains usable after a graph break.

### Compiling a streaming filter step

[`OnlineFilter.step`](state-space-and-control.md#filtering-one-observation-at-a-time)
compiles with `fullgraph=True`. The compiled function takes a state and an observation
and returns the next state, which goes into the next call. The first call conditions the
initial prior, and the second predicts and updates.

```python
import torch

import structax as stx
from structax.state_space import LinearGaussianStateSpace

F = torch.tensor([[1.0, 0.1], [0.0, 1.0]], dtype=torch.float64)  # position, velocity
Q = 0.01 * torch.eye(2, dtype=torch.float64)
H = torch.tensor([[1.0, 0.0]], dtype=torch.float64)  # only the position is observed
R = torch.tensor([[0.1]], dtype=torch.float64)
model = LinearGaussianStateSpace(F, Q, H, R)


@torch.compile(fullgraph=True, isolate_recompiles=True)
def step(state, y):
    return stx.recover(state.step(y), state)  # a failed step keeps the previous state


y = torch.tensor([[1.2], [0.7]], dtype=torch.float64)
state = step(model.online(), y[0])
state = step(state, y[1])

batch = model.filter(y)
torch.testing.assert_close(state.mean(), batch.means[-1])
torch.testing.assert_close(state.covariance, batch.covariances[-1])
torch.testing.assert_close(state.log_likelihood, batch.log_likelihood)
print(stx.Status(int(state.status)).name)
```

```text
OK
```

Each of these two calls can compile a graph, because the initial state and a returned
state may lay out their tensors differently in memory. Later calls with the same shapes
reuse the second graph.

??? success "Checked: a third call does not compile again"

    ```python
    with torch.compiler.set_stance("fail_on_recompile"):
        state = step(state, torch.tensor([0.9], dtype=torch.float64))
    assert state.status == stx.Status.OK
    ```

Gradients pass through the compiled calls. Build the model from the parameter outside the
compiled step. Here the two calls give the log-likelihood of two observations and its
derivative with respect to the log of the process noise:

```python
import torch

from structax.state_space import LinearGaussianStateSpace

eye = torch.eye(2, dtype=torch.float64)
F = torch.tensor([[1.0, 0.1], [0.0, 1.0]], dtype=torch.float64)
H = torch.tensor([[1.0, 0.0]], dtype=torch.float64)
R = torch.tensor([[0.1]], dtype=torch.float64)
y = torch.tensor([[1.2], [0.7]], dtype=torch.float64)


@torch.compile(fullgraph=True, isolate_recompiles=True)
def step(state, y):
    return state.step(y)


log_q = torch.tensor(-4.0, dtype=torch.float64, requires_grad=True)
model = LinearGaussianStateSpace(F, torch.exp(log_q) * eye, H, R)
state = step(model.online(), y[0])
state = step(state, y[1])
(gradient,) = torch.autograd.grad(state.log_likelihood, log_q)

batch = LinearGaussianStateSpace(F, torch.exp(log_q) * eye, H, R).filter(y)
(expected,) = torch.autograd.grad(batch.log_likelihood, log_q)
torch.testing.assert_close(state.log_likelihood, batch.log_likelihood)
torch.testing.assert_close(gradient, expected)
```

For a missing observation, pass `mask=` with a boolean tensor to `step`, and a finite
placeholder in `y`.

### Sparse patterns under `torch.compile`

A `static_sparse` pattern is part of the structure. On PyTorch its Cholesky, LDL and
LU factorizations, triangular solves and selected inversion run one level of the
elimination tree at a time, and they compile with `fullgraph=True`. Each pattern gets
its own graph, even when two patterns have the same tensor shapes, and later calls with
the same pattern reuse it. The graph grows with the number of levels, so prefer eager
execution for a large pattern with a deep tree.

These factorizations bound the error of each pivot, including the error it inherits from
earlier pivots, and fail when the pivot is not larger. The bound holds to first order in
the roundoff and for the worst case of every rounding. A positive definite matrix with n
dense rows can therefore fail once its condition number nears 1 / (n ε), with ε the machine
epsilon. Use `float64`, or add a larger diagonal shift. NumPy and JAX test a pivot only
against its own updates, so they still factor some nearly singular matrices that PyTorch
refuses.

### Decorated methods and compiled builders

A decorated method on a module defined at module scope follows the parameters of
its receiver after `copy.deepcopy`, a pickle round trip or `torch.save` and reload.
This holds before and after its first call. Standard Python serialization rules
for the surrounding class and any captured functions still apply.

A decorated method binds like a function. `model.f(x)`, `Model.f(model, x)` and,
for a decorated `__call__`, `model(x)` give the builder the same receiver, and
`argnums` counts only the arguments after it: `argnums=0` selects `x`. The bound
`model.f` keeps `.plan`, `.explain`, `.results` and `.with_options` and stores nothing
on `model`. Inspect and switch check levels outside `torch.compile(fullgraph=True)`:
planning or explaining inside the captured frame fails, and so does creating a new
`.with_options(...)` variant there. Bind `fast = model.f.with_options(verify_residuals=False)` before
compiling and call `fast(x)` inside. A `torch.nn.Module` with a decorated
`forward` compiles `model(x)` with its hooks in one graph. For a plain class with a
decorated `__call__`, PyTorch 2.15 and 2.16 compile `model.__call__(x)` and
`Model.__call__(model, x)` in one graph but break the graph at `model(x)`, because
Dynamo inlines an implicit call only when `type(model).__call__` is a Python
function. Call `model.__call__(x)` there, or define a plain `__call__` that calls a
decorated method.

Keep compiled builders pure. Pass changing values as tensors, module parameters
or buffers, dataclass fields, or entries of a registered PyTree. Plain records
with instance attributes and `SimpleNamespace` also work. Each call reads the
fields again, including nested tensors. Keep class definitions, helper functions
and enum members fixed. Avoid relying on the identity of a Python container or
on side effects during planning.

A cyclic record or an opaque argument such as an unregistered class
with slots fails during capture. Use a dataclass, register a PyTree
with its tensor fields as leaves, or build queries outside the compiled region
and use `plan.compile()`. The decorated builder keeps no table of previous
arguments. Its own defaults and closure still have their usual Python lifetime.

Full-graph capture of a distribution or state-space call keeps static values such
as `Limits` alive for the compiled graphs that refer to them. A long-running process
that compiles many variants can call `torch._dynamo.reset()` to discard its compiled
graphs. The next capture then releases those values. Reset only while no compiled
function is running in any thread, because a running call still looks them up. Compile
again after a reset, including functions from `aot_compile`. Functions, bound methods
and the objects they belong to stay alive until the process exits.

### Solver loops and derivatives

| Execution | Krylov iterations | Implicit roots and optimization |
|---|---|---|
| JAX under `jit` | Native `lax.while_loop` for data-dependent stopping, with scans for fixed sweeps | Native loops for convergence and line search |
| PyTorch eager | Python loop over tensor state | Python loop over tensor state |
| PyTorch compiled | `torch.while_loop` for captured data-dependent loops | Plain `torch.compile` runs the solver eagerly. `fullgraph=True` captures masked `torch.while_loop` iterations. |

For `implicit.find_root`, `implicit.minimize` and `implicit.fixed_point`, use
`torch.compile(..., fullgraph=True)` to capture Newton steps, line search or
fixed-point iteration with optional Anderson acceleration. Pass a float32 or
float64 tensor state with 1–256 coordinates per solve, a pure tensor callback
and the default direct linear solver. Use `ndims` and `in_axes` for compiled
batches and `torch.autograd.grad` for reverse mode. Each lane keeps its own
stopping time and status. A failed lane returns NaNs in its value and first
derivatives. Vectorized and full-graph solves use a conservative pivot check
that can reject a nearly singular final Jacobian. In that case derivatives
are NaN even when the primal converged.

For native `torch.func.vmap`, apply the transform to the eager solver. It
supports `grad`, `vjp` and `jvp` on the same dense problems. Only first
derivatives are supported. Pass differentiable parameters explicitly.

Plain `torch.compile` always takes a graph break at the implicit solver
boundary. The eager path supports nested solves, helper functions with
tensor-dependent Python branches, PyTree or complex states, custom Jacobians
or Hessians, explicit limits, iterative linear methods, quasi-Newton methods,
constraints and wrapping the solve in `torch.func.jvp` or `torch.func.vjp`.
Full-graph capture rejects unsupported calls. Callbacks may use static Python
branches and fixed-length loops that Dynamo can trace.

Full-graph tests with `aot_eager` cover CG, FlexibleCG, MINRES, BiCGSTAB, GMRES
and LSMR on small dense inputs. Inductor tests compile CG, BiCGSTAB and GMRES
in sequence. A user callback must itself support the requested transformation.

For $Ax=b$, the tangent solves $A\,dx=db-dA\,x$. For a real loss with output
cotangent $g$, the adjoint solve is $A^\mathsf{H}u=g$ and the contribution from
the matrix is $-u x^\mathsf{H}$, projected onto its parameterization. A root
$F(x,\theta)=0$ uses the same idea with $F_x$ as the coefficient and
$-F_\theta\,d\theta$ as the right-hand side. These rules differentiate the
equations. They require a valid solution and do not retain an iteration tape.

## Adapter overview

| Framework | Entry points | Provides | Install |
|---|---|---|---|
| JAX PyTrees, Flax Linen | `interop.jax.pytree_coordinates(tree)`, `interop.jax.linear(fn, x)` | Flat coordinates for any PyTree of parameters (Linen's `variables["params"]` included), Jacobians and Hessians as operators, linear maps with exact adjoints | `structax` |
| Flax NNX | `interop.flax.module_coordinates(model)`, `interop.flax.linear(module, x)` | The same for an `nnx.Module`, with `state(vector)` for `nnx.update` | `structax[flax]` |
| Equinox | `interop.equinox.module_coordinates(model, filter_spec)`, `interop.equinox.linear(module, x)` | The same for an `eqx.Module`, selected by an Equinox filter | `structax[equinox]` |
| PyTorch | Tensors directly; `interop.torch.module_coordinates(model)`, `interop.torch.linear(module, x)`, `interop.torch.from_torch_sparse(t)` | Plans that run on PyTorch with `torch.autograd`; parameter coordinates of an `nn.Module`; sparse tensors as operators | `structax[torch]` |
| NumPy | `with stx.use_backend("numpy"):` | Eager plans on NumPy arrays, returning NumPy arrays; no derivatives | `structax` |
| SciPy | `interop.scipy.from_scipy_sparse(m)`, `interop.scipy.to_scipy_sparse(a)`, `from_scipy_linear_operator`, `to_scipy_linear_operator` | A SciPy sparse matrix or `LinearOperator` as an operator, and back | `structax` |
| Lineax | `interop.lineax.from_lineax(op)`, `interop.lineax.to_lineax(K)` | Lineax operators as Structax operators, and Structax plans as Lineax operators | `structax[lineax]` |

The [interop reference](../reference/interop.md) lists every function. The
[examples](../examples/index.md) show each framework in tabs, on the same task.

## Devices

A plan runs on the device that holds its arrays. CI tests the JAX, PyTorch and NumPy
backends on CPU. JAX and PyTorch have been tested on CUDA GPUs in float32, float64,
complex64 and complex128 for direct solves and log determinants, CG, MINRES and GMRES, the XTrace, XDiag
and SLQ estimators, sparse, batched, semiseparable and structured block-bidiagonal
operators, implicit roots, sampling and derivatives. JAX has no CUDA implementation
of `schur` and `hessenberg`, so functions of non-Hermitian matrices and Bartels–Stewart
Sylvester and Lyapunov solves do not run on a JAX GPU. TPUs are untested.

To keep part of a program on the CPU, for example a function of a non-Hermitian matrix
on a JAX GPU, create its arrays and run it under `jax.default_device`. A factorization
kept with `stx.factor` stays on the CPU with its arrays:

```python
import jax
import jax.numpy as jnp

import structax as stx

jax.config.update("jax_enable_x64", True)
cpu = jax.devices("cpu")[0]
with jax.default_device(cpu):
    A = stx.dense(jnp.array([[2.0, 1.0], [0.0, 3.0]]))
    F = stx.factor(A, for_queries=(stx.solve,))
    x = stx.compute(stx.inv(F) @ jnp.ones(2))
    E = stx.compute(stx.expm(A) @ jnp.ones(2))
print(x.devices() == {cpu}, E.devices() == {cpu})
```

```text
True True
```

Move a result to another device with `jax.device_put`.

## Backend selection

| Aspect | Behavior |
|---|---|
| Selection | JAX arrays plan and run with JAX, PyTorch tensors with PyTorch. A NumPy array is treated as a JAX input, except inside `stx.use_backend("numpy")`. |
| Mixed inputs | An expression that mixes arrays of two backends is refused with "Cannot mix array backends". |
| Precision | JAX computes in float32 unless `jax_enable_x64` is enabled; the examples that need double precision enable it. On NVIDIA Ampere and newer GPUs, JAX also defaults `float32` and `complex64` matrix products to TF32. Set `jax_default_matmul_precision` to `"highest"` for full single-precision accuracy in plans based on matrix products. |
| Derivatives | JAX transformations (`jit`, `vmap`, `grad`, `jvp`) and `torch.autograd` receive the same derivative rules; see [Derivatives](derivatives.md). NumPy plans have no derivatives. |

### NumPy

Inside `stx.use_backend("numpy")`, operators built from NumPy arrays are planned and run
eagerly with NumPy, and the values come back as NumPy arrays.

```python
import numpy as np

import structax as stx

rng = np.random.default_rng(0)
g = rng.standard_normal((6, 6))
a, b = g @ g.T + 6 * np.eye(6), rng.standard_normal(6)

with stx.use_backend("numpy"):
    A = stx.dense(a, stx.positive_definite)
    x, logdet = stx.compute((stx.inv(A) @ b, stx.logdet(A)))

np.testing.assert_allclose(x, np.linalg.solve(a, b), rtol=1e-12)
np.testing.assert_allclose(logdet, np.linalg.slogdet(a)[1], rtol=1e-12)
print(type(x).__name__)
```

```text
ndarray
```

### SciPy sparse matrices

`from_scipy_sparse` wraps a SciPy sparse matrix by its coordinate entries without forming it.
By default the result is applied entry by entry, which suits a named iteration. With
`static_pattern=True` it becomes a `stx.sparsity.static_sparse` operator, whose fixed pattern allows a
symbolic analysis and a sparse Cholesky factorization.

```python
import jax
import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla

import structax as stx
from structax.interop.scipy import from_scipy_sparse

jax.config.update("jax_enable_x64", True)
n = 30
T = sp.diags([-np.ones(n - 1), 2 * np.ones(n), -np.ones(n - 1)], [-1, 0, 1])
L = (sp.kron(T, sp.eye(n)) + sp.kron(sp.eye(n), T)).tocsr()  # 900 x 900, 4,380 entries
b = np.random.default_rng(0).standard_normal(n * n)

iterative = from_scipy_sparse(L, stx.positive_definite)
direct = from_scipy_sparse(L, stx.positive_definite, static_pattern=True)
x_cg = stx.results(stx.solve(iterative, b, method=stx.methods.CG(rtol=1e-10)))
x_chol, logdet = stx.results((stx.inv(direct) @ b, stx.logdet(direct)))
print(x_cg.status_name, x_chol.status_name, logdet.status_name)
```

```text
OK OK OK
```

??? success "Checked against SciPy"

    ```python
    expected = spla.spsolve(L.tocsc(), b)
    np.testing.assert_allclose(x_cg.value, expected, rtol=1e-7)
    np.testing.assert_allclose(x_chol.value, expected, rtol=1e-10)
    np.testing.assert_allclose(logdet.value, np.linalg.slogdet(L.toarray())[1], rtol=1e-12)
    ```

`from_scipy_sparse` uses the ambient backend. Pass `backend="numpy"` or
`backend="torch"` to select a backend explicitly.

```python
import numpy as np
import scipy.sparse as sp

import structax as stx
from structax.interop.scipy import from_scipy_sparse

n = 30
T = sp.diags([-np.ones(n - 1), 2 * np.ones(n), -np.ones(n - 1)], [-1, 0, 1])
L = (sp.kron(T, sp.eye(n)) + sp.kron(sp.eye(n), T)).tocsr()
b = np.random.default_rng(0).standard_normal(n * n)

with stx.use_backend("numpy"):
    A = from_scipy_sparse(L, stx.positive_definite, static_pattern=True, backend="numpy")
    x, logdet = stx.compute((stx.inv(A) @ b, stx.logdet(A)))

np.testing.assert_allclose(L @ x, b, atol=1e-10)
print(type(x).__name__, type(logdet).__name__)
```

```text
ndarray ndarray
```

Without JAX x64, `from_scipy_sparse` refuses float64 values rather than round them.
`to_scipy_sparse(a, format="coo")` exports a sparse or static sparse operator back to a
SciPy `coo_array`, `csr_array` or `csc_array` without forming a dense matrix. The
[sparse matrices example](../examples/sparse-matrices.md) solves, takes log
determinants and computes variances on a sparse matrix with each backend.

## JAX PyTrees and Flax Linen

`structax.interop.jax` works with ordinary JAX PyTrees (dicts, lists, tuples,
NamedTuples and registered dataclasses) and needs no other library.
`pytree_coordinates(tree)` flattens the inexact leaves into one parameter vector, gives Jacobians and Hessians in
those coordinates as operators, and `unravel(vector)` restores the tree, with
non-array leaves left as they were. `linear(fn, in_example, *args)` wraps a linear map
between PyTrees, with its adjoint from `jax.linear_transpose`.

```python
import jax
import jax.numpy as jnp

import structax as stx
from structax.interop.jax import linear, pytree_coordinates

jax.config.update("jax_enable_x64", True)
params = {"w": jnp.array([2.0, -1.0]), "b": jnp.array(0.5), "tag": "fixed"}
coords = pytree_coordinates(params)


def loss(p, target):
    return 0.5 * jnp.sum((p["w"] + p["b"] - target) ** 2) + 0.1 * jnp.sum(p["w"] ** 2)


target = jnp.array([1.0, 2.0])
H = stx.assume(coords.hessian(loss, target), stx.positive_definite)
g = jax.grad(lambda v: loss(coords.unravel(v), target))(coords.vector)
limits = stx.Limits(max_dense_entries=0)
step = stx.compute(
    stx.solve(H, g, method=stx.methods.CG(rtol=1e-12)), limits=limits, errors="raise"
)
updated = coords.unravel(coords.vector - step)

A = linear(
    lambda x, scale: {"a": scale * x["a"] + x["b"], "b": x["a"] + 3 * x["b"]},
    {"a": jnp.zeros(2), "b": jnp.zeros(2)},
    jnp.array(2.0),
)
y = stx.results(stx.solve(A, jnp.ones(4), method=stx.methods.GMRES(rtol=1e-12)), limits=limits)
print(updated["tag"], y.status_name)
```

```text
fixed OK
```

Pass the arrays a function depends on through `args`, as `target` and `scale` are
here, rather than closing over them, so that they stay inputs of the plan. For Flax
Linen, pass `pytree_coordinates(variables["params"])` and call `model.apply({"params": p}, x)` in
the function.

## Flax NNX

`structax.interop.flax.module_coordinates(model)` selects a module's `nnx.Param`s (or any NNX
filter) as flat coordinates. `coords.jacobian(f, *args)` is the Jacobian of
`f(model, *args)` in those coordinates, known only by its products, and
`coords.state(vector)` gives the state to pass to `nnx.update`. Here it takes one damped
Gauss–Newton step for a small regression network.

```python
import jax
import jax.numpy as jnp
from flax import nnx

import structax as stx
from structax import curvature
from structax.interop.flax import module_coordinates

jax.config.update("jax_enable_x64", True)


class MLP(nnx.Module):
    def __init__(self, rngs):
        self.hidden = nnx.Linear(3, 16, param_dtype=jnp.float64, rngs=rngs)
        self.out = nnx.Linear(16, 1, param_dtype=jnp.float64, rngs=rngs)

    def __call__(self, x):
        return self.out(jnp.tanh(self.hidden(x))).squeeze(-1)


def loss(model, X, y):
    return 0.5 * jnp.sum((model(X) - y) ** 2)


model = MLP(nnx.Rngs(0))
X = jax.random.normal(jax.random.key(1), (40, 3), dtype=jnp.float64)
y = jnp.sin(X).sum(axis=1)

coords = module_coordinates(model)  # every nnx.Param, as one vector of 81 coordinates
J = coords.jacobian(lambda m, X: m(X), X)  # 40 x 81, known only by its products
H = curvature.gauss_newton(J, damping=1.0)
g = coords.ravel(nnx.grad(loss)(model, X, y))
limits = stx.Limits(max_dense_entries=0)
step = stx.compute(
    stx.solve(H, g, method=stx.methods.CG(rtol=1e-10)), limits=limits, errors="raise"
)

before = loss(model, X, y)
nnx.update(model, coords.state(coords.vector - step))
print(J.shape, bool(loss(model, X, y) < before))
```

```text
(40, 81) True
```

??? success "Check against a dense Gauss–Newton step"

    ```python
    import numpy as np

    dense_J = jax.jacfwd(lambda v: coords.unravel(v)(X))(coords.vector)
    dense_H = dense_J.T @ dense_J + np.eye(coords.size)
    np.testing.assert_allclose(step, np.linalg.solve(dense_H, g), rtol=1e-6, atol=1e-9)
    ```

The parameters are float64 because CG is held to its tolerance. With float32
parameters a tight `rtol` cannot be met, the status is `NOT_CONVERGED`, and
`errors="raise"` raises. `interop.flax.linear`
wraps a linear NNX module, such as an `nnx.Conv` or an `nnx.Linear` with
`use_bias=False`, as an operator.

## Equinox

`structax.interop.equinox.linear` wraps a linear Equinox module.

```python
import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np

import structax as stx
from structax.interop.equinox import linear

jax.config.update("jax_enable_x64", True)
layer = eqx.nn.Conv1d(1, 1, kernel_size=3, padding=1, use_bias=False, key=jax.random.key(0))
layer = eqx.tree_at(lambda m: m.weight, layer, jnp.array([[[-1.0, 4.0, -1.0]]]))
C = linear(layer, jnp.zeros((1, 20)))  # 20 x 20, applied by the layer
b = jnp.asarray(np.random.default_rng(0).standard_normal(20))

x = stx.results(stx.solve(C, b, method=stx.methods.GMRES(rtol=1e-12)))
np.testing.assert_allclose(layer(x.value.reshape(1, 20)).ravel(), b, rtol=1e-10)
print(C.shape, x.status_name)
```

```text
(20, 20) OK
```

`structax.interop.equinox.module_coordinates(model, filter_spec)` selects parameters with an Equinox
filter and gives their Jacobians and Hessians as operators. The
[second-order training example](../examples/second-order-training.md) trains a model
with it.

## PyTorch

Operators built from PyTorch tensors plan and run with PyTorch, and their derivatives
go through `torch.autograd`. `structax.interop.torch.linear(module, in_example)` wraps a
linear module as an operator in flattened coordinates; its parameters and buffers are
inputs of the plan. Here a convolution is inverted with GMRES, which needs only its
action.

```python
import torch

import structax as stx
from structax.interop.torch import linear

torch.manual_seed(0)
layer = torch.nn.Conv1d(1, 1, kernel_size=3, padding=1, bias=False, dtype=torch.float64)
with torch.no_grad():
    layer.weight.copy_(torch.tensor([[[-1.0, 4.0, -1.0]]]))
C = linear(layer, torch.zeros(1, 20, dtype=torch.float64))  # 20 x 20, applied by the layer
b = torch.randn(20, dtype=torch.float64)

x = stx.results(stx.solve(C, b, method=stx.methods.GMRES(rtol=1e-12)))
torch.testing.assert_close(layer(x.value.reshape(1, 20)).ravel(), b)
print(C.shape, x.status_name)
```

```text
(20, 20) OK
```

`structax.interop.torch.module_coordinates(model)` gives flat parameter coordinates for an
`nn.Module`, with `vector`, `ravel`, `unravel`, and Jacobians and Hessians as
operators. The PyTorch tab of the
[second-order training example](../examples/second-order-training.md) takes
Gauss–Newton steps with its Jacobian. `from_torch_sparse(tensor, *properties)`
wraps 2D COO, CSR and CSC tensors and keeps their device, dtype and gradients; pass
`static_pattern=True` for sparse direct plans.

??? warning "Module configuration is captured at construction"

    `linear` and the Jacobians and Hessians of `module_coordinates` work on a copy of the module's
    configuration, including its training mode, taken when you build them. Calling
    `model.train()` or `model.eval()` afterwards does not change an operator you already
    built; build it again. The parameters and buffers are tensor inputs of the
    operator. `module_coordinates(model).vector`, `ravel` and `unravel` need no copy and work for
    any module.

??? warning "Modules that hold a lock or another resource"

    A module that owns an object that cannot be copied, such as a `threading.Lock`,
    names a replacement for the snapshot:
    `module_coordinates(model, resource_copies=[(model.lock, threading.Lock())])`. `linear` takes the
    same argument, and it works for third-party classes. Each replacement belongs to
    that snapshot alone.

??? warning "Callbacks stored on a module"

    A module's computation must depend only on its arguments and the state it owns.
    Python copies a function by reference, so a callback such as
    `self.f = lambda x: self.scale * x` would keep the original module alive and read
    its current `scale`. Structax refuses a copy that still shares a callback's closure
    with the source. Put the calculation in a method, rebuild the callback in the
    module's `__setstate__`, or pass the coefficient as an explicit input to `stx.linear`.

## Lineax

`structax.interop.lineax.from_lineax` keeps the structure of Lineax matrices,
diagonals, tridiagonals and their sums, products and scalings, and turns the symmetric
and positive semidefinite tags into promises. `to_lineax` goes the other way: a Lineax
solver applies the Structax plan for `K @ x`, does not form `K` beyond `limits`, and
works under `jax.grad`. The result carries tags from the promises on `K`.

```python
import jax
import jax.numpy as jnp
import lineax as lx
import numpy as np

import structax as stx
from structax.interop.lineax import to_lineax

jax.config.update("jax_enable_x64", True)
rng = np.random.default_rng(0)
g, h = rng.standard_normal((30, 30)), rng.standard_normal((20, 20))
a, c = g @ g.T + 30 * np.eye(30), h @ h.T + 20 * np.eye(20)
B, b = stx.dense(c, stx.positive_definite), jnp.asarray(rng.standard_normal(600))


def solution(t):
    K = stx.kron(stx.dense(a + t * jnp.eye(30), stx.positive_definite), B)
    operator = to_lineax(K, limits=stx.Limits(max_dense_entries=0))  # 600 x 600, never formed
    return lx.linear_solve(operator, b, lx.CG(rtol=1e-12, atol=1e-12)).value


def dense_solution(t):
    return jnp.linalg.solve(jnp.kron(a + t * jnp.eye(30), c), b)


np.testing.assert_allclose(solution(0.5), dense_solution(0.5), rtol=1e-8)
gradient = jax.grad(lambda t: solution(t).sum())(0.5)
np.testing.assert_allclose(gradient, jax.grad(lambda t: dense_solution(t).sum())(0.5), rtol=1e-8)
```

The [Lineax example](../examples/lineax.md) converts a Lineax tridiagonal operator and
solves the same system with both libraries.

## GPU execution

Plans compile to standard JAX and PyTorch array primitives, so the same code runs on
CPU or GPU once a CUDA-enabled JAX or PyTorch build is installed (for JAX,
`pip install "jax[cuda12]" structax`). The base dependencies are `jax>=0.4.38`,
`numpy>=2.0`, `scipy>=1.15` and `array-api-compat>=1.16.0`. Structax requests no
JAX accelerator extra, so pip keeps a compatible GPU or TPU installation.

Two properties of structured plans matter most on a GPU. Device memory limits the
size of a dense matrix: a float64 matrix of order $n \approx 75{,}000$ fills 48 GB.
With `Limits(max_dense_entries=0)` or a small cap, the plan does not form the full
matrix. Associative prefix scans, such as
`LinearGaussianStateSpace.filter(y, parallel=True)`, reduce the sequential depth from
$O(T)$ to $O(\log T)$.

JAX does not provide CUDA lowerings for `schur` or `hessenberg`. Under JAX,
non-Hermitian matrix functions (Schur–Parlett), Bartels–Stewart Sylvester and Lyapunov
solves and generalized Schur pencils therefore do not run on a GPU; place them on the
CPU as described in [devices](#devices). Cholesky
factorizations, Hermitian eigensolvers, Krylov iterations, sketches, transforms,
sparse factorizations, parallel scans, sampling and derivatives run on the GPU.

The [benchmarks](benchmarks.md#rtx-3090-benchmarks) time five workloads on an NVIDIA
RTX 3090 against hand-written implementations, and state which PyTorch versions the
[compiled CPU](benchmarks.md#pytorch-inductor-on-cpu) and
[legacy CUDA](benchmarks.md#pytorch-cuda-eager-legacy) results use.

## Lean

`structax.interop.lean` relates plans to Lean 4 theorems. It needs no extra package,
and ordinary planning and execution do not use it. It provides two kinds of
evidence, described in [verification paths](../concepts/lean-proofs.md#verification-paths).

| Evidence | Entry points | Scope |
|---|---|---|
| Exact agreement of a frozen program with its query | `lean.check` and `lean.plan` with `require="exact"` | Woodbury solves and solve/logdet pairs, products and definite solves with two-term Kronecker pencils. Only `lean.check` covers dense actions and 2 × 2 block solves. |
| Conditional error bounds evaluated at run time | `lean.check` and `lean.plan` with the default `require="bound"` | Diagonal solves and products, solves with a positive diagonal plus `low_rank(U)`, and a tensor contraction with its structured solve also have exact agreement. Dense or banded positive definite solves within the size limits have a bound alone. |

Both experimental checkers require NumPy inputs and a built Lean project at `lean_root`.
Their results rest on the trust assumptions listed in
[Lean proofs](../concepts/lean-proofs.md#trust-assumptions).
