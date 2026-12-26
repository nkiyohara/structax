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

    x, logdet, variances = gaussian_terms(d, U, y)
    gradient = jax.grad(lambda d: gaussian_terms(d, U, y)[1])(d)
    print(x.shape, variances.shape, gradient.shape)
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

    x, logdet, variances = gaussian_terms(d, U, y)
    logdet.backward()
    print(tuple(x.shape), tuple(variances.shape), tuple(d.grad.shape))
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
        x, logdet, variances = gaussian_terms(d, U, y)
    print(type(x).__name__, x.shape, variances.shape)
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

### RTX 3090 benchmarks

These forward calls use float64 on a single NVIDIA GeForce RTX 3090 (24 GB) per call,
driver 535.183.01 (CUDA 12.2), CUDA toolkit 12.6.68 and Python 3.12.10. The checkout at
`be4c34227c8281167809fbe5f3e082901d790650` reports Structax 0.5.0.
The two environments use JAX 0.8.2 with CUDA runtime 12.9 and PyTorch 2.14.1+cu126
respectively. This PyTorch wheel is **below the project's 2.15 minimum**.
The CUDA 13.2 build needs a newer driver. We used the CUDA 12.6 wheel
for these eager timings. Treat them as measurements of this configuration only.
The [raw JSON lines](https://github.com/nkiyohara/structax/blob/main/benchmarks/results/rtx3090.jsonl)
use index zero for Structax and number the baselines in table order.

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

The Kronecker error columns give the relative residual
$\lVert Kx-b\rVert_2/\lVert b\rVert_2$ followed by relative log determinant
error. We apply the operator without assembling it. The product reference
uses the determinant lemma in the shifted eigenbasis for Structax and the
exact Structax answer for SLQ. The sum reference uses eigenvalues alone.
Filter and stream errors compare the entire array of means in relative
Frobenius norm with the sequential filter and prefix rebuild, respectively.
The JAX stream reference solves all zero-padded prefix systems in a batch
after timing. Verify denotes `verify_residuals`.

#### JAX CUDA with `jax.jit`

| Workload | Method | Verify | Warm ms | First ms | Peak MiB | Relative error | JAX LOC |
|---|---|---|---:|---:|---:|---|---:|
| product | Structax | True | 15.193 | 4350.6 | 86.500 | 3.04e-15, 0 | 3 |
| product | Structax | False | 13.927 | 3002.4 | 86.500 | 3.04e-15, 0 | 3 |
| product | Woodbury | n/a | 13.161 | 1308.4 | 82.625 | 3.04e-15, 0 | 12 |
| product | PCG + SLQ | n/a | 32.350 | 3834.0 | 110.376 | 9.11e-16, 3.94e-4 | 41 |
| sum | Structax | True | 14.540 | 2806.2 | 80.625 | 2.53e-15, 0 | 2 |
| sum | Structax | False | 12.692 | 1557.4 | 32.625 | 2.53e-15, 0 | 2 |
| sum | eigh | n/a | 12.395 | 411.4 | 32.625 | 2.53e-15, 0 | 6 |
| filter | Structax | True | 20.227 | 133735.0 | 304.128 | 5.41e-16 | 2 |
| filter | Structax | False | 21.892 | 66006.7 | 144.503 | 4.55e-16 | 2 |
| filter | Sequential | n/a | 415.713 | 894.2 | 64.126 | 0 | 9 |
| filter | Parallel | n/a | 9.734 | 13080.0 | 176.130 | 5.11e-16 | 32 |
| stream | Structax | True | 15.449 | 2482.4 | 128.754 | 1.21e-15 | 6 |
| stream | Structax | False | 15.530 | 2469.9 | 128.754 | 1.21e-15 | 6 |
| stream | Root update | n/a | 4.974 | 811.6 | 66.000 | 1.16e-15 | 11 |
| stream | Rebuild | n/a | 60.372 | 413.8 | 64.755 | 6.21e-16 | 7 |

#### PyTorch CUDA eager

| Workload | Method | Verify | Warm ms | First ms | Peak MiB | Relative error | JAX LOC |
|---|---|---|---:|---:|---:|---|---:|
| product | Structax | True | 24.155 | 2036.5 | 15.408 | 3.04e-15, 0 | 3 |
| product | Structax | False | 20.739 | 1988.6 | 15.531 | 3.04e-15, 0 | 3 |
| product | Woodbury | n/a | 13.084 | 194.4 | 19.377 | 3.04e-15, 0 | 12 |
| product | PCG + SLQ | n/a | 35.688 | 279.2 | 43.522 | 9.66e-16, 3.94e-4 | 41 |
| sum | Structax | True | 20.222 | 1745.1 | 10.393 | 2.53e-15, 0 | 2 |
| sum | Structax | False | 16.591 | 1667.6 | 10.387 | 2.53e-15, 0 | 2 |
| sum | eigh | n/a | 12.091 | 141.3 | 9.628 | 2.53e-15, 0 | 6 |
| filter | Structax | True | 787.944 | 4000.8 | 52.273 | 5.39e-16 | 2 |
| filter | Structax | False | 261.476 | 3531.0 | 52.273 | 5.39e-16 | 2 |
| filter | Sequential | n/a | 2621.119 | 2708.9 | 16.754 | 0 | 9 |
| filter | Parallel | n/a | 50.012 | 1477.8 | 52.127 | 5.12e-16 | 32 |
| stream | Structax | True | 652.485 | 2126.3 | 16.419 | 1.20e-15 | 6 |
| stream | Structax | False | 653.294 | 2132.6 | 16.419 | 1.20e-15 | 6 |
| stream | Root update | n/a | 22.332 | 243.9 | 11.133 | 1.18e-15 | 11 |
| stream | Rebuild | n/a | 49.758 | 193.2 | 9.754 | 0 | 7 |

#### PyTorch compilation

The PyTorch table uses eager execution for every method. The RTX 3090 host
runs driver 535.183.01, which reports CUDA 12.2. We used the compatible
PyTorch 2.14.1+cu126 wheel. The CUDA 13.2 build requires a newer driver.
On this host we also tried each default Structax call with
`torch.compile(fullgraph=True, backend="inductor")`. Capture failed before
warm measurements were possible.

| Structax call | Median time to failure (ms) | Capture failure |
|---|---:|---|
| product | 1908.6 | `nonstrict_trace` input |
| sum | 1906.3 | `nonstrict_trace` input |
| filter | 1394.4 | `RLock` context manager |
| stream | 1664.9 | `Dense` dataclass fields |

The failures depend on the workload. On CPU with PyTorch 2.15 and 2.16,
the two Kronecker workloads compiled into one graph each with zero graph
breaks and matched eager results. The filter and online calls still failed
full-graph capture, as recorded in [issue #220](https://github.com/nkiyohara/structax/issues/220).
The CPU results establish capture behavior only.

#### Warm timing summary

Each timing gives Structax default / Structax with residual verification off /
hand-written baseline in milliseconds (warm median of five processes, 15 calls
each). JAX LOC gives Structax / baseline.

| Problem | Hand-written baseline | JAX CUDA (JIT) | PyTorch CUDA (eager) | JAX LOC |
|---|---|---:|---:|---:|
| Kronecker product + noise + rank 16, order 16,384 | Exact Woodbury | 15.193 / 13.927 / 13.161 | 24.155 / 20.739 / 13.084 | 3 / 12 |
| Kronecker sum, order 16,384 | Two eigendecompositions | 14.540 / 12.692 / 12.395 | 20.222 / 16.591 / 12.091 | 2 / 6 |
| Four-state Kalman filter, 16,384 steps | Parallel scan | 20.227 / 21.892 / 9.734 | 787.944 / 261.476 / 50.012 | 2 / 32 |
| Online Gaussian, 128 updates in 256 dimensions | Potter root update | 15.449 / 15.530 / 4.974 | 652.485 / 653.294 / 22.332 | 6 / 11 |

On JAX CUDA, the two Kronecker workloads took 15–17% longer than hand-written
exact implementations with default residual checks (`verify_residuals=True`)
and 2.4–5.8% longer with `verify_residuals=False`, in 3 lines instead of 12 for
the product and 2 instead of 6 for the sum. Both Structax product
configurations beat PCG plus SLQ (2.1× faster by default), while computing an
exact log determinant instead of SLQ's 0.0394% relative error.

On the Kalman filter, both parallel Structax configurations beat the sequential
filter (20.6× faster by default on JAX), while the hand-written parallel scan
was faster on warm calls. Median first-call latency on JAX was 133.7 s by
default, 66.0 s with verification off and 13.1 s for the parallel baseline. For
online updates, the hand-written Potter recurrence was fastest on both
backends; Structax beat full rebuild on JAX (15.45 vs 60.37 ms, 3.9× faster)
and was slower than full rebuild on eager PyTorch (652.49 vs 49.76 ms). Across
all four workloads, eager PyTorch on this configuration had larger gaps against
specialized hand-written baselines than compiled JAX.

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
set the option on the Gaussian prior. Timing differences there include
run-to-run variation.

Each ratio divides the warm median with verification on by the median with
it off. These are separate process measurements, so small ratios near one
need not indicate a reproducible improvement.

| Workload | JAX CUDA | PyTorch CUDA eager |
|---|---:|---:|
| Kronecker product | 1.091× | 1.165× |
| Kronecker sum | 1.146× | 1.219× |
| Parallel filter | 0.924× | 3.013× |
| Online Gaussian | 0.995× | 0.999× |

### What the algorithms compute

- Both Kronecker problems use two 128 by 128 positive definite factors and
  return a solve and a log determinant at order 16,384. A full matrix would
  take 2 GiB. Neither plan forms it. The product adds isotropic noise 0.5 and
  a rank-16 update. Its plan shares the factor eigendecompositions and uses
  Woodbury. The planner counts the dense 16 by 16 correction, so a zero
  formation cap rejects the query. We set `max_dense_entries=256` for that
  core. The exact Woodbury baseline transforms the right-hand side and
  update together, factors the core once and uses the determinant lemma.
  The sum uses `max_dense_entries=0`. The hand-written sum divides in
  the joint eigenbasis and sums the logs of pairwise eigenvalue sums.
- The matrix-free product baseline preconditions CG with the shifted
  Kronecker product. It takes 17 steps (rank plus one) and estimates the
  log determinant by stochastic Lanczos quadrature (SLQ) with 32 fixed
  Rademacher probes and 20 steps per probe. Probe generation precedes timing.
  The estimate has sampling error even when the solve is accurate.
- The filter returns all 16,384 posterior means of a four-state system with
  scalar observations. The sequential baseline runs a Kalman recurrence.
  The parallel baseline composes the five filtering elements of Särkkä and
  García-Fernández with `jax.lax.associative_scan` or PyTorch iterative
  doubling. Both parallel methods work with four by four matrices.
- The online comparison returns all 128 posterior means for a 256-dimensional
  Gaussian with scalar observations and unit noise. Structax and the incremental
  baseline use Potter updates of a covariance root. Structax also checks
  projection, gain and state validity. Rebuild solves the observation
  system from scratch at each prefix. JAX uses `lax.scan` for all three
  methods and the sequential filter. To keep fixed shapes, the JAX rebuild
  zeros future design rows in a 128-row system. PyTorch uses Python loops
  and rebuilds only the observed prefix.

The [benchmark source](https://github.com/nkiyohara/structax/blob/main/benchmarks/gpu_strong_baselines.py)
counts nonblank, non-comment physical lines from the first statement of
each JAX function body. Nested functions and continuations count. Decorators,
outer signatures, input generation and the harness do not. Both tables use
the same JAX LOC column. The functions default to JAX operations and scans.
The harness binds PyTorch operations and separate loop implementations
outside those bodies. The counts describe calling code, excluding library
internals, backend selection and any extra PyTorch code.

Structax can share factors across the two queries, propagates status and
provides exact differentiation rules for supported operations. The exact
hand-written solvers also reuse factors. The baselines omit explicit
residual verification, status handling and custom derivative rules.
The timings cover forward execution only.

### Reproduce the measurements

Run from the benchmark checkout with two idle cards. Each call uses one GPU.
On this host the JAX filter ran on GPU 0 while GPU 1 ran the remaining JAX
cases, then PyTorch. The devices were both RTX 3090s. Every method in a
given workload and backend ran on the same device.

```sh
export XLA_PYTHON_CLIENT_PREALLOCATE=false JAX_ENABLE_X64=1
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 TORCHINDUCTOR_COMPILE_THREADS=1
export TORCHINDUCTOR_CACHE_DIR="$(mktemp -d)"
uv venv --python 3.12.10 /tmp/stx-jax
uv venv --python 3.12.10 /tmp/stx-torch
(
  . /tmp/stx-jax/bin/activate
  uv pip install -r benchmarks/gpu-jax-cu12.txt
  uv pip install --no-deps -e .
)
(
  . /tmp/stx-torch/bin/activate
  uv pip install torch==2.14.1+cu126 --extra-index-url https://download.pytorch.org/whl/cu126 \
    jax==0.12.2 numpy==2.5.5 scipy==1.18.1 array-api-compat==1.16.0
  uv pip install --no-deps -e .
)
module=benchmarks.gpu_strong_baselines
CUDA_VISIBLE_DEVICES=0 /tmp/stx-jax/bin/python -m "$module" --mode jax --processes 5 filter &
filter_pid=$!
export CUDA_VISIBLE_DEVICES=1
for case in product sum stream; do
  /tmp/stx-jax/bin/python -m "$module" --mode jax --processes 5 "$case"
done
/tmp/stx-torch/bin/python -m "$module" --mode eager --processes 5
for case in product sum filter stream; do
  /tmp/stx-torch/bin/python -m "$module" --mode inductor --processes 5 "$case" 0
done
wait "$filter_pid"
```

For a PyTorch 2.15 or newer installation with CUDA 13.2 on a compatible
driver, run the following from the benchmark checkout. The sequential
PyTorch filter has a 16,384-step Python loop, so full-graph tracing may
require substantial time and memory. Append a case and index to restrict
the attempt to one method, for example `filter 0` for Structax.

```sh
CUDA_VISIBLE_DEVICES=0 python -m benchmarks.gpu_strong_baselines --mode inductor
```

## Lean

`structax.interop.lean` relates plans to Lean 4 theorems. It needs no extra package,
and ordinary planning and execution do not use it. It provides three kinds of
evidence, described in [verification paths](../concepts/lean-proofs.md#verification-paths).

| Evidence | Entry points | Scope |
|---|---|---|
| Offline audit of a plan's proof obligations | `lean.prove(plan)` | Exports Lean source; compiling it checks the certificates |
| Exact agreement of a frozen program with its query | `lean.check` and `lean.plan` with `require="exact"` | Woodbury solves and solve/logdet pairs, products and definite solves with two-term Kronecker pencils. Only `lean.check` covers dense actions and 2 × 2 block solves. |
| Conditional error bounds evaluated at run time | `lean.check` and `lean.plan` with the default `require="bound"` | Diagonal solves and products, solves with a positive diagonal plus `low_rank(U)`, and a tensor contraction with its structured solve also have exact agreement. Dense or banded positive definite solves within the size limits have a bound alone. |

Both experimental checkers require NumPy inputs and a built Lean project at `lean_root`.
Their results rest on the trust assumptions listed in
[Lean proofs](../concepts/lean-proofs.md#trust-assumptions).
