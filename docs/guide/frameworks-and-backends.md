# Frameworks and backends

Structax runs on JAX by default, and the same operators, queries and rules run on
PyTorch tensors and NumPy arrays. The adapters in `structax.interop` connect it to the
libraries around them: they turn model parameters into flat coordinates, wrap linear
layers as operators, and convert sparse matrices and Lineax operators. Core Structax
never imports an adapter, and each one needs only its own library.

## Adapters at a glance

| Framework | Use | What it gives you | Install |
|---|---|---|---|
| JAX PyTrees, Flax Linen | [`interop.jax.space(tree)`][structax.interop.jax.space], [`interop.jax.linear(fn, x)`][structax.interop.jax.linear] | Flat coordinates for any PyTree of parameters (Linen's `variables["params"]` included), Jacobians and Hessians as operators, linear maps with exact adjoints | `structax` |
| Flax NNX | [`interop.flax.space(model)`][structax.interop.flax.space], [`interop.flax.linear(module, x)`][structax.interop.flax.linear] | The same for an `nnx.Module`, with [`state(vector)`][structax.interop.flax.Space.state] for `nnx.update` | `structax[flax]` |
| Equinox | [`interop.equinox.space(model, filter_spec)`][structax.interop.equinox.space], [`interop.equinox.linear(module, x)`][structax.interop.equinox.linear] | The same for an `eqx.Module`, selected by an Equinox filter | `structax[equinox]` |
| PyTorch | Tensors directly; [`interop.torch.space(model)`][structax.interop.torch.space], [`interop.torch.linear(module, x)`][structax.interop.torch.linear], [`interop.torch.from_torch_sparse(t)`][structax.interop.torch.from_torch_sparse] | Plans that run on PyTorch with `torch.autograd`; parameter coordinates of an `nn.Module`; sparse tensors as operators | `structax[torch]` |
| NumPy | [`with stx.use_backend("numpy"):`][structax.use_backend] | Eager plans on NumPy arrays, returning NumPy arrays; no derivatives | `structax` |
| SciPy | [`interop.scipy.from_scipy(m)`][structax.interop.scipy.from_scipy], [`interop.scipy.to_scipy(a)`][structax.interop.scipy.to_scipy], [`from_scipy_linear_operator`][structax.interop.scipy.from_scipy_linear_operator], [`to_scipy_linear_operator`][structax.interop.scipy.to_scipy_linear_operator] | A SciPy sparse matrix or `LinearOperator` as an operator, and back | `structax` |
| Lineax | [`interop.lineax.from_lineax(op)`][structax.interop.lineax.from_lineax], [`interop.lineax.to_lineax(K)`][structax.interop.lineax.to_lineax] | Lineax operators as Structax operators, and Structax plans as Lineax operators | `structax[lineax]` |

The [interop reference](../reference/interop.md) lists every function. The
[examples](../examples/index.md) show each framework in tabs, on the same task.

## Devices

A plan runs on the device that holds its arrays. CI tests the JAX, PyTorch and NumPy
backends on CPU. CUDA GPUs have been verified for JAX and PyTorch across float32, float64, complex64 and
complex128: direct solves and log determinants, CG, MINRES and GMRES, the XTrace, XDiag
and SLQ estimators, sparse, batched, semiseparable and structured block-bidiagonal
operators, implicit roots, sampling, and derivatives. The exception is JAX's `schur` and
`hessenberg`, which have no CUDA implementation upstream, so on a JAX GPU, functions of
non-Hermitian matrices and Bartels–Stewart Sylvester and Lyapunov solves do not run.
TPUs are untested.

To keep part of a program on the CPU, for example a function of a non-Hermitian matrix
on a JAX GPU, create its arrays and run it under `jax.default_device`. A factorization
kept with [`stx.factor`][structax.api.factor.factor] stays on the CPU with its arrays:

```python
import jax
import jax.numpy as jnp

import structax as stx

jax.config.update("jax_enable_x64", True)
cpu = jax.devices("cpu")[0]
with jax.default_device(cpu):
    A = stx.dense(jnp.array([[2.0, 1.0], [0.0, 3.0]]))
    F = stx.factor(A, serve=(stx.solve,))
    x = stx.compute(stx.solve(F, jnp.ones(2)))
    E = stx.compute(stx.apply(stx.exp(A), jnp.ones(2)))
print(x.status_name, E.status_name, x.value.devices() == {cpu})
```

```text
OK OK True
```

Move a result to another device with `jax.device_put`.

## Backend rules

- **The arrays choose the backend.** JAX arrays plan and run with JAX, PyTorch tensors
  with PyTorch. A NumPy array is taken as a JAX input, except inside
  [`stx.use_backend("numpy")`][structax.use_backend].
- **One backend per plan.** An expression that mixes arrays of two backends is
  refused with "Cannot mix array backends".
- **Precision is yours.** JAX computes in float32 unless you enable
  `jax_enable_x64`; the examples that need double precision enable it. On NVIDIA Ampere and newer GPUs, JAX also
  defaults `float32` and `complex64` matrix products to TF32; set
  `jax_default_matmul_precision` to `"highest"` when you want full single-precision
  accuracy in matmul-based plans.
- **Derivatives follow the backend.** JAX transformations (`jit`, `vmap`, `grad`, `jvp`)
  and `torch.autograd` receive the same derivative rules (see
  [Derivatives](derivatives.md)). NumPy has no derivatives.

### NumPy

Inside [`stx.use_backend("numpy")`][structax.use_backend], operators built from NumPy arrays are planned and run
eagerly with NumPy, and the values come back as NumPy arrays.

```python
import numpy as np

import structax as stx

rng = np.random.default_rng(0)
g = rng.standard_normal((6, 6))
a, b = g @ g.T + 6 * np.eye(6), rng.standard_normal(6)

with stx.use_backend("numpy"):
    A = stx.dense(a, stx.positive_definite)
    x, logdet = stx.compute((stx.solve(A, b), stx.logdet(A)))

np.testing.assert_allclose(x.value, np.linalg.solve(a, b), rtol=1e-12)
np.testing.assert_allclose(logdet.value, np.linalg.slogdet(a)[1], rtol=1e-12)
print(type(x.value).__name__, x.status_name)
```

```text
ndarray OK
```

### SciPy sparse matrices

[`from_scipy`][structax.interop.scipy.from_scipy] wraps a SciPy sparse matrix by its coordinate entries without forming it.
By default the result is applied entry by entry, which suits a named iteration. With
`static_pattern=True` it becomes a [`static_sparse`][structax.static_sparse] operator, whose fixed pattern allows a
symbolic analysis and a sparse Cholesky factorization.

```python
import jax
import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla

import structax as stx
from structax.interop.scipy import from_scipy

jax.config.update("jax_enable_x64", True)
n = 30
T = sp.diags([-np.ones(n - 1), 2 * np.ones(n), -np.ones(n - 1)], [-1, 0, 1])
L = (sp.kron(T, sp.eye(n)) + sp.kron(sp.eye(n), T)).tocsr()  # 900 x 900, 4,380 entries
b = np.random.default_rng(0).standard_normal(n * n)

iterative = from_scipy(L, stx.positive_definite)
direct = from_scipy(L, stx.positive_definite, static_pattern=True)
x_cg = stx.compute(stx.solve(iterative, b, method=stx.CG(rtol=1e-10)))
x_chol, logdet = stx.compute((stx.solve(direct, b), stx.logdet(direct)))

expected = spla.spsolve(L.tocsc(), b)
np.testing.assert_allclose(x_cg.value, expected, rtol=1e-7)
np.testing.assert_allclose(x_chol.value, expected, rtol=1e-10)
np.testing.assert_allclose(logdet.value, np.linalg.slogdet(L.toarray())[1], rtol=1e-12)
print(x_cg.status_name, x_chol.status_name)
```

```text
OK OK
```

`from_scipy` builds JAX arrays by default. To stay in NumPy, pass `asarray=np.asarray`
inside [`stx.use_backend("numpy")`][structax.use_backend]; without it, the operator holds JAX arrays and the
plan refuses to mix them with NumPy ones. Pass `asarray=torch.as_tensor` for PyTorch.

```python
import numpy as np
import scipy.sparse as sp

import structax as stx
from structax.interop.scipy import from_scipy

n = 30
T = sp.diags([-np.ones(n - 1), 2 * np.ones(n), -np.ones(n - 1)], [-1, 0, 1])
L = (sp.kron(T, sp.eye(n)) + sp.kron(sp.eye(n), T)).tocsr()
b = np.random.default_rng(0).standard_normal(n * n)

with stx.use_backend("numpy"):
    A = from_scipy(L, stx.positive_definite, static_pattern=True, asarray=np.asarray)
    x, logdet = stx.compute((stx.solve(A, b), stx.logdet(A)))

np.testing.assert_allclose(L @ x.value, b, atol=1e-10)
print(type(x.value).__name__, x.status_name, logdet.status_name)
```

```text
ndarray OK OK
```

Without JAX x64, `from_scipy` refuses float64 values rather than round them.
[`to_scipy(a, format="coo")`][structax.interop.scipy.to_scipy] exports a `Sparse` or [`StaticSparse`][structax.structures.sparse_direct.StaticSparse] operator back to a
SciPy `coo_array`, `csr_array` or `csc_array` without forming a dense matrix. The
[sparse matrices example](../examples/sparse-matrices.md) solves, takes log
determinants and computes variances on a sparse matrix with each backend.

## JAX PyTrees and Flax Linen

`structax.interop.jax` works with ordinary JAX PyTrees (dicts, lists, tuples,
NamedTuples and registered dataclasses) and needs no other library. [`space(tree)`][structax.interop.jax.space]
flattens the inexact leaves into one parameter vector, gives Jacobians and Hessians in
those coordinates as operators, and [`unravel(vector)`][structax.interop.jax.Space.unravel] restores the tree, with
non-array leaves left as they were. [`linear(fn, in_example, *args)`][structax.interop.jax.linear] wraps a linear map
between PyTrees, with its adjoint from `jax.linear_transpose`.

```python
import jax
import jax.numpy as jnp

import structax as stx
from structax.interop.jax import linear, space

jax.config.update("jax_enable_x64", True)
params = {"w": jnp.array([2.0, -1.0]), "b": jnp.array(0.5), "tag": "fixed"}
coords = space(params)


def loss(p, target):
    return 0.5 * jnp.sum((p["w"] + p["b"] - target) ** 2) + 0.1 * jnp.sum(p["w"] ** 2)


target = jnp.array([1.0, 2.0])
H = stx.assume(coords.hessian(loss, target), stx.positive_definite)
g = jax.grad(lambda v: loss(coords.unravel(v), target))(coords.vector)
step = stx.compute(stx.solve(H, g, method=stx.CG(rtol=1e-12)), limits=stx.Limits(form=0))
updated = coords.unravel(coords.vector - step.unwrap())

A = linear(
    lambda x, scale: {"a": scale * x["a"] + x["b"], "b": x["a"] + 3 * x["b"]},
    {"a": jnp.zeros(2), "b": jnp.zeros(2)},
    jnp.array(2.0),
)
y = stx.compute(stx.solve(A, jnp.ones(4), method=stx.GMRES(rtol=1e-12)), limits=stx.Limits(form=0))
print(updated["tag"], step.status_name, y.status_name)
```

```text
fixed OK OK
```

Pass the arrays a function depends on through `args`, as `target` and `scale` are
here, rather than closing over them, so that they stay inputs of the plan. For Flax
Linen, pass `space(variables["params"])` and call `model.apply({"params": p}, x)` in
the function.

## Flax NNX

[`structax.interop.flax.space(model)`][structax.interop.flax.space] selects a module's `nnx.Param`s (or any NNX
filter) as flat coordinates. [`space.jacobian(f, *args)`][structax.interop.flax.Space.jacobian] is the Jacobian of
`f(model, *args)` in those coordinates, known only by its products, and
[`space.state(vector)`][structax.interop.flax.Space.state] gives the state to pass to `nnx.update`. Here it takes one damped
Gauss–Newton step for a small regression network.

```python
import jax
import jax.numpy as jnp
from flax import nnx

import structax as stx
from structax import curvature
from structax.interop.flax import space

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

coords = space(model)  # every nnx.Param, as one vector of 81 coordinates
J = coords.jacobian(lambda m, X: m(X), X)  # 40 x 81, known only by its products
H = curvature.gauss_newton(J, damping=1.0)
g = coords.ravel(nnx.grad(loss)(model, X, y))
step = stx.compute(stx.solve(H, g, method=stx.CG(rtol=1e-10)), limits=stx.Limits(form=0))

before = loss(model, X, y)
nnx.update(model, coords.state(coords.vector - step.unwrap()))
print(J.shape, step.status_name, bool(loss(model, X, y) < before))
```

```text
(40, 81) OK True
```

??? success "Check against a dense Gauss–Newton step"

    ```python
    import numpy as np

    dense_J = jax.jacfwd(lambda v: coords.unravel(v)(X))(coords.vector)
    dense_H = dense_J.T @ dense_J + np.eye(coords.size)
    np.testing.assert_allclose(step.value, np.linalg.solve(dense_H, g), rtol=1e-6, atol=1e-9)
    ```

The parameters are float64 because CG is held to its tolerance: with float32 parameters
a tight `rtol` cannot be met and the status says `NOT_CONVERGED`. [`interop.flax.linear`][structax.interop.flax.linear]
wraps a linear NNX module, such as an `nnx.Conv` or an `nnx.Linear` with
`use_bias=False`, as an operator.

## Equinox

[`structax.interop.equinox.linear`][structax.interop.equinox.linear] wraps a linear Equinox module.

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

x = stx.compute(stx.solve(C, b, method=stx.GMRES(rtol=1e-12)))
np.testing.assert_allclose(layer(x.value.reshape(1, 20)).ravel(), b, rtol=1e-10)
print(C.shape, x.status_name)
```

```text
(20, 20) OK
```

[`structax.interop.equinox.space(model, filter_spec)`][structax.interop.equinox.space] selects parameters with an Equinox
filter and gives their Jacobians and Hessians as operators. The
[second-order training example](../examples/second-order-training.md) trains a model
with it.

## PyTorch

Operators built from PyTorch tensors plan and run with PyTorch, and their derivatives
go through `torch.autograd`. [`structax.interop.torch.linear(module, in_example)`][structax.interop.torch.linear] wraps a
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

x = stx.compute(stx.solve(C, b, method=stx.GMRES(rtol=1e-12)))
torch.testing.assert_close(layer(x.value.reshape(1, 20)).ravel(), b)
print(C.shape, x.status_name)
```

```text
(20, 20) OK
```

[`structax.interop.torch.space(model)`][structax.interop.torch.space] gives flat parameter coordinates for an
`nn.Module`, with `vector`, [`ravel`][structax.interop.torch.Space.ravel], [`unravel`][structax.interop.torch.Space.unravel], and Jacobians and Hessians as
operators. The PyTorch tab of the
[second-order training example](../examples/second-order-training.md) takes
Gauss–Newton steps with its Jacobian. [`from_torch_sparse(tensor, *properties)`][structax.interop.torch.from_torch_sparse]
wraps 2D COO, CSR and CSC tensors and keeps their device, dtype and gradients; pass
`static_pattern=True` for sparse direct plans.

??? warning "Module configuration is captured at construction"

    `linear` and the Jacobians and Hessians of `space` work on a copy of the module's
    configuration, including its training mode, taken when you build them. Calling
    `model.train()` or `model.eval()` afterwards does not change an operator you already
    built; build it again. The parameters and buffers are tensor inputs of the
    operator. `space(model).vector`, `ravel` and `unravel` need no copy and work for
    any module.

??? warning "Modules that hold a lock or another resource"

    A module that owns an object that cannot be copied, such as a `threading.Lock`,
    names a replacement for the snapshot:
    `space(model, resource_copies=[(model.lock, threading.Lock())])`. `linear` takes the
    same argument, and it works for third-party classes. Each replacement belongs to
    that snapshot alone.

??? warning "Callbacks stored on a module"

    A module's computation must depend only on its arguments and the state it owns.
    Python copies a function by reference, so a callback such as
    `self.f = lambda x: self.scale * x` would keep the original module alive and read
    its current `scale`. Structax refuses a copy that still shares a callback's closure
    with the source. Put the calculation in a method, rebuild the callback in the
    module's `__setstate__`, or pass the coefficient as an explicit input to [`stx.linear`][structax.linear].

## Lineax

[`structax.interop.lineax.from_lineax`][structax.interop.lineax.from_lineax] keeps the structure of Lineax matrices,
diagonals, tridiagonals and their sums, products and scalings, and turns the symmetric
and positive semidefinite tags into promises. [`to_lineax`][structax.interop.lineax.to_lineax] goes the other way: a Lineax
solver applies the Structax plan for `K @ x`, never forms `K` beyond `limits`, and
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
    operator = to_lineax(K, limits=stx.Limits(form=0))  # 600 x 600, never formed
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

Structax compiles plans to standard JAX and PyTorch array primitives, so the same code
runs on CPU or GPU without changes once a CUDA-enabled JAX or PyTorch build is installed
(for JAX, `pip install "jax[cuda12]" structax`; Structax depends only on `jax` and leaves
an existing GPU/TPU installation untouched).

Two structural advantages become especially pronounced on GPU:

- **VRAM bounds.** Dense float64 matrices exhaust 48 GB VRAM around $n \approx 75{,}000$.
  With [`Limits(form=0)`][structax.Limits] (or a small core cap), Structax never forms the ambient matrix.
- **Parallel scans.** Associative prefix scans such as
  [`LinearGaussianSSM.filter(y, parallel=True)`][structax.state_space.LinearGaussianSSM.filter] reduce depth from $O(T)$ to $O(\log T)$
  and saturate GPU cores.

Measured on one NVIDIA RTX 6000 Ada (48 GB) in float64 after JIT compilation (median of
15 calls, with backward-error checks included):

| Problem | Size | Structax | Baseline on GPU |
|---|---|---|---|
| Diagonal + rank-50 solve and log determinant | $n = 16{,}384$ | 1.1 ms | 1,482 ms (dense JAX, 2.1 GB) |
| Diagonal + rank-50 solve and log determinant | $n = 100{,}000$ | 2.1 ms | OOM (dense needs 80 GB) |
| Diagonal + rank-50 solve and log determinant | $n = 1{,}000{,}000$ | 36 ms | OOM (dense needs 8 TB) |
| Sum of two Kronecker products, solve and logdet | $n = 16{,}384$ ($128^2$) | 11 ms | 1,351 ms (dense JAX, 2.1 GB) |
| 2D 5-point Laplacian solve ([`Limits(form=0)`][structax.Limits]) | $n = 1{,}000{,}000$ ($1000^2$) | 3.5 ms (exact DST) | 141 ms (matrix-free CG) |
| [`LinearGaussianSSM.filter`][structax.state_space.LinearGaussianSSM.filter] ($d = 4$, `parallel=True`) | $T = 32{,}768$ | 9.0 ms | 3,891 ms (sequential scan, 430×) |

**Current JAX CUDA caveat:** JAX does not yet ship CUDA lowerings for `schur` or
`hessenberg`. Non-Hermitian matrix functions (Schur–Parlett), Bartels–Stewart Sylvester
and Lyapunov solves, and generalized Schur pencils therefore run on CPU under JAX; all
Cholesky, Hermitian eigensolvers, Krylov iterations, sketches, transforms, sparse
factorizations, parallel scans, sampling and derivatives run natively on GPU.

## Lean

`structax.interop.lean` exports the theorems a plan relies on as Lean 4 source.
[Lean proofs](../concepts/lean-proofs.md) shows how to check them.
