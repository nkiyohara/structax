# Tensors and networks

A Kronecker product, a low-rank update and a diagonal are all contractions of small
stored tensors. Structax represents every such contraction as a `TensorNetwork`: stored
arrays (nodes) joined by summed indices (wires), with some indices left free as rows
and some as columns. `stx.einsum` writes a network in Einstein summation notation, and
the NumPy-style builders (`stx.tensor_ops.sum`, `stx.tensor_ops.moveaxis`, `stx.tensor_ops.cumsum` and the others) also
produce networks. A network is an operator, so queries are written for it as for any
other operator, and the planner treats it as one more representation of the same
matrix.

## Contractions as operators

`stx.einsum(subscripts, *operands)` contracts arrays and operators without evaluating
anything. The output side of the subscripts may put a `|` between the row indices and
the column indices; this *cut* says which free indices index rows and which index
columns. Without a cut, two free indices form a matrix, and any other number forms a
tensor with no columns.

```python
import jax
import jax.numpy as jnp
import numpy as np

import structax as stx

jax.config.update("jax_enable_x64", True)
x = jnp.asarray(np.random.default_rng(0).standard_normal((2, 3, 4)))

T = stx.einsum("abc->ca|b", x)  # rows indexed by (c, a), columns by b
print(T.signature, T.shape)
print(stx.compute(T).shape)
print(bool(jnp.allclose(stx.compute(T), x.transpose(2, 0, 1))))
```

```text
Signature((4, 2) ← (3,)) (8, 3)
(4, 2, 3)
True
```

`T` is an 8 × 3 operator whose rows are indexed by pairs. `stx.compute(T)` returns its
entries in tensor layout, rows first, and `T @ v`, `stx.inv(T.H @ T)` or `stx.diagonal`
are planned as for any other operator. No transpose or copy of `x` is made: the network
keeps `x` as stored and records how its axes are read.

## Typed tensor spaces

The rows and columns of a network are `TensorSpace`s, ordered products of `Axis`
objects. An axis has a size and, optionally, a name and a block partition. A
`Signature(outputs=..., inputs=...)` pairs the two spaces, and
`TensorNetwork.from_array(array, signature=signature)` wraps an array with them. Names are
checked: two networks can be added only when their axes agree.

```python
import jax.numpy as jnp
import numpy as np

import structax as stx
from structax.tensor_ops import Axis, Signature, TensorNetwork, TensorSpace

t = jnp.asarray(np.random.default_rng(1).standard_normal((2, 3, 4)))
rows = TensorSpace((Axis(2, "site"), Axis(3, "spin")))
columns = TensorSpace((Axis(4, "bond"),))
T = TensorNetwork.from_array(t, signature=Signature(outputs=rows, inputs=columns))
print(T.shape, T.tensor_shape)

orbital = TensorSpace((Axis(2, "site"), Axis(3, "orbital")))
other = TensorNetwork.from_array(t, signature=Signature(outputs=orbital, inputs=columns))
try:
    T + other
except ValueError as error:
    print(error)
```

```text
(6, 4) (2, 3, 4)
incompatible typed axes Axis(3, "spin") and Axis(3, "orbital")
```

## Diagonals, copies and repeated labels

A label repeated in the output copies its coordinate. `"i->i|i"` places one vector on
both sides of the cut, which is a diagonal matrix, and the planner recognizes it as
one: the solve below divides by the entries, as it would for `stx.diag(d)`.

```python
import jax.numpy as jnp

import structax as stx

d = jnp.array([2.0, 4.0, 5.0])
D = stx.einsum("i->i|i", d)
print(D.shape, stx.compute(stx.inv(D) @ jnp.ones(3)))
print(stx.plan(stx.inv(D) @ jnp.ones(3)).explain(brief=True))
```

```text
(3, 3) [0.5  0.25 0.2 ]
solve(K, y)
  through_a_form  (K)
    expose_diagonal_wires  (K)
    solve_diagonal  (the factorization of K)
residual check for solve(K, y)
  apply_wire_contraction  (K)  [contraction path 1 of K]
```

## Equivalent representations

`stx.kron(A, B)` and `stx.einsum("ij,kl->ik|jl", A, B)` represent the same matrix.
The planner keeps both, and every other form its rules derive, in one class of an
e-graph, so a query asked of either is answered by the same rules at the same cost:

```python
import jax
import jax.numpy as jnp
import numpy as np

import structax as stx

jax.config.update("jax_enable_x64", True)
rng = np.random.default_rng(0)


def spd(n):
    g = rng.standard_normal((n, n))
    return stx.dense(jnp.asarray(g @ g.T + n * np.eye(n)), stx.positive_definite)


A, B = spd(30), spd(40)
y = jnp.ones(1200)
for K in (stx.kron(A, B), stx.einsum("ij,kl->ik|jl", A, B)):
    print(stx.cost((stx.inv(K) @ y, stx.logdet(K))))
```

```text
stage       |  flops | stored entries | depth
factor      |  62985 |          27731 |    46
solve(K, y) | 176349 |          10726 |    47
logdet(K)   |    365 |            231 |    25
checks      | 127763 |          32797 |   133
stage       |  flops | stored entries | depth
factor      |  62985 |          27731 |    46
solve(K, y) | 176349 |          10726 |    47
logdet(K)   |    365 |            231 |    25
checks      | 127763 |          32797 |   133
```

Each plan factors the 30 × 30 and 40 × 40 factors and does not form the 1200 × 1200
product.
The two differ only in the residual check, which applies `K` as written.

The same applies to sums. $A \otimes B + C \otimes E$ is a Kronecker pencil, solved
through the generalized eigendecompositions of $(A, C)$ and $(B, E)$, and the
`einsum` form reaches the same `pencil` rule:

```python
import jax
import jax.numpy as jnp
import numpy as np

import structax as stx

jax.config.update("jax_enable_x64", True)
rng = np.random.default_rng(1)


def spd(n):
    g = rng.standard_normal((n, n))
    return stx.dense(jnp.asarray(g @ g.T + n * np.eye(n)), stx.positive_definite)


A, B, C, E = spd(20), spd(30), spd(20), spd(30)
pencil = stx.kron(A, B) + stx.kron(C, E)
network = stx.einsum("ij,kl->ik|jl", A, B) + stx.einsum("ij,kl->ik|jl", C, E)
limits = stx.Limits(max_dense_entries=900)
y = jnp.ones(600)
for K in (pencil, network):
    plan = stx.plan((stx.inv(K) @ y, stx.logdet(K)), limits=limits)
    print(sorted({rule.name for rule in plan.rules_used} & {"pencil", "separate_axes"}))
x1, x2 = (stx.compute(stx.inv(K) @ y, limits=limits) for K in (pencil, network))
print(bool(jnp.allclose(x1, x2)))
```

```text
['pencil', 'separate_axes']
['pencil', 'separate_axes']
True
```

The promises on the factors matter: `stx.positive_definite` on `A` and `B` lets the plan
take a Cholesky factor of each. A promise on the whole product says nothing about the
factors, so the planner would need an eigendecomposition instead.

## Weighted low-rank updates

$D + U \operatorname{diag}(w) U^{\mathsf T}$ is `stx.einsum("ir,r,jr->i|j", U, w, U)`
added to a diagonal: the weight vector sits on the summed index $r$. The planner sees
the update through the network, and the solve and log determinant use the Woodbury
identity and the matrix determinant lemma with one $r \times r$ factorization:

```python
import jax
import jax.numpy as jnp
import numpy as np

import structax as stx

jax.config.update("jax_enable_x64", True)
rng = np.random.default_rng(0)
n, r = 2000, 8
d = jnp.asarray(rng.uniform(1.0, 2.0, n))
U = jnp.asarray(rng.standard_normal((n, r)))
w = jnp.asarray(rng.uniform(0.5, 1.5, r))

K = stx.diag(d, stx.positive_definite) + stx.einsum("ir,r,jr->i|j", U, w, U)
queries = stx.inv(K) @ jnp.ones(n), stx.logdet(K)
x, logdet = stx.compute(queries)
print(*stx.explain(queries, brief=True).splitlines()[:3], sep="\n")
```

```text
solve(K, y)
  expose_star_factors  (K.terms[1])
    woodbury  (K)  [update: intermediate of K]
```

??? success "Checked against a dense computation"

    ```python
    dense = np.diag(d) + (U * w) @ U.T
    np.testing.assert_allclose(x, np.linalg.solve(dense, np.ones(n)), rtol=1e-9)
    np.testing.assert_allclose(logdet, np.linalg.slogdet(dense)[1], rtol=1e-12)
    ```

## NumPy-style builders

These functions take the arguments of their NumPy namesakes and return a network
instead of an array. Each is linear in its array argument, so the result composes with
other networks and operators and is evaluated only when you ask for it.

| Kind | Builders |
|---|---|
| Contractions | `einsum`, `tensordot`, `inner`, `outer`, `multiply`, `sum`, `mean` |
| Axis layout | `moveaxis`, `swapaxes`, `reshape`, `expand_dims`, `squeeze`, `broadcast_to` |
| Copies and joins | `repeat`, `tile`, `concatenate`, `stack` |
| Shifts and differences | `flip`, `roll`, `pad`, `diff`, `cumsum` |
| Constants of a given size | `zeros`, `zeros_like`, `ones`, `ones_like` |

`stx.tensor_ops.as_operator(tensor, out_axes=..., in_axes=...)` puts a cut into a tensor, and
`stx.tensor_ops.partial_trace`, `stx.tensor_ops.axis_permutation`, `stx.tensor_ops.rowwise_kron`, `stx.tensor_ops.cp_unfold` and
`stx.tensor_ops.tucker_unfold` build the multi-axis operators of
[Operators and queries](operators-and-queries.md#builders).

```python
import jax
import jax.numpy as jnp
import numpy as np

import structax as stx

jax.config.update("jax_enable_x64", True)
x = jnp.asarray(np.random.default_rng(0).standard_normal((3, 4)))
pairs = {
    "cumsum": (stx.tensor_ops.cumsum(x, axis=0), np.cumsum(x, axis=0)),
    "roll": (stx.tensor_ops.roll(x, 1, axis=1), np.roll(x, 1, axis=1)),
    "pad": (stx.tensor_ops.pad(x, ((1, 0), (0, 2))), np.pad(x, ((1, 0), (0, 2)))),
    "diff": (stx.tensor_ops.diff(x, axis=1), np.diff(x, axis=1)),
    "moveaxis": (stx.tensor_ops.moveaxis(x, 0, 1), np.moveaxis(x, 0, 1)),
}
for name, (network, expected) in pairs.items():
    print(f"{name:8} {type(network).__name__}  {bool(np.allclose(stx.compute(network), expected))}")
```

```text
cumsum   TensorNetwork  True
roll     TensorNetwork  True
pad      TensorNetwork  True
diff     TensorNetwork  True
moveaxis TensorNetwork  True
```

## Derivatives of contractions

A contraction is linear in each of its nodes. The derivative with respect to one node
is therefore the same network with that node removed, contracted with the incoming
cotangent: a network with a hole where the node was. Structax computes reverse-mode
derivatives this way (the `contract_pullback` rule), and forward-mode derivatives by
inserting each tangent in its node's place and summing over nodes. Both are
contractions, planned like any other, and the identity behind them is a Lean theorem,
`Structax.Hypergraph.hole_vjp_trace_identity`.

```python
import jax
import jax.numpy as jnp
import numpy as np

import structax as stx

jax.config.update("jax_enable_x64", True)
rng = np.random.default_rng(2)
G1, G2, G3 = (jnp.asarray(rng.standard_normal(s)) for s in ((6, 4), (4, 6, 4), (4, 6)))


@stx.compute
def squared_norm(G1, G2, G3):
    psi = stx.einsum("ia,ajb,bk->ijk", G1, G2, G3)  # a three-site tensor train
    return stx.einsum("ijk,ijk->", psi, psi)


gradient = jax.grad(squared_norm, argnums=1)(G1, G2, G3)

psi = stx.einsum("ia,ajb,bk->ijk", G1, G2, G3)
plan = stx.plan(stx.einsum("ijk,ijk->", psi, psi))
print(plan.explain(brief=True, derivative="reverse"))
```

```text
Primal
tensor_entries(K)
  contract_network  (K)  [contraction path 1 of K]

Reverse mode (cost includes a 3× estimate for backend VJP work)
tensor_entries(K)
  contract_pullback  (K)
```

??? success "Checked against differentiating the dense contraction"

    ```python
    def dense(G2):
        return jnp.sum(jnp.einsum("ia,ajb,bk->ijk", G1, G2, G3) ** 2)


    np.testing.assert_allclose(gradient, jax.grad(dense)(G2), rtol=1e-10)
    ```

`plan.diagram(derivative="reverse")` draws the derivative program, with one output per
node; see [Planning and limits](planning-and-limits.md#diagrams). PyTorch autograd
receives the same derivative rules.

## See also

- [Operators and queries](operators-and-queries.md): the structured builders and the
  queries.
- [How it works](../concepts/how-it-works.md#2-candidate-rules): rules,
  equivalences and the e-graph.
- [Extending Structax](extending.md#an-equivalence): writing an equivalence of your own.
