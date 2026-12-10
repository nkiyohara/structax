<!-- generated-from: notebooks/structured_layers.py -->

# Structured layers and determinants in machine learning

<div class="notebook-actions" markdown>

[Open in Colab](https://colab.research.google.com/github/nkiyohara/structax/blob/main/notebooks/structured_layers.ipynb){ .md-button .md-button--primary .notebook-colab target="_blank" rel="noopener" }
[Download .ipynb](https://raw.githubusercontent.com/nkiyohara/structax/main/notebooks/structured_layers.ipynb){ .md-button .notebook-download download="structured_layers.ipynb" }

</div>

Many models in machine learning are built from matrices with a known structure: a
low-rank adapter, a butterfly, a Hadamard transform, a bank of rotations, an identity
plus a low-rank update. A dense $d \times d$ matrix costs $d^2$ to store and apply and
$d^3$ to factor or take a determinant of; the structure is what lets a model use a
width of thousands. Write the structure as an operator and Structax applies it,
factors it or takes its determinant without forming the dense matrix.

This notebook covers four places where that matters: determinantal point processes,
whose probabilities are ratios of determinants; structured linear layers; the log
determinants of normalizing flows; and the Gram matrix of a Khatri–Rao product. Each
result is checked against a dense computation.

**You'll use:** `stx.low_rank`, `stx.kron`, `stx.mapped_direct_sum`,
`stx.permutation`, `stx.selection` and the entrywise product `stx.multiply`
([Operators](../reference/operators.md));
`stx.logdet`, `stx.logabsdet` and `stx.diagonal` ([Queries](../reference/queries.md));
`stx.cost`, `stx.explain` and `stx.Limits`
([Planning and execution](../reference/planning.md)).

**Hardware:** CPU. A GPU is optional, for larger dimensions.

```python
import jax
import jax.numpy as jnp
import numpy as np

import structax as stx

jax.config.update("jax_enable_x64", True)
```

## Determinantal point processes

A determinantal point process (DPP) picks a subset of items that is both relevant and
diverse. Give each item $i$ a feature vector $u_i$ and collect them as the rows of
$U$; the L-ensemble with kernel $L = UU^\top$ picks a subset $S$ with probability
proportional to $\det L_S$, the squared volume spanned by the features of the items
in $S$. Two items with nearly parallel features span almost no volume, so a DPP
rarely picks both: it repels similar items. The normalizer and the probability that
item $i$ is included are

$$
\Pr(S) = \frac{\det L_S}{\det(I + L)}, \qquad
\Pr(i \in S) = 1 - \left[(I + L)^{-1}\right]_{ii}.
$$

Here the items are the $2000$ points of a $50 \times 40$ grid, and a point's feature
vector is the Kronecker product of a feature of its column and a feature of its row:
six Gaussian bumps across the columns and eight down the rows. Nearby points have
similar features, so the DPP spreads its points out. The feature matrix is
$U = A \otimes B$, of rank $6 \times 8 = 48$, and $L$ is $2000 \times 2000$.

```python
def bumps(x, count):
    """`count` Gaussian bumps spread across the values `x`, one per column."""
    centres = np.linspace(x.min(), x.max(), count)
    width = centres[1] - centres[0]
    return np.exp(-0.5 * ((x[:, None] - centres) / width) ** 2)


columns, rows = np.linspace(0, 1, 50), np.linspace(0, 0.8, 40)
a, b = bumps(columns, 6), bumps(rows, 8)
U = stx.kron(stx.dense(a), stx.dense(b))
n, rank = U.shape
L = U @ U.H
normalizer = stx.assume(stx.identity(n) + L, stx.positive_definite)
subset = np.array([3, 141, 572, 1009, 1650])
select = stx.selection(subset, n)
L_S = stx.assume(select @ L @ select.H, stx.positive_definite)

queries = stx.logdet(normalizer), stx.logdet(L_S), stx.diagonal(stx.inv(normalizer))
limits = stx.Limits(max_dense_entries=rank**2)  # room for the 48 × 48 core, nothing larger
log_z, log_det_s, inverse_diagonal = stx.compute(queries, limits=limits, errors="raise")
log_probability, inclusion = log_det_s - log_z, 1 - inverse_diagonal
print(stx.cost(queries, limits=limits))
print(f"log Pr(S) for the five items: {log_probability:.2f}")
print(f"expected subset size, the sum of Pr(i ∈ S): {inclusion.sum():.2f}")
```

```text
stage               |    flops | stored entries | depth
factor              |   470123 |          47258 |    42
logdet(K[0])        |      257 |            216 |    23
logdet(K[1])        |       33 |             30 |    14
diagonal(inv(K[0])) | 77871492 |          23979 |    34
checks              |     6025 |           4028 |    28
log Pr(S) for the five items: -109.42
expected subset size, the sum of Pr(i ∈ S): 29.88
```

**What Structax did.** In the cost table, `K[0]` is $I + L$ and `K[1]` is $L_S$. By the
matrix determinant lemma, $\det(I_n + UU^\top) = \det(I_{48} + U^\top U)$, and
$U^\top U$ is itself a Kronecker product of two small Gram matrices. One $48 \times 48$
Cholesky factor serves the normalizer and, through Woodbury, the inverse diagonal, which
is read column by column without storing $(I + L)^{-1}$. $L_S$ is the $5 \times 5$ Gram
matrix of five rows of $U$.

??? success "Checked against a dense computation"

    ```python
    features = np.kron(a, b)
    dense = features @ features.T
    system = np.eye(n) + dense
    expected_z = np.linalg.slogdet(system)[1]
    np.testing.assert_allclose(log_z, expected_z)
    np.testing.assert_allclose(
        log_probability, np.linalg.slogdet(dense[np.ix_(subset, subset)])[1] - expected_z
    )
    np.testing.assert_allclose(inclusion, np.diag(np.linalg.solve(system, dense)))
    ```

### Drawing samples

To see the repulsion, draw subsets. The standard spectral sampler (Kulesza and Taskar,
Algorithm 1) works with the eigenvectors of $L$, and those come from the
$48 \times 48$ Gram matrix $U^\top U$, not from the $2000 \times 2000$ kernel: if
$U^\top U = V \Lambda V^\top$, the eigenvectors of $L$ with nonzero eigenvalues are
the columns of $UV\Lambda^{-1/2}$. The sampler keeps eigenvector $k$ with
probability $\lambda_k / (1 + \lambda_k)$, then picks items one at a time, each time
projecting the chosen item out of the remaining eigenvectors. Every subset it returns
is a DPP sample, and the mean size of many subsets approaches the sum of the
inclusion probabilities computed above.

```python
eigenvalues, eigenvectors = np.linalg.eigh(np.kron(a.T @ a, b.T @ b))
positions = np.stack(np.meshgrid(columns, rows, indexing="ij"), -1).reshape(n, 2)


def sample_dpp(rng):
    keep = rng.uniform(size=rank) < eigenvalues / (1 + eigenvalues)
    basis = features @ (eigenvectors[:, keep] / np.sqrt(eigenvalues[keep]))
    chosen = []
    while basis.shape[1]:
        weights = (basis**2).sum(axis=1)
        item = rng.choice(n, p=weights / weights.sum())
        chosen.append(item)
        pivot = np.argmax(np.abs(basis[item]))
        basis = basis - np.outer(basis[:, pivot] / basis[item, pivot], basis[item])
        basis = np.linalg.qr(np.delete(basis, pivot, axis=1))[0]
    return np.array(chosen)


def nearest_neighbour_distances(points):
    distances = np.linalg.norm(points[:, None] - points[None], axis=-1)
    np.fill_diagonal(distances, np.inf)
    return distances.min(axis=1)


rng = np.random.default_rng(1)
samples = [sample_dpp(rng) for _ in range(200)]
uniform = [rng.choice(n, size=len(s), replace=False) for s in samples]
dpp_gaps = np.concatenate([nearest_neighbour_distances(positions[s]) for s in samples])
uniform_gaps = np.concatenate([nearest_neighbour_distances(positions[s]) for s in uniform])
print(f"mean size of 200 DPP samples: {np.mean([len(s) for s in samples]):.2f}")
print(
    f"points with a neighbour closer than 0.05: DPP {np.mean(dpp_gaps < 0.05):.0%}, "
    f"uniform {np.mean(uniform_gaps < 0.05):.0%}"
)
```

```text
mean size of 200 DPP samples: 29.84
points with a neighbour closer than 0.05: DPP 4%, uniform 24%
```

The comparison is with subsets of the same sizes drawn uniformly at random from the
grid, where points fall independently of one another and often land side by side.

![A determinantal point process spreads its points out](../figures/examples/structured-layers-dpp-light.svg#only-light)
![A determinantal point process spreads its points out](../figures/examples/structured-layers-dpp-dark.svg#only-dark)

## Structured linear layers

Four layers of width $d = 1024$, applied to a batch of 64 inputs. Each replaces a dense
weight by a product of cheap factors:

- **LoRA** fine-tunes a large frozen weight $W_0$ by training only a rank-8 update:
  $W_0 + BA$, with $2 \times 1024 \times 8$ trainable entries instead of $1024^2$.
- **Monarch** is $P^\top L P R$, with $L$ and $R$ block diagonal with 32 blocks of
  $32 \times 32$, and $P$ the permutation that transposes a $32 \times 32$ grid. $R$
  mixes coordinates within groups of 32, $P$ deals them out so that each group of the
  next stage holds one coordinate from every group, and $L$ mixes again: after two
  stages, every output depends on every input, as in a fast Fourier transform.
- **Walsh–Hadamard** is the Kronecker product of ten normalized $2 \times 2$ Hadamard
  matrices: an orthogonal transform that spreads every input over all outputs with
  signs $\pm 1$, in $\log_2 d$ stages of sums and differences.
- **RoPE** (rotary position embedding) rotates each pair of coordinates by its own
  angle, 512 blocks of $2 \times 2$. With the angles proportional to a token's
  position, the dot product of two rotated vectors depends only on their relative
  position.

```python
rng = np.random.default_rng(16)
d, batch, r, k = 1024, 64, 8, 32
X = rng.normal(size=(d, batch))

w0, B, A = rng.normal(size=(d, d)), rng.normal(size=(d, r)), rng.normal(size=(r, d))
lora = stx.dense(w0) + stx.low_rank(B, A.T)


def monarch_layer(left, right):
    blocks = left.shape[0]
    P = stx.permutation(np.arange(blocks**2).reshape(blocks, blocks).T.ravel())
    return (
        P.H @ stx.mapped_direct_sum(stx.dense, left) @ P @ stx.mapped_direct_sum(stx.dense, right)
    )


def walsh_layer(levels):
    h2 = stx.dense(np.array([[1.0, 1.0], [1.0, -1.0]]) / np.sqrt(2))
    return stx.kron(*[h2] * levels)


def rope_layer(angles):
    cos, sin = np.cos(angles), np.sin(angles)
    rotations = np.stack([np.stack([cos, -sin], -1), np.stack([sin, cos], -1)], -2)
    return stx.mapped_direct_sum(stx.dense, rotations)


left, right = rng.normal(size=(2, k, k, k))
angles = rng.uniform(0, 2 * np.pi, d // 2)
monarch, walsh, rope = monarch_layer(left, right), walsh_layer(10), rope_layer(angles)


def flops(query, limits):
    """Flops of the factor stage and the queries of a plan, without its output checks."""
    cost = stx.cost(query, limits=limits)
    return int(cost.factor.flops) + sum(int(q.flops) for q in cost.queries.values())


layers = {"LoRA": lora, "Monarch": monarch, "Walsh–Hadamard": walsh, "RoPE": rope}
no_forming = stx.Limits(max_dense_entries=0)
outputs = {name: stx.compute(op @ X, limits=no_forming) for name, op in layers.items()}
for name, op in layers.items():
    print(f"{name}: {flops(op @ X, no_forming):.2e} flops")
print(f"dense: {d * d * batch:.2e} flops")
```

```text
LoRA: 6.82e+07 flops
Monarch: 4.20e+06 flops
Walsh–Hadamard: 1.31e+06 flops
RoPE: 1.32e+05 flops
dense: 6.71e+07 flops
```

**What Structax did.** Each layer is applied factor by factor: LoRA as $W_0X + B(AX)$,
Monarch as two batched block products and two index shuffles, Walsh–Hadamard as one
$2 \times 2$ factor per axis of a $2^{10}$ tensor, and RoPE as 512 independent rotations.
`Limits(max_dense_entries=0)` guarantees that no layer was formed as a $1024 \times 1024$ matrix.
LoRA costs about as much as its frozen dense weight; its saving is in the $2dr$ trainable
entries, and it never adds $BA$ into $W_0$. The other three use about 16 to 510 times
fewer flops than a dense layer of the same width.

??? success "Checked against dense matrices"

    ```python
    from scipy.linalg import block_diag, hadamard  # noqa: E402

    perm = np.eye(d)[np.arange(d).reshape(k, k).T.ravel()]
    cos, sin = np.cos(angles), np.sin(angles)
    expected = {
        "LoRA": (w0 + B @ A) @ X,
        "Monarch": perm.T @ block_diag(*left) @ perm @ block_diag(*right) @ X,
        "Walsh–Hadamard": hadamard(d) / np.sqrt(d) @ X,
        "RoPE": block_diag(*[[[c, -s], [s, c]] for c, s in zip(cos, sin)]) @ X,
    }
    for name in layers:
        np.testing.assert_allclose(outputs[name], expected[name], atol=1e-10)
    ```

## Log determinants of normalizing flows

A normalizing flow turns a simple density into a complex one by pushing samples
through invertible maps. The density of $x = f^{-1}(z)$ follows from the change of
variables,

$$
\log p_X(x) = \log p_Z(f(x)) + \log\left\lvert\det \frac{\partial f}{\partial x}\right\rvert,
$$

so every layer needs the log determinant of its Jacobian, for every sample, at every
training step. A dense determinant costs $O(d^3)$, so flow layers are designed so
that their Jacobians have structure.

- A **planar** flow $f(x) = x + u \tanh(w^\top x + b)$ has Jacobian
  $I + h' u w^\top$, a rank-one update of the identity.
- A **Sylvester** flow $f(x) = x + Q_1 R_1 \tanh(R_2 Q_1^\top x + c)$ has Jacobian
  $I + Q_1 R_1 \operatorname{diag}(h') R_2 Q_1^\top$, a rank-$M$ update.
- An invertible **$1 \times 1$ convolution** applies the same channel-mixing matrix $W$
  at every pixel: its Jacobian is $I_p \otimes W$ in pixel-major order.

Here $x$ has $d = 4096$ coordinates, the Sylvester rank is $M = 16$, and the convolution
runs over a $64 \times 64$ image with 3 channels.

```python
def flow_jacobians(x, pixels, rng, M=16):
    """The Jacobians at `x` of a planar flow and a Sylvester flow of rank `M`, and of a
    1 × 1 convolution over `pixels` pixels with 3 channels, with random parameters."""
    d = x.shape[0]
    u, w, bias = rng.normal(size=d) / 64, rng.normal(size=d) / 64, 0.2
    slope = 1 - jnp.tanh(w @ x + bias) ** 2
    planar = stx.identity(d) + stx.low_rank(u[:, None], (slope * w)[:, None])

    Q1 = np.linalg.qr(rng.normal(size=(d, M)))[0]
    R1, R2 = np.triu(rng.normal(size=(2, M, M)) / 8)
    c = rng.normal(size=M)
    slopes = 1 - jnp.tanh(R2 @ Q1.T @ x + c) ** 2
    sylvester = stx.identity(d) + stx.dense(Q1 @ R1) @ stx.diag(slopes) @ stx.dense(R2 @ Q1.T)

    W = rng.normal(size=(3, 3))
    conv = stx.kron(stx.identity(pixels), stx.dense(W))
    parameters = {
        "u": u,
        "w": w,
        "slope": slope,
        "Q1": Q1,
        "R1": R1,
        "R2": R2,
        "c": c,
        "slopes": slopes,
        "W": W,
    }
    return (planar, sylvester, conv), parameters


rng = np.random.default_rng(7)
d, M = 4096, 16
x = jnp.asarray(rng.normal(size=d))
pixels = 64 * 64
(planar, sylvester, conv), parameters = flow_jacobians(x, pixels, rng, M)

queries = tuple(stx.logabsdet(J) for J in (planar, sylvester, conv))
small_core = stx.Limits(max_dense_entries=M * M)


@jax.jit
@stx.compute(limits=small_core)
def flow_log_dets(x_in):
    slope = 1 - jnp.tanh(parameters["w"] @ x_in + 0.2) ** 2
    slopes = 1 - jnp.tanh(parameters["R2"] @ parameters["Q1"].T @ x_in + parameters["c"]) ** 2
    p_op = stx.identity(d) + stx.low_rank(
        parameters["u"][:, None], (slope * parameters["w"])[:, None]
    )
    s_op = stx.identity(d) + stx.dense(parameters["Q1"] @ parameters["R1"]) @ stx.diag(
        slopes
    ) @ stx.dense(parameters["R2"] @ parameters["Q1"].T)
    return stx.logabsdet(p_op), stx.logabsdet(s_op), stx.logabsdet(conv)


log_dets = list(flow_log_dets(x))
print(stx.explain(queries[1], limits=small_core, brief=True))
```

```text
logabsdet(K)
  logabsdet_from_slogdet  (K)
    determinant_lemma  (K)  [update: K.terms[1]]
      slogdet_leaf  (K.terms[0])
      through_a_form  (intermediate of K)
        lu  (intermediate of K)
          materialize_dense  (intermediate of K)
            apply_sum  (intermediate of K)
              apply_leaf  (intermediate of K)
              apply_product  (intermediate of K)
                apply_leaf  (K.terms[1].factors[1])
                apply_leaf  (K.terms[1].factors[0])
                apply_leaf  (K.terms[1].factors[2])
        slogdet_product  (intermediate of K)
          slogdet_leaf  (intermediate of K)
          slogdet_leaf  (intermediate of K)
          slogdet_leaf  (intermediate of K)
```

**What Structax did.** The matrix determinant lemma,
$\det(I_d + PQ^\top) = \det(I_M + Q^\top P)$, reduced the planar Jacobian to a
scalar and the Sylvester Jacobian to an $M \times M$ determinant;
`Limits(max_dense_entries=M * M)` allowed nothing larger to be formed. The convolution's
log determinant is $p \log\lvert\det W\rvert$ from a single $3 \times 3$ factor, though
its Jacobian has $12{,}288$ rows.

??? success "The same by hand, with the formulas from the papers"

    ```python
    p = parameters
    expected = (
        np.log(abs(1 + p["slope"] * p["w"] @ p["u"])),
        np.linalg.slogdet(np.eye(M) + np.diag(p["slopes"]) @ p["R2"] @ p["R1"])[1],
        pixels * np.linalg.slogdet(p["W"])[1],
    )
    np.testing.assert_allclose(log_dets, expected, rtol=1e-12)
    ```

## How the cost grows with the width

The savings grow with the width. `stx.cost` reports the flops of a plan before
running it, so the same layers can be priced at widths $d$ from $64$ to $16{,}384$,
and the flow Jacobians on images of $d$ pixels with 3 channels, without applying
anything. A dense layer costs $d^2$ per input and a dense log determinant about
$\tfrac{2}{3}(3d)^3$.

```python
rng = np.random.default_rng(0)
widths = 4 ** np.arange(3, 8)  # 64 to 16384 coordinates
layer_flops = {"Monarch": [], "Walsh–Hadamard": [], "RoPE": []}
logdet_flops = {"planar": [], "Sylvester": [], "1 × 1 convolution": []}
for width in widths:
    blocks = int(np.sqrt(width))
    inputs = np.zeros((width, batch))
    for name, layer in zip(
        layer_flops,
        (
            monarch_layer(*np.zeros((2, blocks, blocks, blocks))),
            walsh_layer(int(np.log2(width))),
            rope_layer(np.zeros(width // 2)),
        ),
    ):
        layer_flops[name].append(flops(layer @ inputs, no_forming))
    jacobians, _ = flow_jacobians(jnp.zeros(3 * width), width, rng, M)
    for name, J in zip(logdet_flops, jacobians):
        logdet_flops[name].append(flops(stx.logabsdet(J), small_core))
growth = {name: counts[-1] / counts[0] for name, counts in (layer_flops | logdet_flops).items()}
growth |= {"dense layer": 256.0**2, "dense log determinant": 256.0**3}
print(f"flops at d = {widths[-1]:,} over flops at d = {widths[0]}:")
for name, factor in growth.items():
    print(f"  {name:<22}{factor:>12,.0f}")
```

```text
flops at d = 16,384 over flops at d = 64:
  Monarch                      4,061
  Walsh–Hadamard                 597
  RoPE                           254
  planar                         234
  Sylvester                      246
  1 × 1 convolution                1
  dense layer                 65,536
  dense log determinant   16,777,216
```

For 256 times the width, a dense layer costs 65,536 times as much and a dense log
determinant 16.8 million times. Monarch, with $\sqrt{d}$ blocks of
$\sqrt{d} \times \sqrt{d}$, grows like $d^{3/2}$; Walsh–Hadamard like $d \log d$;
RoPE and the planar and Sylvester determinants like $d$. The convolution's log
determinant does not grow at all: it is $p \log\lvert\det W\rvert$ for the same
$3 \times 3$ matrix $W$, whatever the number of pixels $p$.

![Flops of structured layers and flow log determinants against width](../figures/examples/structured-layers-scaling-light.svg#only-light)
![Flops of structured layers and flow log determinants against width](../figures/examples/structured-layers-scaling-dark.svg#only-dark)

## The Gram matrix of a Khatri–Rao product

The Khatri–Rao product $Z = A \odot B$ of $A$ ($I \times R$) and $B$ ($J \times R$) is
the column-wise Kronecker product, $z_r = a_r \otimes b_r$; it appears in every
alternating least-squares step of a CP tensor decomposition, where $Z$ has one row per
entry of a tensor unfolding and is far too tall to form. Its Gram matrix is
$Z^\mathsf{H} Z = (A^\mathsf{H} A) \ast (B^\mathsf{H} B)$, an entrywise product of two
small Gram matrices, because $(a_r \otimes b_r)^\mathsf{H}(a_s \otimes b_s) =
(a_r^\mathsf{H} a_s)(b_r^\mathsf{H} b_s)$. Selecting columns $r(R + 1)$ of $A \otimes B$
gives $Z$.

```python
rng = np.random.default_rng(14)
I_, J_, R = 300, 200, 16
a = rng.normal(size=(I_, R)) + 1j * rng.normal(size=(I_, R))
b = rng.normal(size=(J_, R)) + 1j * rng.normal(size=(J_, R))
A, B = stx.dense(a), stx.dense(b)
Z = stx.kron(A, B) @ stx.selection((R + 1) * np.arange(R), R * R).H
print(Z.shape)

identity = np.eye(R)
for gram in (Z.H @ Z, stx.multiply(A.H @ A, B.H @ B)):
    query = gram @ identity
    gram_matrix = stx.compute(query, limits=stx.Limits(max_dense_entries=R * R))
    print(stx.cost(query, limits=stx.Limits(max_dense_entries=R * R)))
```

```text
(60000, 16)
stage       |  flops | stored entries | depth
apply(K, y) | 269618 |           9131 |    26
checks      |    864 |            626 |     9
stage       |  flops | stored entries | depth
factor      | 264256 |          17025 |     8
apply(K, y) |   4112 |            288 |     3
checks      |    848 |            610 |     8
```

**What Structax did.** Both forms give the same $16 \times 16$ Gram matrix without
forming the $60{,}000 \times 16$ matrix $Z$. Written as $Z^\mathsf{H} Z$, it is applied
through the selected columns of $A \otimes B$; written as the entrywise product, the
plan forms the two small Gram matrices and multiplies them entry by entry. For least
squares with $Z$, prefer a QR or SVD formulation over the Gram, which squares the
condition number.

??? success "Checked against the explicit Khatri–Rao product"

    ```python
    z = np.column_stack([np.kron(a[:, r], b[:, r]) for r in range(R)])
    np.testing.assert_allclose(gram_matrix, z.conj().T @ z, rtol=1e-12)
    ```

## References

- A. Kulesza and B. Taskar, *Determinantal point processes for machine learning*,
  Foundations and Trends in Machine Learning 2012.
  [doi:10.1561/2200000044](https://doi.org/10.1561/2200000044)
- E. J. Hu, Y. Shen, P. Wallis, Z. Allen-Zhu, Y. Li, S. Wang, L. Wang and W. Chen,
  *LoRA: Low-rank adaptation of large language models*, ICLR 2022.
  [arXiv:2106.09685](https://arxiv.org/abs/2106.09685)
- T. Dao, B. Chen, N. Sohoni, A. Desai, M. Poli, J. Grogan, A. Liu, A. Rao, A. Rudra
  and C. Ré, *Monarch: Expressive structured matrices for efficient and accurate
  training*, ICML 2022. [arXiv:2204.00595](https://arxiv.org/abs/2204.00595)
- J. Su, M. Ahmed, Y. Lu, S. Pan, W. Bo and Y. Liu, *RoFormer: Enhanced transformer
  with rotary position embedding*, Neurocomputing 2024.
  [doi:10.1016/j.neucom.2023.127063](https://doi.org/10.1016/j.neucom.2023.127063)
- D. J. Rezende and S. Mohamed, *Variational inference with normalizing flows*, ICML
  2015. [arXiv:1505.05770](https://arxiv.org/abs/1505.05770)
- R. van den Berg, L. Hasenclever, J. M. Tomczak and M. Welling, *Sylvester normalizing
  flows for variational inference*, UAI 2018.
  [arXiv:1803.05649](https://arxiv.org/abs/1803.05649)
- D. P. Kingma and P. Dhariwal, *Glow: Generative flow with invertible 1×1
  convolutions*, NeurIPS 2018. [arXiv:1807.03039](https://arxiv.org/abs/1807.03039)
- T. G. Kolda and B. W. Bader, *Tensor decompositions and applications*, SIAM Review
  2009. [doi:10.1137/07070111X](https://doi.org/10.1137/07070111X)

## Next

- [Second-order training](second-order-training.md): curvature of a whole network as a
  structured operator.
- [Signals](signals.md): Fourier, Toeplitz and Hankel actions without dense matrices.
- [Planning and limits](../guide/planning-and-limits.md): what `Limits(max_dense_entries=...)`
  allows, and reading `stx.cost`.
