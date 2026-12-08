# Structured layers and determinants in machine learning

Many models in machine learning are built from matrices with a known structure: a
low-rank adapter, a butterfly, a Hadamard transform, a bank of rotations, an identity
plus a low-rank update. Write the structure as an operator and Structax applies it,
factors it or takes its determinant without forming the dense matrix. This page covers
determinantal point processes, structured linear layers, the log determinants of
normalizing flows, and the Gram matrix of a Khatri–Rao product.

**You'll use:** `stx.low_rank`, `stx.kron`, `stx.direct_sum`, `stx.permutation`, `stx.select`
and `stx.hadamard` ([Operators and queries](../guide/operators-and-queries.md)); `stx.logdet`
and `stx.logabsdet`; `stx.cost` and `Limits`
([Planning and limits](../guide/planning-and-limits.md)).

## Determinantal point processes

An L-ensemble over $n$ items with kernel $L = UU^\top$ picks a subset $S$ with
probability and marginal inclusion probabilities

$$
\Pr(S) = \frac{\det L_S}{\det(I + L)}, \qquad
\Pr(i \in S) = 1 - \left[(I + L)^{-1}\right]_{ii}.
$$

Here the item features are a Kronecker product: $2000$ items, each a pair of one of 50
styles and one of 40 colors, with rank $6 \times 8 = 48$.

```python
import jax
import numpy as np

import structax as stx

jax.config.update("jax_enable_x64", True)
rng = np.random.default_rng(99)
a, b = rng.normal(size=(50, 6)) / 3, rng.normal(size=(40, 8)) / 3
U = stx.kron(stx.dense(a), stx.dense(b))
n, rank = U.shape
L = U @ U.H
normalizer = stx.assume(stx.identity(n) + L, stx.positive_definite)
subset = np.array([3, 141, 572, 1009, 1650])
select = stx.select(subset, n)
L_S = stx.assume(select @ L @ select.H, stx.positive_definite)

queries = stx.logdet(normalizer), stx.logdet(L_S), stx.diagonal(stx.inv(normalizer))
limits = stx.Limits(form=rank**2)  # room for the 48 × 48 core, nothing larger
log_z, log_det_s, inverse_diagonal = (r.unwrap() for r in stx.compute(queries, limits=limits))
log_probability, inclusion = log_det_s - log_z, 1 - inverse_diagonal
print(stx.cost(queries, limits=limits))
```

```text
stage | flops | stored entries | depth
factor | 470741 | 50168 | 43
logdet(K[0]) | 254 | 213 | 22
logdet(K[1]) | 31 | 29 | 13
diagonal(inv(K[0])) | 77871541 | 24027 | 36
checks | 6025 | 4028 | 28
```

**What Structax did.** In the cost table, `K[0]` is $I + L$ and `K[1]` is $L_S$. By the
matrix determinant lemma, $\det(I_n + UU^\top) = \det(I_{48} + U^\top U)$, and
$U^\top U$ is itself a Kronecker product of two small Gram matrices. One $48 \times 48$
Cholesky factor serves the normalizer and, through Woodbury, the inverse diagonal, which
is read column by column without storing $(I + L)^{-1}$. $L_S$ is the $5 \times 5$ Gram
matrix of five rows of $U$.

??? success "Checked against a dense computation"

    At $n = 2000$ the dense kernel is still cheap.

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

## Structured linear layers

Four layers of width $d = 1024$, applied to a batch of 64 inputs:

- **LoRA** adds a rank-8 update to a frozen weight: $W_0 + BA$.
- **Monarch** is $P^\top L P R$, with $L$ and $R$ block diagonal with 32 blocks of
  $32 \times 32$, and $P$ the permutation that transposes a $32 \times 32$ grid.
- **Walsh–Hadamard** is the Kronecker product of ten normalized $2 \times 2$ Hadamard
  matrices.
- **RoPE** rotates each pair of coordinates by its own angle: 512 blocks of $2 \times 2$.

```python
import jax
import numpy as np

import structax as stx

jax.config.update("jax_enable_x64", True)
rng = np.random.default_rng(16)
d, batch, r, k = 1024, 64, 8, 32
X = rng.normal(size=(d, batch))

w0, B, A = rng.normal(size=(d, d)), rng.normal(size=(d, r)), rng.normal(size=(r, d))
lora = stx.dense(w0) + stx.low_rank(B, A.T)

left, right = rng.normal(size=(2, k, k, k))
P = stx.permutation(np.arange(d).reshape(k, k).T.ravel())
monarch = P.H @ stx.direct_sum(stx.dense, left) @ P @ stx.direct_sum(stx.dense, right)

h2 = stx.dense(np.array([[1.0, 1.0], [1.0, -1.0]]) / np.sqrt(2))
walsh = stx.kron(*[h2] * 10)

angles = rng.uniform(0, 2 * np.pi, d // 2)
cos, sin = np.cos(angles), np.sin(angles)
rope = stx.direct_sum(
    stx.dense, np.stack([np.stack([cos, -sin], -1), np.stack([sin, cos], -1)], -2)
)

layers = {"LoRA": lora, "Monarch": monarch, "Walsh–Hadamard": walsh, "RoPE": rope}
limits = stx.Limits(form=0)
outputs = {name: stx.compute(op @ X, limits=limits).unwrap() for name, op in layers.items()}
for name, op in layers.items():
    cost = stx.cost(op @ X, limits=limits)
    print(f"{name}: {sum(q.flops.value for q in cost.queries.values()):.2e} flops")
print(f"dense: {d * d * batch:.2e} flops")
```

```text
LoRA: 6.84e+07 flops
Monarch: 4.20e+06 flops
Walsh–Hadamard: 1.31e+06 flops
RoPE: 1.32e+05 flops
dense: 6.71e+07 flops
```

**What Structax did.** Each layer is applied factor by factor: LoRA as $W_0X + B(AX)$,
Monarch as two batched block products and two index shuffles, Walsh–Hadamard as one
$2 \times 2$ factor per axis of a $2^{10}$ tensor, and RoPE as 512 independent rotations.
`Limits(form=0)` guarantees that no layer was formed as a $1024 \times 1024$ matrix.
LoRA costs about as much as its frozen dense weight; its saving is in the $2dr$ trainable
entries, and it never adds $BA$ into $W_0$. The other three use about 16 to 510 times
fewer query flops than a dense layer of the same width. These counts exclude the
output validation charged to `checks`.

??? success "Checked against dense matrices"

    At $d = 1024$ the dense matrices are cheap to build.

    ```python
    from scipy.linalg import block_diag, hadamard

    perm = np.eye(d)[np.arange(d).reshape(k, k).T.ravel()]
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

A normalizing flow needs $\log\lvert\det \partial f / \partial x\rvert$ for each layer.

- A **planar** flow $f(x) = x + u \tanh(w^\top x + b)$ has Jacobian
  $I + h' u w^\top$, a rank-one update.
- A **Sylvester** flow $f(x) = x + Q_1 R_1 \tanh(R_2 Q_1^\top x + c)$ has Jacobian
  $I + Q_1 R_1 \operatorname{diag}(h') R_2 Q_1^\top$, a rank-$M$ update.
- An invertible **$1 \times 1$ convolution** applies the same channel-mixing matrix $W$
  at every pixel: its Jacobian is $I_p \otimes W$ in pixel-major order.

Here $x$ has $d = 4096$ coordinates, the Sylvester rank is $M = 16$, and the convolution
runs over a $64 \times 64$ image with 3 channels.

```python
import jax
import jax.numpy as jnp
import numpy as np

import structax as stx

jax.config.update("jax_enable_x64", True)
rng = np.random.default_rng(7)
d, M = 4096, 16
x = jnp.asarray(rng.normal(size=d))
I = stx.identity(d)

u, w, bias = rng.normal(size=d) / 64, rng.normal(size=d) / 64, 0.2
slope = 1 - jnp.tanh(w @ x + bias) ** 2
planar = I + stx.low_rank(u[:, None], (slope * w)[:, None])

Q1 = np.linalg.qr(rng.normal(size=(d, M)))[0]
R1, R2 = np.triu(rng.normal(size=(2, M, M)) / 8)
c = rng.normal(size=M)
slopes = 1 - jnp.tanh(R2 @ Q1.T @ x + c) ** 2
sylvester = I + stx.dense(Q1 @ R1) @ stx.diag(slopes) @ stx.dense(R2 @ Q1.T)

pixels, W = 64 * 64, rng.normal(size=(3, 3))
conv = stx.kron(stx.identity(pixels), stx.dense(W))

queries = tuple(stx.logabsdet(J) for J in (planar, sylvester, conv))
log_dets = [result.unwrap() for result in stx.compute(queries, limits=stx.Limits(form=M * M))]
print(stx.explain(queries[1], limits=stx.Limits(form=M * M), brief=True))
```

```text
logabsdet(K)
  logabsdet_from_slogdet  (K)
    determinant_lemma  (K)  [update K.terms[1]]
      slogdet_leaf  (K.terms[0])
      through_a_form  (within K)
        lu  (within K)
          form_matrix  (within K)
            apply_sum  (within K)
              apply_leaf  (within K)
              apply_product  (within K)
                apply_leaf  (K.terms[1].factors[1])
                apply_leaf  (K.terms[1].factors[0])
                apply_leaf  (K.terms[1].factors[2])
        slogdet_product  (within K)
          slogdet_leaf  (within K)
          slogdet_leaf  (within K)
          slogdet_leaf  (within K)
```

**What Structax did.** The matrix determinant lemma reduced the planar Jacobian to a
scalar and the Sylvester Jacobian to an $M \times M$ determinant;
`Limits(form=M * M)` allowed nothing larger to be formed. The convolution's
log determinant is $p \log\lvert\det W\rvert$ from a single $3 \times 3$ factor, though
its Jacobian has $12{,}288$ rows.

??? success "The same by hand, with the formulas from the papers"

    $\log\lvert 1 + h' w^\top u\rvert$ for the planar flow,
    $\log\lvert\det(I_M + \operatorname{diag}(h') R_2 R_1)\rvert$ for the Sylvester flow, and
    $p \log\lvert\det W\rvert$ for the convolution.

    ```python
    expected = (
        np.log(abs(1 + slope * w @ u)),
        np.linalg.slogdet(np.eye(M) + np.diag(slopes) @ R2 @ R1)[1],
        pixels * np.linalg.slogdet(W)[1],
    )
    np.testing.assert_allclose(log_dets, expected, rtol=1e-12)
    ```

## The Gram matrix of a Khatri–Rao product

The Khatri–Rao product $Z = A \odot B$ of $A$ ($I \times R$) and $B$ ($J \times R$) is
the column-wise Kronecker product, $z_r = a_r \otimes b_r$; it appears in every
alternating least-squares step of a CP tensor decomposition. Its Gram matrix is
$Z^\mathsf{H} Z = (A^\mathsf{H} A) \ast (B^\mathsf{H} B)$, an entrywise product of two
small Gram matrices. Selecting columns $r(R + 1)$ of $A \otimes B$ gives $Z$.

```python
import jax
import numpy as np

import structax as stx

jax.config.update("jax_enable_x64", True)
rng = np.random.default_rng(14)
I_, J_, R = 300, 200, 16
a = rng.normal(size=(I_, R)) + 1j * rng.normal(size=(I_, R))
b = rng.normal(size=(J_, R)) + 1j * rng.normal(size=(J_, R))
A, B = stx.dense(a), stx.dense(b)
Z = stx.kron(A, B) @ stx.select((R + 1) * np.arange(R), R * R).H
print(Z.shape)

identity = np.eye(R)
for gram in (Z.H @ Z, stx.hadamard(A.H @ A, B.H @ B)):
    query = gram @ identity
    gram_matrix = stx.compute(query, limits=stx.Limits(form=R * R)).unwrap()
    print(stx.cost(query, limits=stx.Limits(form=R * R)))
```

```text
(60000, 16)
stage | flops | stored entries | depth
factor | 0 | 0 | 0
apply(K, y) | 269618 | 9147 | 27
checks | 864 | 626 | 9
stage | flops | stored entries | depth
factor | 264256 | 17025 | 8
apply(K, y) | 4112 | 288 | 3
checks | 848 | 610 | 8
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
- [Planning and limits](../guide/planning-and-limits.md): what `Limits(form=...)`
  allows, and reading `stx.cost`.
