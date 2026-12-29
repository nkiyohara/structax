# Structured families

Operators with factorizations of their own. Each builder returns an ordinary operator,
so every query and combinator applies, and the cost of a query follows from the
structure: a block-tridiagonal solve is $O(N b^3)$, a positive definite Toeplitz solve
$O(n \log^2 n)$ and a HODLR solve $O(n r^2 \log^2 n)$, against $O(n^3)$ for a dense
factorization.

Guide → [Operators and queries](../guide/operators-and-queries.md) ·
[State space and control](../guide/state-space-and-control.md)

## Summary

| Symbol | Structure |
|---|---|
| [`structures.block_banded`](#structax.structures.block_banded), [`structures.block_tridiagonal`](#structax.structures.block_tridiagonal) | Block diagonals at fixed offsets, with block Cholesky, block LU and cyclic reduction |
| [`structures.block_bidiagonal`](#structax.structures.block_bidiagonal) | Two block diagonals, from 3D arrays or from structured blocks |
| [`structures.bordered_block_banded`](#structax.structures.bordered_block_banded) | A square block-banded core with a dense border |
| [`structures.periodic_block_tridiagonal`](#structax.structures.periodic_block_tridiagonal) | Block tridiagonal with periodic corner blocks, as a low-rank update |
| [`structures.inverse_blocks`](#structax.structures.inverse_blocks) | A query for blocks of $A^{-1}$ inside the band, without the full inverse |
| [`CyclicReduction`](#structax.methods.CyclicReduction) | A block tridiagonal solve in logarithmic depth |
| [`structures.block_toeplitz`](#structax.structures.block_toeplitz), [`structures.block_circulant`](#structax.structures.block_circulant) | Toeplitz or circulant in blocks |
| [`structures.bttb`](#structax.structures.bttb), [`structures.bccb`](#structax.structures.bccb) | Multilevel Toeplitz; multilevel circulant, diagonalized by the multidimensional FFT |
| [`structures.cauchy_like`](#structax.structures.cauchy_like), [`structures.loewner`](#structax.structures.loewner) | $(U V^{\mathsf H})_{ij} / (\omega_i - \lambda_j)$, factored by pivoted GKO |
| [`structures.toeplitz_to_cauchy_like`](#structax.structures.toeplitz_to_cauchy_like) | $F T D_0^{-1} F^{\mathsf H}$, a Toeplitz matrix in Cauchy-like form |
| [`structures.hodlr`](#structax.structures.hodlr), [`structures.hss`](#structax.structures.hss) | Hierarchical low-rank off-diagonal blocks, with hierarchical Cholesky and ULV |
| [`structures.tiled_kernel`](#structax.structures.tiled_kernel) | $K_{ij} = k(x_i, y_j)$, evaluated tile by tile and not stored |
| [`structures.convolution`](#structax.structures.convolution) | Multidimensional convolution with a boundary rule |
| [`structures.tensor_train`](#structax.structures.tensor_train), [`structures.tensor_train_vector`](#structax.structures.tensor_train_vector) | A matrix product operator; a tensor-train vector |
| [`structures.tensor_train_add`](#structax.structures.tensor_train_add), [`structures.tensor_train_matmul`](#structax.structures.tensor_train_matmul) | Exact sum and product, adding or multiplying bond ranks |
| [`structures.tensor_train_round`](#structax.structures.tensor_train_round) | Explicit TT-SVD compression, not applied as an equality |
| [`semiseparable`](state_space.md#structax.structures.semiseparable), [`causal_state_space`](state_space.md#structax.structures.causal_state_space) | Semiseparable and causal state-space operators, with linear-time scans |
| [`static_sparse`](#structax.sparsity.static_sparse) | Coordinate sparse with a fixed pattern: sparse Cholesky, $LDL^{\mathsf H}$, sparse QR |
| [`analyze_sparse`](#structax.sparsity.analyze_sparse), [`analyze_sparse_qr`](#structax.sparsity.analyze_sparse_qr) | A fill-reducing ordering and factor pattern, computed once per pattern |
| [`sparse_factor_closure`](#structax.sparsity.sparse_factor_closure) | Immutable closure reusing one symbolic sparse analysis across changing values |
| [`selected_inverse_entries`](#structax.sparsity.selected_inverse_entries), [`sparse_inverse_block`](#structax.sparsity.sparse_inverse_block) | Entries of $A^{-1}$; a block of $B A^{-1} C^{\mathsf H}$, without the full inverse |
| [`update_sparse_cholesky`](#structax.sparsity.update_sparse_cholesky) | The sparse Cholesky factor of $P \pm U U^{\mathsf H}$ from that of $P$ |
| [`GraphProbing`](#structax.methods.GraphProbing), [`color_graph`](#structax.sparsity.color_graph), [`probe_sparse`](#structax.sparsity.probe_sparse) | Entries in a known pattern from one product per column color |

The semiseparable and causal state-space builders in `stx.structures` are documented on the
[state-space page](state_space.md). `stx.preconditioning.circulant_preconditioner` and the
randomized compressions `hodlr_compress` and `hss_compress` are on the
[methods page](methods.md).

::: structax.structures
    options:
      show_root_heading: false
      show_root_toc_entry: false
      heading_level: 3
      members: false

## Block-banded

::: structax.structures.block_banded
    options:
      heading_level: 3
      show_root_full_path: false

::: structax.structures.block_tridiagonal
    options:
      heading_level: 3
      show_root_full_path: false

::: structax.structures.block_bidiagonal
    options:
      heading_level: 3
      show_root_full_path: false

::: structax.structures.bordered_block_banded
    options:
      heading_level: 3
      show_root_full_path: false

::: structax.structures.periodic_block_tridiagonal
    options:
      heading_level: 3
      show_root_full_path: false

::: structax.structures.inverse_blocks
    options:
      heading_level: 3
      show_root_full_path: false

::: structax.methods.CyclicReduction
    options:
      heading_level: 3
      show_root_full_path: false

## Multilevel Toeplitz and circulant

::: structax.structures.block_toeplitz
    options:
      heading_level: 3
      show_root_full_path: false

::: structax.structures.block_circulant
    options:
      heading_level: 3
      show_root_full_path: false

::: structax.structures.bttb
    options:
      heading_level: 3
      show_root_full_path: false

::: structax.structures.bccb
    options:
      heading_level: 3
      show_root_full_path: false

## Displacement structure

::: structax.structures.cauchy_like
    options:
      heading_level: 3
      show_root_full_path: false

::: structax.structures.loewner
    options:
      heading_level: 3
      show_root_full_path: false

::: structax.structures.toeplitz_to_cauchy_like
    options:
      heading_level: 3
      show_root_full_path: false

## Hierarchical

::: structax.structures.hodlr
    options:
      heading_level: 3
      show_root_full_path: false

::: structax.structures.hss
    options:
      heading_level: 3
      show_root_full_path: false

## Tiled kernels and convolution

::: structax.structures.tiled_kernel
    options:
      heading_level: 3
      show_root_full_path: false

::: structax.structures.convolution
    options:
      heading_level: 3
      show_root_full_path: false

## Tensor trains

::: structax.structures.tensor_train
    options:
      heading_level: 3
      show_root_full_path: false

::: structax.structures.tensor_train_vector
    options:
      heading_level: 3
      show_root_full_path: false

::: structax.structures.tensor_train_add
    options:
      heading_level: 3
      show_root_full_path: false

::: structax.structures.tensor_train_matmul
    options:
      heading_level: 3
      show_root_full_path: false

::: structax.structures.tensor_train_round
    options:
      heading_level: 3
      show_root_full_path: false

## Static sparsity

::: structax.sparsity
    options:
      show_root_heading: false
      show_root_toc_entry: false
      heading_level: 3
      members: false

A static pattern is known when the operator is built, so the fill-reducing ordering and
the symbolic factorization are computed once and reused for every set of values.

::: structax.sparsity.static_sparse
    options:
      heading_level: 3
      show_root_full_path: false

::: structax.sparsity.SparseOrdering
    options:
      heading_level: 3
      show_root_full_path: false

::: structax.sparsity.analyze_sparse
    options:
      heading_level: 3
      show_root_full_path: false

::: structax.sparsity.analyze_sparse_qr
    options:
      heading_level: 3
      show_root_full_path: false

::: structax.sparsity.sparse_factor_closure
    options:
      heading_level: 3
      show_root_full_path: false

::: structax.sparsity.SparseFactorClosure
    options:
      heading_level: 3
      show_root_full_path: false

::: structax.sparsity.SparsePatternAssumptions
    options:
      heading_level: 3
      show_root_full_path: false

::: structax.sparsity.selected_inverse_entries
    options:
      heading_level: 3
      show_root_full_path: false

::: structax.sparsity.sparse_inverse_block
    options:
      heading_level: 3
      show_root_full_path: false

::: structax.sparsity.update_sparse_cholesky
    options:
      heading_level: 3
      show_root_full_path: false

::: structax.methods.GraphProbing
    options:
      heading_level: 3
      show_root_full_path: false

::: structax.sparsity.color_graph
    options:
      heading_level: 3
      show_root_full_path: false

::: structax.sparsity.probe_sparse
    options:
      heading_level: 3
      show_root_full_path: false
