# Structured families

Operators with factorizations of their own. Each builder returns an ordinary operator,
so every query and combinator applies, and each query costs what the structure allows:
a block-tridiagonal solve is $O(N b^3)$, a positive definite Toeplitz solve
$O(n \log^2 n)$, a HODLR solve $O(n r^2 \log^2 n)$, never the $n^3$ of the dense
matrix.

Guide → [Operators and queries](../guide/operators-and-queries.md) ·
[State space and control](../guide/state-space-and-control.md)

## Summary

| Symbol | Structure |
|---|---|
| [`block_banded`](#structax.structures.block_bands.operators.block_banded), [`block_tridiagonal`](#structax.structures.block_bands.operators.block_tridiagonal) | Block diagonals at fixed offsets, with block Cholesky, block LU and cyclic reduction |
| [`block_bidiagonal`](#structax.structures.block_bands.operators.block_bidiagonal) | Two block diagonals, from 3D arrays or from structured blocks |
| [`bordered_block_banded`](#structax.structures.block_bands.operators.bordered_block_banded) | A square block-banded core with a dense border |
| [`periodic_block_tridiagonal`](#structax.structures.block_bands.operators.periodic_block_tridiagonal) | Block tridiagonal with periodic corner blocks, as a low-rank update |
| [`inverse_blocks`](#structax.structures.block_bands.operators.inverse_blocks) | A query for blocks of $A^{-1}$ inside the band, without the full inverse |
| [`CyclicReduction`](#structax.methods.CyclicReduction) | A block tridiagonal solve in logarithmic depth |
| [`block_toeplitz`](#structax.structures.toeplitz.operators.block_toeplitz), [`block_circulant`](#structax.structures.toeplitz.operators.block_circulant) | Toeplitz or circulant in blocks |
| [`bttb`](#structax.structures.toeplitz.operators.bttb), [`bccb`](#structax.structures.toeplitz.operators.bccb) | Multilevel Toeplitz; multilevel circulant, diagonalized by the multidimensional FFT |
| [`cauchy_like`](#structax.structures.displacement.operators.cauchy_like), [`loewner`](#structax.structures.displacement.operators.loewner) | $(U V^{\mathsf H})_{ij} / (\omega_i - \lambda_j)$, factored by pivoted GKO |
| [`toeplitz_to_cauchy_like`](#structax.structures.displacement.algorithms.toeplitz_to_cauchy_like) | $F T D_0^{-1} F^{\mathsf H}$, a Toeplitz matrix in Cauchy-like form |
| [`hodlr`](#structax.structures.hierarchical.operators.hodlr), [`hss`](#structax.structures.hierarchical.operators.hss) | Hierarchical low-rank off-diagonal blocks, with hierarchical Cholesky and ULV |
| [`tiled_kernel`](#structax.structures.tiled.tiled_kernel) | $K_{ij} = k(x_i, y_j)$, evaluated tile by tile and never stored |
| [`convolution`](#structax.structures.tiled.convolution) | Multidimensional convolution with a boundary rule |
| [`tensor_train`](#structax.structures.tensor_trains.tensor_train), [`tensor_train_vector`](#structax.structures.tensor_trains.tensor_train_vector) | A matrix product operator; a tensor-train vector |
| [`tensor_train_add`](#structax.structures.tensor_trains.tensor_train_add), [`tensor_train_matmul`](#structax.structures.tensor_trains.tensor_train_matmul) | Exact sum and product, adding or multiplying bond ranks |
| [`tensor_train_round`](#structax.structures.tensor_trains.tensor_train_round) | Explicit TT-SVD compression, never applied as an equality |
| [`semiseparable`](state_space.md#structax.state_space.semiseparable), [`causal_state_space`](state_space.md#structax.state_space.causal_state_space) | Semiseparable and causal state-space operators, with linear-time scans |
| [`static_sparse`](#structax.sparsity.static_sparse) | Coordinate sparse with a fixed pattern: sparse Cholesky, $LDL^{\mathsf H}$, sparse QR |
| [`analyze_sparse`](#structax.sparsity.analyze_sparse), [`analyze_sparse_qr`](#structax.sparsity.analyze_sparse_qr) | A fill-reducing ordering and factor pattern, computed once per pattern |
| [`selected_inverse_entries`](#structax.sparsity.selected_inverse_entries), [`sparse_inverse_block`](#structax.sparsity.sparse_inverse_block) | Entries of $A^{-1}$; a block of $B A^{-1} C^{\mathsf H}$, without the full inverse |
| [`update_sparse_cholesky`](#structax.sparsity.update_sparse_cholesky) | The sparse Cholesky factor of $P \pm U U^{\mathsf H}$ from that of $P$ |
| [`GraphProbing`](#structax.sparsity.GraphProbing), [`color_graph`](#structax.sparsity.color_graph), [`probe_sparse`](#structax.sparsity.probe_sparse) | Entries in a known pattern from one product per column color |

The semiseparable and causal state-space builders, which `stx.structures` and
`stx.state_space` both export, are documented on the
[state-space page](state_space.md). `stx.preconditioning.bccb_preconditioner` and the
randomized compressions `hodlr_compress` and `hss_compress` are on the
[methods page](methods.md).

::: structax.structures
    options:
      show_root_heading: false
      show_root_toc_entry: false
      heading_level: 3
      members: false

## Block-banded

::: structax.structures.block_bands.operators.block_banded
    options:
      heading_level: 3
      show_root_full_path: false

::: structax.structures.block_bands.operators.block_tridiagonal
    options:
      heading_level: 3
      show_root_full_path: false

::: structax.structures.block_bands.operators.block_bidiagonal
    options:
      heading_level: 3
      show_root_full_path: false

::: structax.structures.block_bands.operators.bordered_block_banded
    options:
      heading_level: 3
      show_root_full_path: false

::: structax.structures.block_bands.operators.periodic_block_tridiagonal
    options:
      heading_level: 3
      show_root_full_path: false

::: structax.structures.block_bands.operators.inverse_blocks
    options:
      heading_level: 3
      show_root_full_path: false

::: structax.methods.CyclicReduction
    options:
      heading_level: 3
      show_root_full_path: false

## Multilevel Toeplitz and circulant

::: structax.structures.toeplitz.operators.block_toeplitz
    options:
      heading_level: 3
      show_root_full_path: false

::: structax.structures.toeplitz.operators.block_circulant
    options:
      heading_level: 3
      show_root_full_path: false

::: structax.structures.toeplitz.operators.bttb
    options:
      heading_level: 3
      show_root_full_path: false

::: structax.structures.toeplitz.operators.bccb
    options:
      heading_level: 3
      show_root_full_path: false

## Displacement structure

::: structax.structures.displacement.operators.cauchy_like
    options:
      heading_level: 3
      show_root_full_path: false

::: structax.structures.displacement.operators.loewner
    options:
      heading_level: 3
      show_root_full_path: false

::: structax.structures.displacement.algorithms.toeplitz_to_cauchy_like
    options:
      heading_level: 3
      show_root_full_path: false

## Hierarchical

::: structax.structures.hierarchical.operators.hodlr
    options:
      heading_level: 3
      show_root_full_path: false

::: structax.structures.hierarchical.operators.hss
    options:
      heading_level: 3
      show_root_full_path: false

## Tiled kernels and convolution

::: structax.structures.tiled.tiled_kernel
    options:
      heading_level: 3
      show_root_full_path: false

::: structax.structures.tiled.convolution
    options:
      heading_level: 3
      show_root_full_path: false

## Tensor trains

::: structax.structures.tensor_trains.tensor_train
    options:
      heading_level: 3
      show_root_full_path: false

::: structax.structures.tensor_trains.tensor_train_vector
    options:
      heading_level: 3
      show_root_full_path: false

::: structax.structures.tensor_trains.tensor_train_add
    options:
      heading_level: 3
      show_root_full_path: false

::: structax.structures.tensor_trains.tensor_train_matmul
    options:
      heading_level: 3
      show_root_full_path: false

::: structax.structures.tensor_trains.tensor_train_round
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

::: structax.sparsity.GraphProbing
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
