# Properties

Promises about an operator. A plan depends on the promises, never on array values: the
planner takes a property on trust, checks it where its own work makes that free, and
reports a false one as `VIOLATED`. Pass properties as trailing arguments of a builder,
as in `stx.dense(M, stx.positive_definite)`, or add them to any expression with
`stx.assume`.

Guide → [Results and failures: promises](../guide/results-and-failures.md#promises) ·
[Contracts](../concepts/contracts.md)

## Summary

| Property | Promise | Implies |
|---|---|---|
| [`hermitian`](#structax.properties.hermitian) | $A^{\mathsf H} = A$ | `normal` |
| [`skew_hermitian`](#structax.properties.skew_hermitian) | $A^{\mathsf H} = -A$ | `normal` |
| [`symmetric`](#structax.properties.symmetric) | $A^{\mathsf T} = A$ | |
| [`normal`](#structax.properties.normal) | $A^{\mathsf H} A = A A^{\mathsf H}$ | |
| [`invertible`](#structax.properties.invertible) | $A$ is square and nonsingular | |
| [`diagonally_dominant`](#structax.properties.diagonally_dominant) | $\lvert a_{ii} \rvert > \sum_{j \ne i} \lvert a_{ij} \rvert$ for every row | `invertible` |
| [`positive_diagonal`](#structax.properties.positive_diagonal) | Every $a_{ii}$ is real and strictly positive | |
| [`full_column_rank`](#structax.properties.full_column_rank), [`full_row_rank`](#structax.properties.full_row_rank) | $\operatorname{rank} A$ equals the number of columns; of rows | |
| [`isometry`](#structax.properties.isometry) | $A^{\mathsf H} A = I$ | `full_column_rank` |
| [`unitary`](#structax.properties.unitary) | $A^{\mathsf H} A = A A^{\mathsf H} = I$ | `isometry`, `invertible`, `normal` |
| [`symplectic`](#structax.properties.symplectic) | Real, even order, $A^{\mathsf T} J A = J$ | |
| [`positive_semidefinite`](#structax.properties.positive_semidefinite) | Hermitian with $x^{\mathsf H} A x \ge 0$ | `hermitian`, `normal` |
| [`positive_definite`](#structax.properties.positive_definite) | Hermitian with $x^{\mathsf H} A x > 0$ for $x \ne 0$ | `positive_semidefinite`, `invertible` |

`diagonally_dominant` together with `hermitian` and `positive_diagonal` implies
`positive_definite`. Dense, diagonal, banded and static sparse storage check the
diagonal promises in time proportional to the stored entries. Real scaling and
congruence preserve `skew_hermitian`, and the exponential and Cayley transform of a
skew-Hermitian operator are unitary. A promise belongs to the expression it is attached
to: `stx.assume(A + B, stx.positive_definite)` says nothing about `A` or `B`.

## Promising

::: structax.properties
    options:
      show_root_heading: false
      show_root_toc_entry: false
      heading_level: 3
      members: [assume, Property]

## The properties

::: structax.properties
    options:
      show_root_heading: false
      show_root_toc_entry: false
      heading_level: 3
      members: [hermitian, skew_hermitian, symmetric, normal, invertible, diagonally_dominant, positive_diagonal, full_column_rank, full_row_rank, isometry, unitary, symplectic, positive_semidefinite, positive_definite]
