# Properties

Promises about an operator. A plan depends on the promises and not on the array values.
A `stx.positive_definite` promise lets a solve use a Cholesky factorization and makes
`stx.logdet` and `stx.sample` answerable. The planner takes a promise on trust, checks
it where the selected work already tests it, as a Cholesky factorization does, and
reports a promise found false as `VIOLATED`. Pass properties as trailing arguments of a
builder, as in `stx.dense(M, stx.positive_definite)`, or attach them to any expression
with `stx.assume`.

Guide → [Results and failures](../guide/results-and-failures.md) ·
[Contracts](../concepts/contracts.md)

::: structax.properties
    options:
      show_root_heading: false
      show_root_toc_entry: false
      heading_level: 3
      members: false

## Summary

| Property | Promise | Implies |
|---|---|---|
| [`hermitian`](#structax.hermitian) | $A^{\mathsf H} = A$ | `normal` |
| [`properties.skew_hermitian`](#structax.properties.skew_hermitian) | $A^{\mathsf H} = -A$ | `normal` |
| [`symmetric`](#structax.symmetric) | $A^{\mathsf T} = A$ | |
| [`properties.normal`](#structax.properties.normal) | $A^{\mathsf H} A = A A^{\mathsf H}$ | |
| [`invertible`](#structax.invertible) | $A$ is square and nonsingular | |
| [`properties.diagonally_dominant`](#structax.properties.diagonally_dominant) | $\lvert a_{ii} \rvert > \sum_{j \ne i} \lvert a_{ij} \rvert$ for every row | `invertible` |
| [`properties.positive_diagonal`](#structax.properties.positive_diagonal) | Every $a_{ii}$ is real and strictly positive | |
| [`properties.full_column_rank`](#structax.properties.full_column_rank), [`properties.full_row_rank`](#structax.properties.full_row_rank) | $\operatorname{rank} A$ equals the number of columns; of rows | |
| [`properties.isometric`](#structax.properties.isometric) | $A^{\mathsf H} A = I$ | `full_column_rank` |
| [`properties.unitary`](#structax.properties.unitary) | $A^{\mathsf H} A = A A^{\mathsf H} = I$ | `isometric`, `invertible`, `normal` |
| [`properties.symplectic`](#structax.properties.symplectic) | Real, even order, $A^{\mathsf T} J A = J$ | |
| [`positive_semidefinite`](#structax.positive_semidefinite) | Hermitian with $x^{\mathsf H} A x \ge 0$ | `hermitian`, `normal` |
| [`positive_definite`](#structax.positive_definite) | Hermitian with $x^{\mathsf H} A x > 0$ for $x \ne 0$ | `positive_semidefinite`, `invertible` |

`diagonally_dominant` together with `hermitian` and `positive_diagonal` implies
`positive_definite`. Dense, diagonal, banded and static sparse storage check the
diagonal promises in time proportional to the stored entries. Real scaling and
congruence preserve `skew_hermitian`, and the exponential and Cayley transform of a
skew-Hermitian operator are unitary. A promise belongs to the expression it is attached
to: `stx.assume(A + B, stx.positive_definite)` says nothing about `A` or `B`.

## Promising

::: structax.assume
    options:
      heading_level: 3
      show_root_full_path: false

::: structax.properties.Property
    options:
      heading_level: 3
      show_root_full_path: false

## The properties

::: structax.hermitian
    options:
      heading_level: 3
      show_root_full_path: false

::: structax.properties.skew_hermitian
    options:
      heading_level: 3
      show_root_full_path: false

::: structax.symmetric
    options:
      heading_level: 3
      show_root_full_path: false

::: structax.properties.normal
    options:
      heading_level: 3
      show_root_full_path: false

::: structax.invertible
    options:
      heading_level: 3
      show_root_full_path: false

::: structax.properties.diagonally_dominant
    options:
      heading_level: 3
      show_root_full_path: false

::: structax.properties.positive_diagonal
    options:
      heading_level: 3
      show_root_full_path: false

::: structax.properties.full_column_rank
    options:
      heading_level: 3
      show_root_full_path: false

::: structax.properties.full_row_rank
    options:
      heading_level: 3
      show_root_full_path: false

::: structax.properties.isometric
    options:
      heading_level: 3
      show_root_full_path: false

::: structax.properties.unitary
    options:
      heading_level: 3
      show_root_full_path: false

::: structax.properties.symplectic
    options:
      heading_level: 3
      show_root_full_path: false

::: structax.positive_semidefinite
    options:
      heading_level: 3
      show_root_full_path: false

::: structax.positive_definite
    options:
      heading_level: 3
      show_root_full_path: false
