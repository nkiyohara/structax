"""Properties: what you promise about an operator, and what follows from structure.

A property is a mathematical fact about the linear map, such as being Hermitian. It is
not a storage format: being diagonal or triangular is said by the kind of operator.

Planning uses properties in two ways. A declared property is a promise, taken as true
and verified only where the plan's own work makes that free. An inferred property
follows from declared ones by the `fact` rules, for example that the Kronecker product
of positive definite maps is positive definite.
"""

from collections.abc import Iterable
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, TypeVar

if TYPE_CHECKING:
    from .operators import Operator


@dataclass(frozen=True)
class Property:
    """A named fact about a linear map, with the properties it implies."""

    name: str
    implies: tuple["Property", ...] = ()

    def __repr__(self) -> str:
        return self.name


positive_diagonal = Property("positive_diagonal")
"""Every diagonal entry is real and strictly positive."""

normal = Property("normal")
"""Aᴴ A = A Aᴴ, so A is unitarily diagonalizable."""

hermitian = Property("hermitian", (normal,))
"""Aᴴ = A. Implies `normal`."""

skew_hermitian = Property("skew_hermitian", (normal,))
"""Aᴴ = −A. Implies `normal`; the exponential and the Cayley transform are unitary."""

symmetric = Property("symmetric")
"""Aᵀ = A, without conjugation. A real symmetric matrix is also Hermitian."""

invertible = Property("invertible")
"""A is square and nonsingular."""

symplectic = Property("symplectic")
"""A is real of even order with Aᵀ J A = J for the standard symplectic form J."""

diagonally_dominant = Property("diagonally_dominant", (invertible,))
"""|aᵢᵢ| > Σⱼ≠ᵢ |aᵢⱼ| in every row. Implies `invertible`; with `hermitian` and
`positive_diagonal` it implies `positive_definite`."""

full_column_rank = Property("full_column_rank")
"""The rank equals the number of columns."""

full_row_rank = Property("full_row_rank")
"""The rank equals the number of rows."""

isometric = Property("isometric", (full_column_rank,))
"""Aᴴ A = I: the columns are orthonormal. Implies `full_column_rank`."""

unitary = Property("unitary", (isometric, invertible, normal))
"""Aᴴ A = A Aᴴ = I. Implies `isometric`, `invertible` and `normal`."""

positive_semidefinite = Property("positive_semidefinite", (hermitian, normal))
"""Hermitian with xᴴ A x ≥ 0 for every x. Implies `hermitian`."""

positive_definite = Property("positive_definite", (positive_semidefinite, invertible))
"""Hermitian with xᴴ A x > 0 for every x ≠ 0. Implies `positive_semidefinite` and
`invertible`; unlocks Cholesky factorizations, `logdet` and `sample`."""


class OperatorValue:
    """Nominal root for validating operands before expression constructors load."""

    __slots__ = ()


def validate_builder(properties, **data):
    """Promises belong only in the variadic property slots."""
    if any(not isinstance(prop, Property) for prop in properties):
        raise TypeError("Expected a Property. Pass optional data by keyword")
    for name, value in data.items():
        if isinstance(value, Property):
            raise TypeError(f"{name} expects data, got a Property")


def require_operator(name: str, x: object) -> None:
    """Reject nonoperators before inspecting an operator's shape or properties."""
    if not isinstance(x, OperatorValue):
        raise TypeError(
            f"{name} expects a Structax operator, got {type(x).__name__}. "
            "Wrap arrays with stx.dense(...)."
        )


_Operator = TypeVar("_Operator", bound="Operator")


def assume(a: _Operator, *properties: Property) -> _Operator:
    """`a` with the promise that it has `properties`.

    The promise belongs to this expression, not to its parts: `assume(A + B,
    positive_definite)` says nothing about A or B. Promises contradicted by the
    dimensions are rejected at construction.
    """
    require_operator("assume", a)
    if not all(isinstance(p, Property) for p in properties):
        raise TypeError("assume expects properties")
    if properties and (reason := shape_conflict(a.shape, properties)):
        raise ValueError(reason)
    if symplectic in implied(properties) and (
        a.dtype == "complex" or getattr(a.dtype, "kind", None) == "c"
    ):
        raise ValueError("symplectic requires a real operator")
    from .backends import static_union

    return replace(a, properties=static_union(a.properties, properties))


def shape_conflict(shape, properties):
    """Explain a promise contradicted by the dimensions alone, if there is one."""
    rows, cols = map(int, shape)
    required = implied(properties)
    if symplectic in required and (rows != cols or rows % 2):
        return f"symplectic requires an even square operator, got {(rows, cols)}"
    if rows == cols:
        return None
    if required.intersection((normal, symmetric, invertible, positive_diagonal)):
        names = ", ".join(sorted(p.name for p in properties))
        return f"{names} requires a square operator, got {(rows, cols)}"
    if full_column_rank in required and rows < cols:
        return f"full column rank requires at least {cols} rows, got {rows}"
    if full_row_rank in required and cols < rows:
        return f"full row rank requires at least {rows} columns, got {cols}"
    return None


def implied(properties: Iterable[Property]) -> frozenset[Property]:
    """The given properties and every property they imply."""
    found = set(properties)
    pending = list(found)
    while pending:
        for consequence in pending.pop().implies:
            if consequence not in found:
                found.add(consequence)
                pending.append(consequence)
        if (
            positive_semidefinite in found
            and invertible in found
            and positive_definite not in found
        ):
            found.add(positive_definite)
            pending.append(positive_definite)
    return frozenset(found)


__all__ = [
    "Property",
    "positive_diagonal",
    "diagonally_dominant",
    "full_column_rank",
    "full_row_rank",
    "unitary",
    "isometric",
    "normal",
    "skew_hermitian",
    "symplectic",
]
