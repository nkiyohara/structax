"""Proofs common to every representation of a linear map."""

from dataclasses import dataclass, replace
from math import prod

from .. import properties as props
from ..properties import Property, implied


def _tight(a, b):
    return b if a is None else a if b is None else min(a, b)


@dataclass(frozen=True)
class EClassFacts:
    properties: frozenset[Property] = frozenset()
    zero: bool = False
    identity: bool = False
    diagonal_axes: frozenset[int] = frozenset()
    triangular_axis: tuple[int, str] | None = None
    bandwidth: tuple[int, int] | None = None
    rank_bound: int | None = None

    def __post_init__(self):
        object.__setattr__(self, "diagonal_axes", frozenset(self.diagonal_axes))
        if self.rank_bound is not None and self.rank_bound < 0:
            raise ValueError("rank bounds must be nonnegative")
        if self.bandwidth is not None and (len(self.bandwidth) != 2 or min(self.bandwidth) < 0):
            raise ValueError("bandwidth needs nonnegative lower and upper bounds")
        properties = self.properties
        if self.identity:
            properties = properties | {props.unitary, props.positive_definite, props.symmetric}
        object.__setattr__(self, "properties", implied(properties))
        if self.zero:
            object.__setattr__(self, "rank_bound", 0)

    @property
    def symmetric(self):
        return props.symmetric in self.properties

    @property
    def hermitian(self):
        return props.hermitian in self.properties

    @property
    def unitary(self):
        return props.unitary in self.properties

    @property
    def isometry(self):
        return props.isometry in self.properties

    @property
    def invertible(self):
        return props.invertible in self.properties

    @property
    def positive_definite(self):
        return props.positive_definite in self.properties

    @property
    def positive_semidefinite(self):
        return props.positive_semidefinite in self.properties


def merge_facts(a: EClassFacts, b: EClassFacts) -> EClassFacts:
    """Join proofs and intersect upper bounds componentwise.

    The single triangular witness keeps the lexicographically first proof.
    """
    triangles = sorted(t for t in (a.triangular_axis, b.triangular_axis) if t is not None)
    diagonal = a.diagonal_axes | b.diagonal_axes
    bands = [v for v in (a.bandwidth, b.bandwidth) if v is not None]
    return EClassFacts(
        properties=implied(a.properties | b.properties),
        zero=a.zero or b.zero,
        identity=a.identity or b.identity,
        diagonal_axes=diagonal,
        triangular_axis=triangles[0] if triangles else None,
        bandwidth=tuple(map(min, zip(*bands))) if bands else None,
        rank_bound=_tight(a.rank_bound, b.rank_bound),
    )


def leaf_facts(signature, kind, meta):
    attrs = dict(meta)
    facts = {k: attrs[k] for k in EClassFacts.__dataclass_fields__ if k in attrs}
    if kind in ("identity", "zero"):
        facts[kind] = True
    if kind == "banded" and "lower" in attrs and "upper" in attrs:
        facts["bandwidth"] = (attrs["lower"], attrs["upper"])
    if kind == "triangular" and "lower" in attrs:
        facts["triangular_axis"] = (0, "lower" if attrs["lower"] else "upper")
    if kind == "orthonormal":
        properties = set(facts.get("properties", ()))
        if signature.outputs.size >= signature.inputs.size:
            properties.add(props.isometry)
        if signature.outputs.size == signature.inputs.size:
            properties.add(props.unitary)
        facts["properties"] = frozenset(properties)
    if kind in ("diagonal", "identity", "zero") and signature.outputs == signature.inputs:
        facts.update(diagonal_axes=frozenset(range(len(signature.outputs))), bandwidth=(0, 0))
    return EClassFacts(**facts)


def sum_facts(terms):
    if not terms:
        return EClassFacts(zero=True)
    weights, parts = zip(*terms, strict=True)
    real = all(complex(w).imag == 0 for w in weights)
    positive = real and all(complex(w).real > 0 for w in weights)
    ranks = [f.rank_bound for f in parts]
    bands = [f.bandwidth for f in parts]
    return EClassFacts(
        properties=frozenset(
            ({props.symmetric} if all(f.symmetric for f in parts) else set())
            | ({props.hermitian} if real and all(f.hermitian for f in parts) else set())
            | (
                {props.positive_semidefinite}
                if positive and all(f.positive_semidefinite for f in parts)
                else set()
            )
            | (
                {props.positive_definite}
                if positive
                and all(f.positive_semidefinite for f in parts)
                and any(f.positive_definite for f in parts)
                else set()
            )
        ),
        zero=all(f.zero for f in parts),
        diagonal_axes=frozenset.intersection(*(f.diagonal_axes for f in parts)),
        triangular_axis=parts[0].triangular_axis
        if all(f.triangular_axis == parts[0].triangular_axis for f in parts)
        else None,
        bandwidth=tuple(map(max, zip(*bands))) if None not in bands else None,
        rank_bound=sum(ranks) if None not in ranks else None,
    )


def block_facts(parts, *, tensor=False):
    if not parts:
        return EClassFacts()
    ranks = [f.rank_bound for f in parts]
    # Strict diagonal dominance does not generally survive a Kronecker product.
    common = frozenset.intersection(*(f.properties for f in parts))
    common -= {props.symplectic}  # The canonical symplectic form depends on axis ordering.
    if tensor:
        common -= {props.diagonally_dominant, props.skew_hermitian}
    return EClassFacts(
        properties=common,
        identity=all(f.identity for f in parts),
        zero=(any if tensor else all)(f.zero for f in parts),
        rank_bound=(prod(ranks) if tensor else sum(ranks)) if None not in ranks else None,
    )


def inverse_facts(f):
    # An inverse expression is defined on the nonsingular domain.
    return replace(
        f,
        zero=False,
        properties=(
            f.properties
            & {
                props.hermitian,
                props.symmetric,
                props.unitary,
                props.positive_definite,
                props.positive_semidefinite,
                props.normal,
                props.skew_hermitian,
                props.symplectic,
            }
        )
        | {props.invertible},
        rank_bound=None,
        bandwidth=(0, 0) if f.bandwidth == (0, 0) else None,
    )


def function_facts(name, f):
    pd = (name == "exp" and f.hermitian) or (name == "sqrt" and f.positive_definite)
    return EClassFacts(
        properties=frozenset(
            (
                {props.hermitian}
                if pd or (name in ("sqrt", "log") and f.positive_definite)
                else set()
            )
            | ({props.positive_definite} if pd else set())
            | ({props.invertible} if name == "exp" or (name == "sqrt" and f.invertible) else set())
            | (
                {props.positive_semidefinite}
                if name == "sqrt" and f.positive_semidefinite
                else set()
            )
        ),
        diagonal_axes=f.diagonal_axes,
    )
