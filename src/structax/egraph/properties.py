"""Proofs common to every representation of a linear map."""

from dataclasses import dataclass, replace
from math import prod


def _tight(a, b):
    return b if a is None else a if b is None else min(a, b)


@dataclass(frozen=True)
class ClassFacts:
    hermitian: bool = False
    symmetric: bool = False
    positive_definite: bool = False
    positive_semidefinite: bool = False
    unitary: bool = False
    isometry: bool = False
    invertible: bool = False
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
        implications = {
            "positive_definite": self.identity,
            "positive_semidefinite": self.positive_definite or self.identity,
            "hermitian": self.positive_semidefinite or self.positive_definite or self.identity,
            "symmetric": self.identity,
            "unitary": self.identity,
            "isometry": self.unitary or self.identity,
            "invertible": self.positive_definite or self.unitary or self.identity,
        }
        for flag, implied in implications.items():
            if implied:
                object.__setattr__(self, flag, True)
        if self.zero:
            object.__setattr__(self, "rank_bound", 0)

    def merge(self, other):
        return merge(self, other)


FLAGS = (
    "hermitian",
    "symmetric",
    "positive_definite",
    "positive_semidefinite",
    "unitary",
    "isometry",
    "invertible",
    "zero",
    "identity",
)


def merge(a: ClassFacts, b: ClassFacts) -> ClassFacts:
    """Join proofs and intersect upper bounds componentwise.

    The single triangular witness keeps the lexicographically first proof.
    """
    triangles = sorted(t for t in (a.triangular_axis, b.triangular_axis) if t is not None)
    diagonal = a.diagonal_axes | b.diagonal_axes
    bands = [v for v in (a.bandwidth, b.bandwidth) if v is not None]
    return ClassFacts(
        **{k: getattr(a, k) or getattr(b, k) for k in FLAGS},
        diagonal_axes=diagonal,
        triangular_axis=triangles[0] if triangles else None,
        bandwidth=tuple(map(min, zip(*bands))) if bands else None,
        rank_bound=_tight(a.rank_bound, b.rank_bound),
    )


def atom_facts(signature, kind, meta):
    attrs = dict(meta)
    facts = {k: attrs[k] for k in ClassFacts.__dataclass_fields__ if k in attrs}
    if kind in FLAGS:
        facts[kind] = True
    if kind == "banded" and "lower" in attrs and "upper" in attrs:
        facts["bandwidth"] = (attrs["lower"], attrs["upper"])
    if kind == "triangular" and "lower" in attrs:
        facts["triangular_axis"] = (0, "lower" if attrs["lower"] else "upper")
    if kind == "orthonormal":
        facts["isometry"] = signature.cod.size >= signature.dom.size
        facts["unitary"] = signature.cod.size == signature.dom.size
    if kind in ("diagonal", "identity", "zero") and signature.cod == signature.dom:
        facts.update(diagonal_axes=frozenset(range(len(signature.cod))), bandwidth=(0, 0))
    return ClassFacts(**facts)


def sum_facts(terms):
    if not terms:
        return ClassFacts(zero=True)
    weights, parts = zip(*terms, strict=True)
    real = all(complex(w).imag == 0 for w in weights)
    positive = real and all(complex(w).real > 0 for w in weights)
    ranks = [f.rank_bound for f in parts]
    bands = [f.bandwidth for f in parts]
    return ClassFacts(
        zero=all(f.zero for f in parts),
        symmetric=all(f.symmetric for f in parts),
        hermitian=real and all(f.hermitian for f in parts),
        positive_semidefinite=positive and all(f.positive_semidefinite for f in parts),
        positive_definite=positive
        and all(f.positive_semidefinite for f in parts)
        and any(f.positive_definite for f in parts),
        diagonal_axes=frozenset.intersection(*(f.diagonal_axes for f in parts)),
        triangular_axis=parts[0].triangular_axis
        if all(f.triangular_axis == parts[0].triangular_axis for f in parts)
        else None,
        bandwidth=tuple(map(max, zip(*bands))) if None not in bands else None,
        rank_bound=sum(ranks) if None not in ranks else None,
    )


def block_facts(parts, *, tensor=False):
    if not parts:
        return ClassFacts()
    flags = {k: all(getattr(f, k) for f in parts) for k in FLAGS}
    ranks = [f.rank_bound for f in parts]
    if tensor:
        flags["zero"] = any(f.zero for f in parts)
    return ClassFacts(
        **flags, rank_bound=(prod(ranks) if tensor else sum(ranks)) if None not in ranks else None
    )


def inverse_facts(f):
    # An inverse expression is defined on the nonsingular domain.
    return replace(
        f,
        zero=False,
        invertible=True,
        rank_bound=None,
        bandwidth=(0, 0) if f.bandwidth == (0, 0) else None,
    )


def function_facts(name, f):
    pd = (name == "exp" and f.hermitian) or (name == "sqrt" and f.positive_definite)
    return ClassFacts(
        diagonal_axes=f.diagonal_axes,
        hermitian=pd or (name in ("sqrt", "log") and f.positive_definite),
        positive_definite=pd,
        invertible=name == "exp" or (name == "sqrt" and f.invertible),
        positive_semidefinite=name == "sqrt" and f.positive_semidefinite,
    )
