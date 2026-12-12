"""Composition of the built-in rule sets during provider migration."""

from ..provider_rules import dense, updates
from . import (
    banded_spectral,
    cancellation,
    closure,
    condition,
    derivatives,
    factorizations,
    facts,
    identities,
    kron_block,
    kronecker_exponential,
    least_squares,
    lowrank,
    lowrank_complement,
    named,
    norms,
    periodic_circulant,
    polar_wy,
    protocols,
    randnla,
    sampling,
    schur,
    selection,
    shifted_spectral,
    soundness,
    spectral,
    structured,
    symplectic,
    tangents,
    unitary_algebra,
)
from .core import Rules

core_rules = Rules(
    identities.rules
    + factorizations.roots
    + dense
    + factorizations.materializations
    + factorizations.joint
    + closure.rules
    + structured.rules
    + schur.rules
    + spectral.rules
    + named.rules
    + facts.rules
    + derivatives.rules
    + tangents.rules
    + kron_block.rules
    + unitary_algebra.rules
    + kronecker_exponential.rules
    + periodic_circulant.rules
    + lowrank_complement.rules
    + polar_wy.rules
    + sampling.rules
    + least_squares.rules
    + shifted_spectral.rules
    + selection.rules
    + lowrank.rules
    + norms.rules
    + soundness.rules
    + symplectic.rules
    + cancellation.rules
    + condition.rules
    + randnla.rules
    + protocols.rules
    + banded_spectral.rules
    + updates
)
"""The rules for dense, diagonal, low-rank, Kronecker, block and other core operators.
`stx.default_rules` extends them with the structured families (tensor networks,
semiseparable, block-banded, hierarchical, sparse, Toeplitz and others) and the
preconditioners. Plan with `core_rules` only to restrict a plan to core algorithms."""
