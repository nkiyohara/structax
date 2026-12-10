"""Manifest records shared by the Lean proof generators."""

from dataclasses import dataclass
from typing import Literal

from ..planner.goals import RewriteStep
from ..rules import Rule


@dataclass(frozen=True)
class Premise:
    """A hypothesis of the equality, its origin, and its numerical evidence."""

    name: str
    statement: str
    origin: str
    runtime_evidence: str


@dataclass(frozen=True)
class Validation:
    """A selected step and the equality emitted for Lean."""

    step: RewriteStep
    declaration: str
    contract: str
    premises: tuple[Premise, ...]


@dataclass(frozen=True)
class Composition:
    """Equalities within one goal. `inverse_steps` gives the validations lifted through inverse."""

    validations: tuple[Validation, ...]
    declaration: str
    premises: tuple[Premise, ...]
    inverse_steps: tuple[Validation, ...] = ()


@dataclass(frozen=True)
class Unvalidated:
    """A selected rule or rewrite application without an instantiated goal."""

    rule: Rule
    reason: str
    step: RewriteStep | None = None


@dataclass(frozen=True)
class CertificateStep:
    """Provenance from a selected rule application in the unified goal graph."""

    rule: Rule
    rewrite: RewriteStep | None = None
    derivative: Literal["forward", "reverse"] | None = None


@dataclass(frozen=True)
class Certificate:
    """An exact value equality for one root, optionally with a differential equality."""

    root: int
    path: str | None
    declaration: str
    steps: tuple[CertificateStep, ...]
    premises: tuple[Premise, ...]
    verified: tuple
    relied_on: tuple
    derivative_declaration: str | None = None


@dataclass(frozen=True)
class CertificateGap:
    """An open equality and the reason it could not be proved during export.

    `declaration` names its Lean proposition when a selected program is available.
    Kernels without a symbolic interpretation are parameters of the proposition.
    """

    root: int
    path: str | None
    reason: str
    derivative: Literal["forward", "reverse"] | None = None
    declaration: str | None = None
