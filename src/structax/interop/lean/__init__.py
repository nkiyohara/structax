"""Lean 4 evidence for a plan: what is proved, and what is checked at run time.

Ordinary planning and execution do not use Lean. This module gives three kinds of
evidence, each with its own scope.

1. Offline audit. `prove(plan)` exports Lean source for the supported exact steps of
   a plan. Each exact rule cites a theorem of the Structax Lean library or of
   Mathlib, and each root whose computation the exporter supports gets an end-to-end
   certificate that the recorded computation equals the query. A certificate is a
   proof once Lean compiles the source. No program is executed or bound to an
   execution. `Proof.coverage` says which roots are certified and which steps rest on
   a rule's theorem alone.
2. Exact agreement of a frozen SSA program. `check` takes an existing plan and `plan`
   selects one. Both have Lean prove, before execution, that the final program computes
   each requested output of the query in exact arithmetic. Later calls run that frozen
   program.
3. Conditional runtime error bounds. For diagonal solves and products, for a solve of a
   positive diagonal plus `low_rank(U)`, and for a tensor contraction with a structured
   solve of it, `Checked.run` evaluates, in exact rational arithmetic on the inputs and
   outputs of one call, the premises of an implication that Lean proved before execution.
   It returns a bound for each successful column or product of that call. A solve with a
   dense or banded positive definite matrix has such a bound too, in integer arithmetic
   and without exact agreement.

`check` and `plan` require the third kind unless the caller passes `require="exact"`.
`Checked.guarantees` says what a checked program can establish, and `VerifiedRun.bounds`
what one call did. `CheckedPlan`, `CheckedDiagonalSolve`, `CheckedActions`,
`CheckedWoodburySolve`, `CheckedWoodburyPair` and `CheckedBlockSolve` are entry points
to `check` for one kind of query each, with the guarantee of that kind.

The second and third kinds cover the forward result only. Numerical algorithms are
not proved correct in floating point. Each one is listed in `Proof.numerical_specs`
with its statement and literature reference, and its answer is guarded at run time by
the residual and status checks that `Result.status` reports.

`Budget` derives norm, stability and error evidence for composite matrices from the
evidence of their parts, and encloses the errors of a returned solution from both sides.
It evaluates theorems of the Lean library on arrays. A budget that you build binds no program
and satisfies no request of `check` or `plan`.

`DyadicCertificate` checks bounds on residuals, solution errors and the smallest eigenvalue
in integer arithmetic on the bits of stored arrays. Lean proves the check sound. For a small
instance `DyadicCertificate.replay` has the Lean kernel evaluate it again, which gives a
`KernelReplay`. One that you build binds no program either.

`check`, `plan`, `Checked`, `VerifiedPlan`, `Enclosure`, `Budget`, `Dyadic`, `DyadicCertificate`,
`KernelReplay`, the entry points for one kind of query, the typed SSA they check and the
`structax.lean.evidence` record format are experimental. Their scope, signatures and formats
may change.
"""

import re
import subprocess
from dataclasses import dataclass, field
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Literal

from ...api import Plan
from ...errors import Unsupported
from ...ir import format_program
from ...methods import Method
from ...operators import Diagonal
from ...planner.differential import primal_query
from ...planner.goals import Answer, concrete_method, uses_auto_method
from ...planner.report import selected_steps
from ...planner.verification import VerificationAttempt, VerificationError, VerificationReport
from ...queries import Apply
from ...rules import Rule
from ._bounds import ColumnBounds, ProductBound, VerifiedRun
from ._budgets import Budget, NormBounds, SolveErrors, StabilityBounds
from ._certificates import emit_certificates
from ._checked import _audit
from ._checked import bound_obligations as _bound_obligations
from ._compat import (
    CheckedActions,
    CheckedBlockSolve,
    CheckedDiagonalSolve,
    CheckedPlan,
    CheckedWoodburyPair,
    CheckedWoodburySolve,
)
from ._dispatch import Checked, check
from ._dyadic import Dyadic, DyadicCertificate, KernelReplay
from ._enclosures import Enclosure, Verdict
from ._guarantees import Guarantee, TcbTier
from ._index import theorems
from ._manifest import (
    BoundObligation,
    Certificate,
    CertificateGap,
    CertificateStep,
    Composition,
    Premise,
    ProductObligation,
    UnvalidatedStep,
    Validation,
)
from ._planning import VerifiedPlan, plan
from ._provenance import _NUMERICAL_RULES, _numerical
from ._rewrites import _rewrite_validations
from ._templates import AUDIT_IMPORTS


@dataclass(frozen=True)
class Obligation:
    """An exact rule and the theorem available to discharge its algebraic obligation.

    Instantiation on the selected inputs and discharge of the theorem's premises
    are tracked separately in `Proof.validations` and `Proof.unvalidated`.
    """

    rule: Rule
    theorem: str | None


@dataclass(frozen=True)
class NumericalSpec:
    """A numerical algorithm. Its rule carries the statement and literature reference.

    A supporting theorem can describe a recurrence, projection, or estimator.
    Accuracy of the computed answer depends on the method's numerical specification.
    Methods can be empty when a specialized rule takes its settings from query fields.
    """

    rule: Rule
    methods: tuple[type[Method], ...]
    supporting_theorem: str | None


@dataclass(frozen=True)
class Coverage:
    """Evidence emitted by the exporter. Lean must compile the source to check it.

    `end_to_end` identifies complete root certificates and their selected steps.
    `algebraic` and `definitional` classify resolved rule references, including
    those on certified roots. Neither class measures proofs of rule implementations.
    `validations` and `unvalidated` describe selected applications. `numerical`
    identifies runtime specifications. Count complete roots against `roots`.

    `bounds` and `bound_gaps` partition the forward outputs by availability
    of a separate conditional error proof. These are emitted obligations.
    Neither runtime evidence nor IEEE rounding guarantees follow from them.
    """

    end_to_end: tuple[Certificate, ...]
    algebraic: tuple[Obligation, ...]
    definitional: tuple[Obligation, ...]
    numerical: tuple[NumericalSpec, ...]
    validations: tuple[Validation, ...]
    unvalidated: tuple[UnvalidatedStep, ...]
    roots: int
    bounds: tuple[BoundObligation | ProductObligation, ...] = ()
    bound_gaps: tuple[CertificateGap, ...] = ()

    @property
    def certified_roots(self) -> int:
        """Distinct roots with complete emitted certificates, pending Lean compilation."""
        return len({certificate.root for certificate in self.end_to_end})


# Coordinate definitions and rules that forward equality through a query/form.
# Referencing these declarations says nothing about the input form's correctness.
_DEFINITIONAL = frozenset(
    {
        "Matrix.diag_apply",
        "Matrix.hadamard_apply",
        "Matrix.kronecker_apply",
        "Matrix.mul_apply",
        "Structax.Algebra.factored_properties",
        "Structax.TensorCut.row_major_reshape",
        "Structax.Algebra.matrix_cut_property",
        "Structax.AxisPerm.retained_sandwich",
        "Structax.RandNLA.ic0_entry",
        "Structax.AxisPerm.select_entries",
        "Structax.AxisPerm.select_kronecker",
        "Structax.BlockToeplitz.hadamard_lags",
        "Structax.BlockToeplitz.hadamard_toeplitz",
        "Structax.Closure.apply_leaf",
        "Structax.Closure.diagonal_stored",
        "Structax.Closure.diagonal_thin_product",
        "Structax.Closure.factor_through_form",
        "Structax.Closure.hadamard_mulVec",
        "Structax.Closure.matrix_from_dense",
        "Structax.Closure.selection_entry",
        "Structax.Closure.through_a_form",
        "Structax.Closure.trace_from_diagonal",
        "Structax.Closure.trace_mul",
        "Structax.Dense.hadamard",
        "Structax.Protocols.entries_blocks",
        "Structax.Protocols.entries_hadamard",
        "Structax.Protocols.entries_kronecker",
        "Structax.Protocols.entries_pairing",
        "Structax.Protocols.entries_product",
        "Structax.Protocols.entries_sum",
        "Structax.SemiseparableMIMO.through_generators",
        "Structax.SoundnessExtra.component_matrix",
        "Structax.TensorTrain.diagonal",
        "Structax.TensorTrain.trace_product",
        "Structax.Tiled.diagonal_kernel",
        "Structax.Tiled.trace_kernel",
    }
)


@dataclass(frozen=True)
class DerivativeAudit:
    """Requested differential and algebraic obligations, before Lean acceptance."""

    mode: str
    active_slots: tuple[int, ...]
    priced_slots: tuple[int, ...] | None
    program: str | None
    agreement: tuple[str, ...]
    differentiability: str | None
    premises: tuple[str, ...]


def _derivative_audit(plan, mode, certificates):
    engine = plan._forward if mode == "forward" else plan._reverse
    agreement = tuple(c.derivative_declaration for c in certificates if c.derivative_declaration)
    theorem = None
    premises: tuple[str, ...] = ()
    roots = plan._assembled.graph.roots
    if len(roots) == 1 and agreement:
        query = primal_query(*roots[0])
        if (
            isinstance(query, Apply)
            and isinstance(query.operator, Diagonal)
            and query.method is None
            and not query.operator.properties
            and query.operator.orientation == "plain"
            and getattr(query.vector, "ndim", None) == 1
            and len(engine.floating) == 2
            and all(v.dtype.kind == "f" for v in plan._program.inputs)
        ):
            theorem = "Structax.Diagonal.action_derivative"
            premises = (
                "Independent real diagonal and vector coordinates of equal length",
                "Successful value path in exact arithmetic",
            )
    return DerivativeAudit(
        mode,
        engine.floating,
        plan.objective.mask,
        format_program(plan._derivative_program(mode), show_checks=True) if agreement else None,
        agreement,
        theorem,
        premises,
    )


@dataclass(frozen=True)
class Proof:
    """Lean source and its coverage. Compile the source to check the goals.

    `obligations` records every selected exact rule, including rules sharing a theorem.
    `referenced_theorems` (also `theorems`) lists their distinct resolved declarations.
    `coverage` groups root certificates and rule evidence, and `missing` names exact
    rules with unresolved references. A Lean `#check` exposes the general theorem type.
    `validations` gives the separately instantiated goals and their premises.
    `numerical_specs` records algorithms whose accuracy depends on a numerical specification.
    `compositions` gives equalities from consecutive steps, including lifts through
    inverse and any inverse normalization needed to reach the next expression.
    `unvalidated` lists applications without emitted goals, and `trusted` records
    assumptions outside those goals.
    `certificates` compares exact query semantics to the recorded computations
    on their successful value paths. `gaps` records unsupported roots or modes.
    """

    theorems: tuple[str, ...]
    missing: tuple[str, ...]
    source: str
    validations: tuple[Validation, ...] = ()
    unvalidated: tuple[UnvalidatedStep, ...] = ()
    trusted: tuple[str, ...] = (
        "Python translation of operator trees and sharing of symbolic array references",
        "Exact matrix meanings of leaves, orientations, weighted sums, products and inverses",
        "Row-major indexing of Kronecker products and consecutive indexing of block matrices",
        "Selection indices interpreted as in-range finite indices",
        "Coordinate semantics of supported SSA kernels and their differential formulas",
        "Numerical kernels and runtime status checks",
    )
    compositions: tuple[Composition, ...] = ()
    obligations: tuple[Obligation, ...] = ()
    numerical_specs: tuple[NumericalSpec, ...] = ()
    certificates: tuple[Certificate, ...] = ()
    gaps: tuple[CertificateGap, ...] = ()
    bounds: tuple[BoundObligation | ProductObligation, ...] = ()
    bound_gaps: tuple[CertificateGap, ...] = ()
    derivative: DerivativeAudit | None = None

    # Retain the immutable export pair across dataclasses.replace. Declaration
    # names alone are identical for different programs with the same roots.
    _export: tuple[str, DerivativeAudit] | None = field(default=None, repr=False)

    def check_derivative(self, lean_root: str | Path) -> DerivativeAudit:
        """Require both program agreement and a real differentiability theorem."""
        audit = self.derivative
        if audit is None or not self.full_plan or audit.differentiability is None:
            raise Unsupported("no differentiability proof for the requested program")
        expected = tuple(c.declaration + "_" + audit.mode for c in self.certificates)
        if (
            not audit.program
            or not expected
            or audit.agreement != expected
            or tuple(c.derivative_declaration for c in self.certificates) != expected
        ):
            raise ValueError("Missing derivative program agreement")
        self.check(lean_root)
        return audit

    def check(self, lean_root: str | Path) -> dict[int, str]:
        """Compile trusted source and audit complete root theorems in a built project.

        Return the accepted declarations by root. Gaps remain gaps even if Lean
        accepts the file. This offline audit never binds or runs a program.
        """
        # Reject repeats before indexing by root. Each export has its own Lean file.
        if re.search(r"\bset_option\s+(?:linter\.|warningAsError\b)", self.source):
            raise ValueError("Generated proofs must preserve the checker warning policy")
        seen = set()
        coverage = self.coverage
        for cert in self.certificates:
            if (
                type(cert.root) is not int
                or not 0 <= cert.root < coverage.roots
                or cert.root in seen
                or cert.declaration != f"plan_certificate_{cert.root}"
            ):
                raise ValueError(f"Invalid root declaration {cert.root}: {cert.declaration}")
            seen.add(cert.root)
        declarations = {c.root: c.declaration for c in coverage.end_to_end}
        names = list(declarations.values())
        if self.derivative is not None:
            if self._export != (self.source, self.derivative):
                raise ValueError("Derivative audit differs from the exported program")
            names.extend(self.derivative.agreement)
            if self.derivative.differentiability:
                names.append(self.derivative.differentiability)
        audit = _audit(*names) if names else ""
        audit += '\nrun_cmd IO.println "export checked"\n'
        with TemporaryDirectory() as directory:
            path = Path(directory) / "Export.lean"
            path.write_text(self.source + audit, encoding="utf8")
            result = subprocess.run(
                ["lake", "env", "lean", "-DwarningAsError=true", str(path)],
                cwd=lean_root,
                stdout=subprocess.PIPE,
                text=True,
                timeout=120,
            )
            if result.returncode or not result.stdout.rstrip().endswith("export checked"):
                raise ValueError(f"Lean export failed: {result.stdout}")
        return declarations

    @property
    def referenced_theorems(self) -> tuple[str, ...]:
        """Resolved exact rule references emitted as Lean `#check` declarations."""
        return self.theorems

    @property
    def coverage(self) -> Coverage:
        """The emitted evidence by kind: complete root certificates, the algebraic and
        definitional theorem references, and the numerical specifications."""
        open_roots = {g.root for g in self.gaps}
        return Coverage(
            tuple(c for c in self.certificates if not self.missing and c.root not in open_roots),
            tuple(o for o in self.obligations if o.theorem and o.theorem not in _DEFINITIONAL),
            tuple(o for o in self.obligations if o.theorem in _DEFINITIONAL),
            self.numerical_specs,
            self.validations,
            self.unvalidated,
            len(open_roots.union(c.root for c in self.certificates)),
            self.bounds,
            self.bound_gaps,
        )

    @property
    def full_plan(self) -> bool:
        """Every root has a complete emitted certificate. Compile the source to check it."""
        return bool(self.certificates) and not self.missing and not self.gaps


# Direct imports checked in Lean alongside the Structax theorems in the axiom audit.
_MATHLIB_THEOREMS = frozenset(
    {
        "Matrix.dotProduct_mulVec",
        "Matrix.diag_apply",
        "Matrix.hadamard_apply",
        "Matrix.kronecker_apply",
        "Matrix.blockDiagonal'_apply",
        "Matrix.mul_apply",
        "Matrix.mulVec_single_one",
        "Matrix.posDef_iff_dotProduct_mulVec",
        "Matrix.blockDiagonal_apply",
        "Matrix.IsHermitian.hadamard",
        "Matrix.inv_kronecker",
        "add_smul",
    }
)


def _coverage(plan, declared, candidates, assembled, rewrites):
    # A joint producer has no method on its own goal. Projection edges carry
    # the methods of the queries it actually answered, including for custom fusions.
    methods: dict[Rule, dict[type[Method], None]] = {}
    for step in candidates:
        if (
            step.rule is None
            and not uses_auto_method(step.goal)
            and (method := concrete_method(step))
            and not method.exact
        ):
            for goal in step.needs:
                producer = assembled.choice[goal].rule
                if producer is not None and producer.groups is not None:
                    methods.setdefault(producer, {})[method] = None
        elif (
            step.rule in _NUMERICAL_RULES
            and isinstance(step.goal, Answer)
            and step.goal.method is not None
            and not uses_auto_method(step.goal)
        ):
            method = type(step.goal.method.structure.tree)
            methods.setdefault(step.rule, {})[method] = None

    obligations, numerical = [], []
    rules = dict.fromkeys(plan.rules_used)
    rules.update(dict.fromkeys(step.rule for step in rewrites))
    for rule in rules:
        theorem = rule.theorem if rule.theorem in declared else None
        if rule in methods or _numerical(rule):
            declared_methods = (rule.method,) if rule.method not in (None, Method) else ()
            numerical.append(
                NumericalSpec(rule, tuple(methods.get(rule, declared_methods)), theorem)
            )
        else:
            obligations.append(Obligation(rule, theorem))
    return tuple(obligations), tuple(numerical)


def prove(
    plan: Plan,
    lean_root: Path | None = None,
    *,
    derivative: Literal["forward", "reverse"] | None = None,
) -> Proof:
    """Export exact equalities and numerical specifications for the selected plan.

    By default the installed theorem index supplies the available declarations.
    Pass `lean_root` to discover them in a specific source tree instead.
    Neither path compiles the generated source.

    With `derivative`, also compare the recorded tangent or reverse scalar
    program to the derivative of the query at the same symbolic inputs.

    This is the offline audit. Nothing is executed, and the exported source is not
    bound to an execution of the plan. Its certificates are proofs once Lean compiles
    the source.
    """
    if derivative in ("hvp", "hessian"):
        raise Unsupported("second-order derivative proofs are unavailable")
    if derivative not in (None, "forward", "reverse"):
        raise ValueError('derivative must be "reverse", "forward", or None')
    declared = theorems(lean_root) | _MATHLIB_THEOREMS
    assembled = plan._assembled
    candidates = tuple(selected_steps(assembled))
    rewrites = plan.rewrite_steps
    obligations, numerical = _coverage(plan, declared, candidates, assembled, rewrites)
    uses: dict[str, list[str]] = {}
    for o in obligations:
        if o.theorem is not None:
            uses.setdefault(o.theorem, []).append(" ".join(o.rule.name.splitlines()))
    missing = tuple(o.rule.name for o in obligations if o.theorem is None)
    source = AUDIT_IMPORTS + "".join(
        f"-- Algebraic obligation for {', '.join(names)}\n#check @{theorem}\n"
        for theorem, names in uses.items()
    )
    for spec in numerical:
        methods = ", ".join(" ".join(method.__name__.splitlines()) for method in spec.methods)
        source += f"-- Numerical specification for {' '.join(spec.rule.name.splitlines())}\n"
        if methods:
            source += f"-- Method: {methods}\n"
        for detail in (spec.rule.statement, spec.rule.reference):
            if detail:
                source += f"-- {' '.join(detail.splitlines())}\n"
    for name in missing:
        source += f"-- Unresolved theorem for {' '.join(name.splitlines())}\n"
    validations, goals, unvalidated, compositions = _rewrite_validations(
        plan, candidates, rewrites, declared
    )
    rewrite_rules = {step.rule for step in rewrites}
    unvalidated.extend(
        UnvalidatedStep(o.rule, "no instantiated goal")
        for o in obligations
        if o.rule not in rewrite_rules
    )
    certificates, certificate_sources, gaps, differential_rules = emit_certificates(
        plan, assembled, declared, numerical, derivative
    )
    covered = {obligation.rule for obligation in obligations}
    for rule in differential_rules:
        if rule.theorem not in uses:
            name = " ".join(rule.name.splitlines())
            source += f"-- Differential obligation for {name}\n#check @{rule.theorem}\n"
            uses[rule.theorem] = [name]
        if rule not in covered:
            obligations += (Obligation(rule, rule.theorem),)
    if goals or certificate_sources:
        source += (
            "\nopen scoped Matrix\n"
            "\nsection\n" + "".join((*goals, *certificate_sources)) + "\nend\n"
        )
    audit = _derivative_audit(plan, derivative, certificates) if derivative else None
    if audit is not None and audit.differentiability:
        # Ask Lean to check the expected type too. A name alone could refer
        # to a different statement in a caller-supplied library.
        source += """
example (d b : ℝ) :
    HasFDerivAt (fun p : ℝ × ℝ => p.1 * p.2)
      (d • ContinuousLinearMap.snd ℝ ℝ ℝ + b • ContinuousLinearMap.fst ℝ ℝ ℝ)
      (d, b) := Structax.Diagonal.action_derivative d b
"""
    bounds, bound_gaps = _bound_obligations(plan, declared)
    return Proof(
        tuple(uses),
        missing,
        source,
        tuple(validations),
        tuple(unvalidated),
        compositions=tuple(compositions),
        obligations=obligations,
        numerical_specs=numerical,
        certificates=certificates,
        gaps=gaps,
        bounds=bounds,
        bound_gaps=bound_gaps,
        derivative=audit,
        _export=(source, audit) if audit is not None else None,
    )


__all__ = [
    "BoundObligation",
    "Budget",
    "Certificate",
    "CertificateGap",
    "CertificateStep",
    "Checked",
    "CheckedActions",
    "CheckedBlockSolve",
    "CheckedDiagonalSolve",
    "CheckedPlan",
    "CheckedWoodburyPair",
    "CheckedWoodburySolve",
    "ColumnBounds",
    "ProductBound",
    "ProductObligation",
    "Composition",
    "Coverage",
    "Dyadic",
    "DyadicCertificate",
    "Enclosure",
    "Guarantee",
    "KernelReplay",
    "NormBounds",
    "NumericalSpec",
    "Obligation",
    "Premise",
    "Proof",
    "SolveErrors",
    "StabilityBounds",
    "TcbTier",
    "UnvalidatedStep",
    "Validation",
    "Verdict",
    "VerificationAttempt",
    "VerificationError",
    "VerificationReport",
    "VerifiedPlan",
    "VerifiedRun",
    "check",
    "plan",
    "prove",
    "theorems",
]
