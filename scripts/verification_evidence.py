"""Measure the ca243bb queries. --check replays all routes in the same environment."""

import argparse
import json
import re
from dataclasses import asdict, dataclass, fields
from fractions import Fraction
from hashlib import sha256
from pathlib import Path

import numpy as np

import structax as stx
from structax.errors import Unsupported
from structax.interop import lean
from structax.ir.program import live
from structax.operators import BlockDiagonal, Dense, Diagonal, Inverse, Kronecker, Product, Sum
from structax.queries import Apply, DiagonalEntries, LogDet

LEAN = Path(__file__).resolve().parents[1] / "lean"
LIMIT = stx.Limits(max_dense_entries=4)
BLOCK_LIMIT = stx.Limits(max_dense_entries=16)
# Room for each factor of a Kronecker pencil and not for the coefficient.
PENCIL_LIMITS = {"pencil action": 20, "pencil solve": 9, "equal pencil solve": 9}
ROUTES = ("lean.plan", "checked", "lean.prove")

# Independent minimum, including public output order. A new proof can close a gap.
BASELINE = {
    "diagonal": ("solve", "inverse product"),
    "actions": ("apply product", "apply large"),
    "update": ("solve",),
    "Comparator LU": ("solve", "logdet"),
    "Comparator Cholesky": ("solve", "logdet"),
    "LU": ("solve", "logdet"),
    "Cholesky": ("solve", "logdet"),
    "pivoted": ("solve",),
    "block": ("solve",),
    "pencil action": ("apply pencil",),
    "pencil solve": ("solve",),
    "equal pencil solve": ("solve",),
    "mixed": ("apply Kronecker", "solve contraction"),
    "Gram": ("solve",),
    "dense definite": ("solve",),
    "banded definite": ("solve",),
    "large definite": ("solve",),
}

# Distinct factorizations and pairs of substitutions behind each pencil solve.
PENCIL_WORK = {"pencil action": (0, 0), "pencil solve": (2, 4), "equal pencil solve": (1, 3)}

# The definite contracts bound returned numbers without proving program agreement.
DEFINITE = {
    "dense definite": "Structax.ErrorBounds.ShiftedCholesky.dense_certifies",
    "banded definite": "Structax.ErrorBounds.ShiftedCholesky.certifies",
}
GRAM_TRANSFER = "Structax.ErrorBounds.WoodburyCertificate.of_query"
BOUNDED = ("diagonal", "mixed", "Gram", *DEFINITE)
LARGE = "large definite"
BOUND_REQUESTS = (*BOUNDED, LARGE)
MIXED = "Structax.IR.MixedTensorPlan."
MIXED_EVIDENCE = {
    "apply Kronecker": ((MIXED + "Plan.sound",), lean.Enclosure),
    "solve contraction": ((MIXED + "Plan.sound", MIXED + "Query.transfer"), lean.SolveErrors),
}
# Only the diagonal transfers take exact agreement as an argument and cite both.
TRANSFER_ONLY = (MIXED + "Query.transfer", GRAM_TRANSFER, *DEFINITE.values())
TRANSFERS = (
    "Structax.CheckedSolve.bounds_of_solve",
    "Structax.CheckedProduct.bounds_of_product",
    *TRANSFER_ONLY,
)

DIAGONAL_EVIDENCE = {
    "solve": ("Structax.CheckedSolve.bounds_of_solve", lean.ColumnBounds, lean.BoundObligation),
    "inverse product": (
        "Structax.CheckedProduct.bounds_of_product",
        lean.ProductBound,
        lean.ProductObligation,
    ),
}


def bound_evidence(case, output):
    if case == "mixed":
        return MIXED_EVIDENCE[output]
    if case == "Gram":
        return ("Structax.IR.Woodbury.sound", GRAM_TRANSFER), lean.SolveErrors
    if case in DEFINITE:
        return (DEFINITE[case],), lean.SolveErrors
    citation, kind, _ = DIAGONAL_EVIDENCE[output]
    return (citation,), kind


def output_kind(query):
    """Identify the public operation before planning or assigning a root number."""
    op = query.operator
    if isinstance(query, Apply):
        if isinstance(op, Inverse):
            return "solve"
        if isinstance(op, Product) and all(isinstance(f, Dense) for f in op.factors):
            return "apply product"
        if isinstance(op, Dense) and op.shape == (20, 20):
            return "apply large"
        if isinstance(op, Sum) and all(isinstance(t, Kronecker) for t in op.terms):
            return "apply pencil"
        if isinstance(op, Kronecker):
            return "apply Kronecker"
        if isinstance(op, Product) and isinstance(op.factors[0], BlockDiagonal):
            return "solve contraction"
    if isinstance(query, LogDet):
        return "logdet"
    # inv(D @ E) normalizes to inv(E) @ inv(D) in the public query.
    if (
        isinstance(query, DiagonalEntries)
        and query.offset == 0
        and isinstance(op, Product)
        and len(op.factors) == 2
        and all(isinstance(f, Inverse) and isinstance(f.operand, Diagonal) for f in op.factors)
    ):
        return "inverse product"
    raise ValueError(f"Unexpected evidence query {query!r}")


@dataclass(frozen=True)
class Case:
    name: str
    inputs: str
    query: object
    limits: stx.Limits = stx.Limits()
    assumptions: tuple = ()

    @property
    def outputs(self):
        queries = self.query if isinstance(self.query, tuple) else (self.query,)
        actual = tuple(map(output_kind, queries))
        if actual != BASELINE[self.name]:
            raise ValueError(f"Wrong query order or type for {self.name}: {actual}")
        return actual


def cases():
    """Mirror scripts/comparator/emit.py without importing or modifying the pinned driver."""
    diagonal = stx.diag(np.array([3.0, 7.0]))
    e = stx.diag(np.array([5.0, 8.0]))
    b = np.array([[2.0, 3.0], [4.0, 5.0]])
    yield Case(
        "diagonal",
        "D=diag(3,7), E=diag(5,8), B=[[2,3],[4,5]]",
        (stx.solve(diagonal, b), stx.diagonal(stx.inv(diagonal @ e))),
    )
    yield Case(
        "actions",
        "I2 @ I2 (distinct buffers), I20, ones vectors",
        (
            stx.apply(stx.dense(np.eye(2)) @ stx.dense(np.eye(2)), np.ones(2)),
            stx.apply(stx.dense(np.eye(20)), np.ones(20)),
        ),
    )
    base = stx.diag(np.arange(1.0, 9.0))
    u = stx.dense(np.arange(16.0).reshape(8, 2))
    rhs = np.ones((8, 3))
    inputs = "D=diag(1..8), U=arange(16).reshape(8,2), B=ones(8,3)"
    factor = stx.dense(np.arange(16.0).reshape(2, 8))
    yield Case(
        "update",
        inputs + ", W=arange(16).reshape(2,8)",
        stx.solve(base + u @ factor, rhs),
        LIMIT,
    )
    right = stx.dense(np.arange(16.0).reshape(8, 2).T.copy())
    full = stx.assume(base + u @ right, stx.positive_definite)
    gram = stx.assume(base, stx.positive_definite) + stx.low_rank(np.arange(16.0).reshape(8, 2))
    for name, a, description, promise in (
        ("LU", full, "independent copy of Uᵀ", "D + UW positive definite"),
        ("Cholesky", gram, "Uᵀ (shared Gram factor)", "D positive definite"),
    ):
        yield Case(
            "Comparator " + name,
            inputs + ", W=" + description,
            (stx.solve(a, rhs), stx.logdet(a)),
            LIMIT,
            (promise,),
        )

    # ca243bb tests/architecture/test_woodbury_ir.py::_pair_inputs
    b = np.arange(24.0).reshape(8, 3)
    d = np.arange(1.0, 9.0)
    d[:2] = [-1, 1]
    w = np.zeros((2, 8))
    w[:, :2] = [[2, 2], [2, 5]]
    a = stx.assume(stx.diag(d) + stx.dense(np.eye(8, 2)) @ stx.dense(w), stx.positive_definite)
    yield Case(
        "LU",
        "D=diag(-1,1,3..8), U=eye(8,2), W=[[2,2],[2,5]] padded with zeros, "
        "B=arange(24).reshape(8,3)",
        (stx.solve(a, b), stx.logdet(a)),
        LIMIT,
        ("D + UW positive definite",),
    )
    a = stx.assume(base, stx.positive_definite) + stx.low_rank(
        (np.arange(16.0).reshape(8, 2) % 7) / 8
    )
    yield Case(
        "Cholesky",
        "D=diag(1..8), U=(arange(16).reshape(8,2) % 7)/8, W=Uᵀ, B=arange(24).reshape(8,3)",
        (stx.solve(a, b), stx.logdet(a)),
        LIMIT,
        ("D positive definite",),
    )

    # test_woodbury_ir.test_pivoted_example_and_column_failures
    b = np.arange(18.0).reshape(6, 3)
    b[0, 1] = np.nan
    w = np.array([[-1.0, 1.0, 1.0, 0.0, 0.0, 0.0], [2.0, 0.0, 0.0, 0.0, 0.0, 0.0]])
    a = stx.diag(np.ones(6)) + stx.dense(np.eye(6, 2)) @ stx.dense(w)
    yield Case(
        "pivoted",
        "D=I6, U=eye(6,2), W=[[-1,1,1],[2,0,0]] padded with zeros, "
        "B=arange(18).reshape(6,3) with B[0,1]=NaN",
        stx.solve(a, b),
        LIMIT,
    )

    # tests/architecture/test_block_factorization_ir.py, 4 + 2 rows, three columns
    yield Case(
        "block",
        "A=4I+arange(16).reshape(4,4)/16, B=ones(4,2)/2, C=arange(8).reshape(2,4)/8, D=3I, "
        "R=arange(18).reshape(6,3)",
        block_query(*block_arrays()),
        BLOCK_LIMIT,
    )

    # tests/interop/test_verified_kronecker_pencil.py, with fixed factors
    yield Case(
        "pencil action",
        "(A⊗B + 2 C⊗D) X with A=arange(6).reshape(2,3)/4, B=arange(20).reshape(4,5)/8, "
        "C=1-A, D=2-B, X=arange(30).reshape(15,2)/16",
        pencil_action(),
        stx.Limits(max_dense_entries=PENCIL_LIMITS["pencil action"]),
    )
    yield Case(
        "pencil solve",
        "(K₁⊗M₂ + M₁⊗K₂) X = B with K=tridiag(-1,2,-1), M=tridiag(1,4,1)/6 of 2 and 3 rows, "
        "B=arange(12).reshape(6,2)",
        pencil_solve(2, 3),
        stx.Limits(max_dense_entries=PENCIL_LIMITS["pencil solve"]),
        ("M₁ and M₂ positive definite, K₁ and K₂ symmetric",),
    )
    yield Case(
        "equal pencil solve",
        "(K⊗M + M⊗K) X = B with K=tridiag(-1,2,-1), M=tridiag(1,4,1)/6 of 3 rows on both axes, "
        "B=arange(18).reshape(9,2)",
        pencil_solve(3, 3),
        stx.Limits(max_dense_entries=PENCIL_LIMITS["equal pencil solve"]),
        ("M positive definite, K symmetric",),
    )

    # tests/interop/test_verified_mixed_plans.py, with fixed operands
    yield Case(
        "mixed",
        "Y=(A⊗B)X and (diag(2,-3,4,-5)⊕T)Z=Y with A=arange(6).reshape(2,3)/4, "
        "B=arange(20).reshape(4,5)/8, X=arange(30).reshape(15,2)/16, "
        "T=4I+arange(16).reshape(4,4)/16",
        mixed_queries(),
    )

    gram_factor = (np.arange(16.0).reshape(8, 2) % 7) / 8
    yield Case(
        "Gram",
        "D=diag(1..8), U=(arange(16).reshape(8,2) % 7)/8, B=arange(16).reshape(8,2)",
        stx.solve(base + stx.low_rank(gram_factor), np.arange(16.0).reshape(8, 2)),
        LIMIT,
    )

    # Compare both storage formats on the same system. At order 162 the dense
    # shifted defect alone exceeds the limit of 2^21 products.
    for name, n in (("dense definite", 6), ("banded definite", 6), (LARGE, 162)):
        main = np.full(n, 4.0)
        side = -np.ones(n - 1)
        if name == "banded definite":
            matrix = stx.banded((main, side, side.copy()), (0, -1, 1), stx.positive_definite)
        else:
            dense = np.diag(main) + np.diag(side, -1) + np.diag(side, 1)
            matrix = stx.dense(dense, stx.positive_definite)
        yield Case(
            name,
            f"A=tridiag(-1,4,-1) of order {n}, B=arange({2 * n}).reshape({n},2)",
            stx.solve(matrix, np.arange(2.0 * n).reshape(n, 2)),
            assumptions=("A positive definite",),
        )


def checker_name(checked):
    """Keep the benchmark's historical labels independent of the public entry point."""
    if isinstance(checked, lean.VerifiedPlan):
        return "VerifiedPlan"
    name = type(checked._execution).__name__
    return "CheckedPlan" if name == "_CheckedProgram" else name


def pencil_action():
    a, b = np.arange(6.0).reshape(2, 3) / 4, np.arange(20.0).reshape(4, 5) / 8
    first = stx.kron(stx.dense(a), stx.dense(b))
    second = stx.kron(stx.dense(1 - a), stx.dense(2 - b))
    return stx.apply(first + 2 * second, np.arange(30.0).reshape(15, 2) / 16)


def pencil_solve(m, n):
    """The stiffness and mass matrices of linear elements on both axes of a grid."""

    def tridiagonal(size, diagonal, off):
        side = off * np.eye(size, k=1)
        return diagonal * np.eye(size) + side + side.T

    axes = {}
    for size in (m, n):
        stiffness = stx.assume(stx.dense(tridiagonal(size, 2.0, -1.0)), stx.hermitian)
        mass = stx.dense(tridiagonal(size, 4.0, 1.0) / 6)
        axes[size] = stiffness, stx.assume(mass, stx.positive_definite)
    (k1, m1), (k2, m2) = axes[m], axes[n]
    rhs = np.arange(2.0 * m * n).reshape(m * n, 2)
    return stx.solve(stx.kron(k1, m2) + stx.kron(m1, k2), rhs)


def mixed_queries():
    """One contraction, returned and also solved with a diagonal and a dense block."""
    a, b = np.arange(6.0).reshape(2, 3) / 4, np.arange(20.0).reshape(4, 5) / 8
    contraction = stx.kron(stx.dense(a), stx.dense(b))
    diagonal = stx.diag(np.array([2.0, -3.0, 4.0, -5.0]))
    block = stx.dense(4 * np.eye(4) + np.arange(16.0).reshape(4, 4) / 16)
    x = np.arange(30.0).reshape(15, 2) / 16
    system = stx.block_diag(diagonal, block)
    return stx.apply(contraction, x), stx.apply(stx.inv(system) @ contraction, x)


def block_arrays():
    """A 4 + 2 system whose plan factors the lower-right block and its Schur complement."""
    a = 4 * np.eye(4) + np.arange(16.0).reshape(4, 4) / 16
    b = np.ones((4, 2)) / 2
    c = np.arange(8.0).reshape(2, 4) / 8
    d = 3 * np.eye(2)
    return a, b, c, d, np.arange(18.0).reshape(6, 3)


def block_query(a, b, c, d, rhs):
    blocks = ((stx.dense(a), stx.dense(b)), (stx.dense(c), stx.dense(d)))
    return stx.solve(stx.block(blocks), rhs)


def observations(result, bounds):
    status = np.asarray(result.status)
    value = np.asarray(result.value)
    finite = np.isfinite(value).all(axis=0 if status.ndim else None)
    np.testing.assert_array_equal(finite, status == 0)
    if not np.all(np.isnan(value) == (status != 0)):
        raise ValueError("Missing NaN mask")
    runtime = dict(
        status=status.tolist(),
        axes=result.status_axes,
        finite=finite.tolist(),
        dtype=str(value.dtype),
        shape=value.shape,
    )
    for name in ("backward_error", "residual_norm", "rhs_norm"):
        metric = np.asarray(getattr(result.diagnostics, name))
        if metric.ndim:
            runtime[name] = [float(x) if np.isfinite(x) else None for x in metric]
    if bounds is not None:
        runtime["bounds"] = []
        for code, bound in zip(status.flat, bounds, strict=True):
            if (code == 0) != (bound is not None):
                raise ValueError("Bound and status disagree")
            record = asdict(bound) if bound is not None else None
            if record is not None and isinstance(bound, lean.ColumnBounds):
                record["forward_squared"] = bound.forward_squared
                record["forward_squared_exact"] = bound.forward_squared_exact
            runtime["bounds"].append(record)
    return runtime


def execute(checked, case):
    """Only a successfully constructed checker can reach this point."""
    outputs = case.outputs
    with np.errstate(invalid="ignore"):
        run = checked.run(case.query)
    if run.fingerprint != checked.fingerprint:
        raise ValueError("Wrong execution binding")
    results, bounds = run.results, run.bounds
    checker = checker_name(checked)
    trust = ["Python translation, SSA binding, NumPy kernels, status and mask observations"]
    if case.name in DEFINITE:
        trust.append("Python extraction of stored bands and returned bits, exact integer checks")
    elif case.name in BOUNDED:
        trust.append("Python extraction of returned bits and Fraction arithmetic")
    if checker in ("CheckedWoodburySolve", "CheckedWoodburyPair", "CheckedBlockSolve"):
        trust.append("Residual metrics and tolerance share the execution implementation")
    if checker == "CheckedBlockSolve":
        trust.append("Trusted lowering: RHS row blocks, zero padding and identity as start slots")
    if case.name in PENCIL_WORK:
        trust.append("Trusted lowering: reshape and moveaxis in row-major order as index casts")
        if outputs == ("solve",):
            trust.append("Residual metrics and tolerance share the execution implementation")
    if case.name == "mixed":
        trust.append("Trusted lowering: reshape and moveaxis in row-major order as index casts")
        trust.append("Trusted lowering: row slices and concatenation as start slots")
    if checker == "CheckedWoodburyPair":
        method = ".lu" if case.name.endswith("LU") else ".chol"
        if f"def method : Method := {method}" not in checked.source:
            raise ValueError("Wrong shared factorization")
    for i, (result, bound, guarantee) in enumerate(
        zip(results, bounds, checked.guarantees, strict=True)
    ):
        output = outputs[i]
        expected = lean.Guarantee.BOUND if bound is not None else lean.Guarantee.EXACT
        if guarantee is not expected:
            raise ValueError(f"Guarantee mismatch for {output}")
        premises = []
        source = checked.source
        citations: tuple[str, ...] = ()
        if bound is not None:
            citations, bound_type = bound_evidence(case.name, output)
            if not all(b is None or isinstance(b, bound_type) for b in bound):
                raise ValueError(f"Wrong bound type for {output}")
        if case.name == "mixed":
            # Agreement needs these. The transfer to the returned numbers does not.
            if output == "solve contraction":
                premises = [
                    "For agreement on success, exact LU of the dense block",
                    "For agreement on success, exact reciprocals of the nonzero divisor",
                    "For agreement, exact triangular equations for each successful column",
                ]
        elif case.name == "Gram":
            premises = [
                "For the bound, positive diagonal and passing column checks",
                "For agreement on success, nonzero diagonal and exact LU of the small system",
                "For agreement, exact triangular equations for each successful column",
            ]
        elif case.name in DEFINITE:
            premises = ["Matching triangles, positive shifted margin and passing column checks"]
        elif bound is not None:
            # The other root's proof cannot supply this citation.
            source = source.partition(f"namespace Output{i}\n")[2].partition(f"end Output{i}")[0]
        elif checker == "CheckedActions":
            citation = "Structax.IR.sound"
        elif checker == "CheckedBlockSolve":
            side = "Lower" if "Lower.sound query plan" in source else "Upper"
            citation = f"Structax.IR.Block.{side}.sound"
            premises = [
                "On success, exact LU of the pivot block with nonzero pivots",
                "On success, exact LU of the Schur complement",
                "Exact triangular equations for each of five substitutions per successful column",
            ]
        elif case.name in PENCIL_WORK:
            kind = "Solve" if output == "solve" else "Action"
            citation = f"Structax.IR.KroneckerPencil.{kind}.sound"
            if output == "solve":
                premises = [
                    "On success, exact Cholesky of the definite factor of each axis",
                    "On success, exact orthogonal eigendecomposition of each whitened factor",
                    "On success, exact reciprocals of the nonzero divisor",
                    "Exact triangular equations in both orientations per successful column",
                ]
        else:
            pair = checker == "CheckedWoodburyPair"
            citation = "Structax.IR.Woodbury." + ("Joint." if pair else "") + "sound"
            premises = ["On success, nonzero base diagonal and exact factorization"]
            if output == "solve":
                premises.append("Exact triangular equations for each successful column")
        citations = citations or (citation,)
        for citation in citations:
            # The banded theorem certifies must not match the dense theorem dense_certifies.
            if not re.search(r"\b" + re.escape(citation.rsplit(".", 1)[-1]) + r" ", source):
                raise ValueError(f"Missing citation {citation}")
        yield dict(
            checker=checker,
            citation=list(citations),
            generated=bool(checked.source),
            # The public constructors issue an executable only after Lean acceptance.
            accepted=True,
            executed_binding=checked.fingerprint,
            source_sha256=sha256(checked.source.encode()).hexdigest(),
            runtime=observations(result, bound),
            trust=trust,
            premises=premises,
            arithmetic="exact rational conditional bound on returned bits"
            if bound is not None
            else "exact algebra, floating diagnostics only",
            reason=None,
        )


def refusal(checker, error):
    return dict(
        checker=checker,
        citation=[],
        generated=False,
        accepted=False,
        executed_binding=None,
        runtime=None,
        trust=[],
        premises=[],
        arithmetic=None,
        reason=f"Unsupported (whole request): {error}",
    )


def dedicated(plan, case):
    require = lean.Guarantee.BOUND if case.name in BOUND_REQUESTS else lean.Guarantee.EXACT
    try:
        checked = lean.check(plan, lean_root=LEAN, require=require)
    except Unsupported as exc:
        if case.name != LARGE:
            raise
        yield refusal("LargeDefiniteSolve", exc)
        return
    for i, row in enumerate(execute(checked, case)):
        yield dict(row, certificate=certificate(plan, checked, i))


def selection(case):
    outputs = case.outputs
    try:
        selected = lean.plan(case.query, limits=case.limits, lean_root=LEAN, optimize="joint")
    except Unsupported as exc:
        # One request for the entire tuple. A refusal applies to every requested root.
        for _ in outputs:
            yield refusal("lean.plan", exc)
        return
    if selected.outputs != tuple(range(len(outputs))) or not selected.report.optimal:
        raise ValueError("Incomplete verified selection")
    for row in execute(selected, case):
        yield dict(row, attempts=[a.outcome for a in selected.report.attempts])


def compile_export(proof):
    """Check complete declarations only. Compiling a symbolic gap cannot certify it."""
    return proof.check(LEAN)


def export(plan, count):
    proof = lean.prove(plan)
    accepted = compile_export(proof)
    complete = {c.root: c for c in proof.coverage.end_to_end}
    if proof.coverage.roots != count:
        raise ValueError("Wrong root count")
    for i in range(count):
        cert = complete.get(i)
        gaps = [g for g in proof.gaps if g.root == i]
        reason = [g.reason for g in gaps] + list(proof.missing)
        if bool(cert) == bool(reason):
            raise ValueError("Expected a certificate or a documented gap")
        yield dict(
            checker="lean.prove",
            generated=bool(cert),
            accepted=cert is not None and accepted.get(i) == cert.declaration,
            declaration=cert.declaration if cert else None,
            open_obligations=[g.declaration for g in gaps if g.declaration],
            citation=sorted({s.rule.proof for s in cert.steps if s.rule.proof}) if cert else [],
            plan_references=proof.referenced_theorems,
            source_sha256=sha256(proof.source.encode()).hexdigest(),
            executed_binding=None,
            runtime=None,
            trust=proof.trusted,
            premises=[p.statement for p in cert.premises] if cert else [],
            arithmetic="exact equality" if cert else None,
            bound_export=[type(b).__name__ for b in proof.bounds if b.root == i],
            reason="; ".join(reason) or None,
        )


def axes(case, route, record):
    """The benchmark fixes the request before checking, independently of acceptance."""
    requested = None
    if route != "lean.prove":
        needs_bound = route == "lean.plan" or case in BOUND_REQUESTS
        requested = lean.Guarantee.BOUND if needs_bound else lean.Guarantee.EXACT
    runtime = record["runtime"]
    bound = bool(runtime and runtime.get("bounds"))
    return dict(
        requested_guarantee=requested,
        exact_accepted=record["accepted"] and (route == "lean.prove" or case not in DEFINITE),
        execution_bound=bool(record["executed_binding"]),
        bound_available=bound or bool(record.get("bound_export")),
        bound_established=bound and all(b is not None for b in runtime["bounds"]),
        assumptions=[*record["caller_assumptions"], *record["premises"]],
        tcb_tier="IndependentlyChecked" if record["accepted"] else "Diagnostic",
        fp_profile=f"NumPy {runtime['dtype']}" if runtime else None,
        bound_direction=("upper" if case == "diagonal" else "both") if bound else None,
        exactness="rational on returned bits"
        if bound
        else ("exact algebra" if record["accepted"] else None),
        probability=None,
    )


AXES = (
    "requested_guarantee",
    "exact_accepted",
    "execution_bound",
    "bound_available",
    "bound_established",
    "assumptions",
    "tcb_tier",
    "fp_profile",
    "bound_direction",
    "exactness",
    "probability",
)


def certificate(plan, checked, root):
    """Proof size against the distinct work and the kernel uses it covers.

    The last four entries describe one output: the instructions it needs, those that
    another output needs too, the most reads of one shared matrix and the numbers that
    a call reads again in exact arithmetic.
    """
    program = plan._program
    body = program.body
    count = len(checked.outputs)
    needed = [set(live(body, tuple(r.leaves()))[0]) for r in program.results[:count]]
    others = set().union(*(x for i, x in enumerate(needed) if i != root))
    shared = needed[root] & others
    stored = {v for ins in shared for v in ins.outputs if len(v.shape) == 2}
    return dict(
        source_bytes=len(checked.source.encode()),
        instructions=len(body),
        distinct_operations=len({str(ins.op) for ins in body}),
        factorizations=sum(ins.op in ("lu", "cholesky", "banded_cholesky") for ins in body),
        substitutions=sum(ins.op in ("solve_triangular", "banded_substitution") for ins in body)
        // 2,
        largest_array=max(int(np.prod(v.shape)) for ins in body for v in ins.outputs),
        output_instructions=len(needed[root]),
        shared_instructions=len(shared),
        shared_uses=max((sum(v in ins.inputs for ins in body) for v in stored), default=0),
        rational_entries=checked.rational_entries,
    )


def gaps(record):
    """Separate exact arithmetic, error transfer, numerical premises and trusted translation."""
    cited = record["citation"] if record["accepted"] else []
    return dict(
        exact_arithmetic=[c for c in cited if c not in TRANSFER_ONLY],
        error_transfer=[c for c in cited if c in TRANSFERS],
        numerical_witnesses=record["premises"],
        trusted_lowering=record["trust"],
        open=record["reason"],
    )


def measure():
    rows = []
    with stx.use_backend("numpy"):
        for case in cases():
            outputs = case.outputs
            plan = stx.plan(case.query, limits=case.limits)
            routes = {
                "lean.plan": selection(case),
                "checked": dedicated(plan, case),
                "lean.prove": export(plan, len(outputs)),
            }
            for route, evidence in routes.items():
                for i, (output, record) in enumerate(zip(outputs, evidence, strict=True)):
                    record["caller_assumptions"] = case.assumptions
                    record["gaps"] = gaps(record)
                    rows.append(
                        dict(
                            case=case.name,
                            inputs=case.inputs,
                            max_dense_entries=case.limits.max_dense_entries,
                            request=outputs,
                            output=output,
                            root=i,
                            route=route,
                            objective="joint" if route == "lean.plan" else "forward",
                            derivative_scope="forward only, no reverse proof",
                            **axes(case.name, route, record),
                            **record,
                        )
                    )
    validate(rows)
    return rows


ROW_FIELDS = {
    *AXES,
    "case",
    "inputs",
    "max_dense_entries",
    "request",
    "output",
    "root",
    "route",
    "objective",
    "derivative_scope",
    "caller_assumptions",
    "checker",
    "citation",
    "generated",
    "accepted",
    "executed_binding",
    "runtime",
    "trust",
    "premises",
    "arithmetic",
    "reason",
    "gaps",
}
EXPORT_FIELDS = {
    "declaration",
    "open_obligations",
    "plan_references",
    "bound_export",
    "source_sha256",
}


def validate_fields(row):
    expected = ROW_FIELDS.copy()
    if row["route"] == "lean.prove":
        expected.update(EXPORT_FIELDS)
    elif row["accepted"]:
        expected.add("source_sha256")
        if row["route"] == "checked":
            expected.add("certificate")
        if row["route"] == "lean.plan":
            expected.add("attempts")
    if set(row) != expected:
        raise ValueError(f"Unexpected or missing evidence fields: {sorted(expected ^ row.keys())}")


def validate_enclosure(record):
    expected = {f.name for f in fields(lean.Enclosure)}
    if not isinstance(record, dict) or set(record) != expected:
        raise ValueError("Wrong fields for Enclosure")
    sides = record["lower"], record["upper"]
    if not all(isinstance(x, (Fraction, str, int)) for x in sides):
        raise ValueError("Expected both sides as exact numbers")
    if not 0 <= Fraction(sides[0]) <= Fraction(sides[1]):
        raise ValueError("Expected ordered, nonnegative sides")
    if record["tcb_tier"] != "IndependentlyChecked":
        raise ValueError("A diagnostic number is no bound")


def validate_bound(record, kind, *, output=True):
    expected = {f.name for f in fields(kind)}
    if kind is lean.Enclosure:
        return validate_enclosure(record)
    if kind is lean.SolveErrors:
        if not isinstance(record, dict) or set(record) != expected:
            raise ValueError("Wrong fields for SolveErrors")
        for name in ("residual", "forward", "backward"):
            validate_enclosure(record[name])
        return None
    if kind is lean.ColumnBounds:
        expected |= {"forward_squared", "forward_squared_exact"}
    if not isinstance(record, dict) or set(record) != expected:
        raise ValueError(f"Wrong fields for {kind.__name__}")
    magnitudes = (
        (
            "joint_backward",
            "residual_squared",
            "inverse_norm",
            "forward_squared",
            "forward_squared_exact",
            "componentwise_backward",
        )
        if kind is lean.ColumnBounds
        else ("norm_upper", "local_error", "error", *(("direct_error",) if output else ()))
    )
    for name in magnitudes:
        value = record[name]
        if not isinstance(value, (Fraction, str, int)) or Fraction(value) < 0:
            raise ValueError(f"Expected an exact nonnegative magnitude for {name}")
    if kind is lean.ColumnBounds:
        squares = sum(Fraction(e) ** 2 for e in record["row_errors"])
        if (
            not squares
            == Fraction(record["forward_squared_exact"])
            <= Fraction(record["forward_squared"])
        ):
            raise ValueError("The exact forward error contradicts its rows or its bound")
    elif not output:
        if record["direct_error"] is not None:
            raise ValueError("Only an output is compared with the query")
    elif Fraction(record["direct_error"]) > Fraction(record["error"]):
        raise ValueError("The direct error exceeds its propagated bound")
    for operand in record.get("operands", ()):
        validate_bound(operand, lean.ProductBound, output=False)


def validate(rows):
    with stx.use_backend("numpy"):
        requests = {case.name: case.outputs for case in cases()}
    if requests != BASELINE:
        raise ValueError("Wrong evidence requests")
    expected = {
        (case, i, output, route)
        for case, outputs in requests.items()
        for i, output in enumerate(outputs)
        for route in ROUTES
    }
    for row in rows:
        case, i, route = row["case"], row["root"], row["route"]
        key = case, i, row["output"], route
        if type(i) is not int or key not in expected:
            raise ValueError(f"Duplicate or unexpected row {key}")
        expected.remove(key)
        if tuple(row["request"]) != requests[case]:
            raise ValueError(f"Wrong request {key}")
        required = (
            (route == "checked" and case != LARGE)
            or case == "diagonal"
            or (route == "lean.plan" and case in BOUNDED)
            or (route == "lean.prove" and case == "actions" and i == 0)
        )
        accepted = row["accepted"]
        if route == "lean.plan":
            checker = "VerifiedPlan" if accepted else "lean.plan"
        elif route == "lean.prove":
            checker = "lean.prove"
        elif case == "diagonal":
            checker = "CheckedPlan"
        elif case == "actions":
            checker = "CheckedActions"
        elif case == "Gram":
            checker = "CheckedGramSolve"
        elif case in DEFINITE:
            checker = "CheckedDefiniteSolve"
        elif case == LARGE:
            checker = "LargeDefiniteSolve"
        elif case == "block":
            checker = "CheckedBlockSolve"
        elif case == "mixed":
            checker = "CheckedMixedPlan"
        elif case in PENCIL_WORK:
            checker = "CheckedKronecker" + ("Solve" if row["output"] == "solve" else "Action")
        else:
            checker = "CheckedWoodburyPair" if len(BASELINE[case]) == 2 else "CheckedWoodburySolve"
        if row["checker"] != checker:
            raise ValueError(f"Wrong checker {key}")
        if case == LARGE and route != "lean.prove":
            reason = row["reason"] or ""
            if (
                accepted
                or not reason.startswith("Unsupported (whole request): ")
                or "only Diagnostic evidence" not in reason
                or "beyond the exact checks" not in reason
            ):
                raise ValueError(f"Expected a diagnostic refusal beyond the size limit {key}")
        if required and not accepted:
            raise ValueError(f"Lost ca243bb proof {key}")
        if accepted != row["generated"] or accepted == bool(row["reason"]):
            raise ValueError(f"Inconsistent proof {key}")
        if not accepted and route == "lean.plan" and not row["reason"].startswith("Unsupported"):
            raise ValueError(f"Unexpected selection failure {key}")
        executed = accepted and route != "lean.prove"
        if bool(row["executed_binding"]) != executed or (row["runtime"] is not None) != executed:
            raise ValueError(f"Wrong execution route {key}")
        validate_fields(row)
        if route == "checked" and accepted:
            size = row["certificate"]
            if not 0 < size["distinct_operations"] <= size["instructions"] < size["source_bytes"]:
                raise ValueError(f"Wrong certificate size {key}")
            if case == "block" and (size["factorizations"], size["substitutions"]) != (2, 5):
                raise ValueError(f"Block solve must share two factorizations {key}")
            if case == "Gram" or case in DEFINITE:
                if (size["factorizations"], size["substitutions"]) != (1, 1):
                    raise ValueError(f"Expected one factor and one pair of substitutions {key}")
                if size["rational_entries"] != (16 if case == "Gram" else 12):
                    raise ValueError(f"Expected every solution entry to be checked {key}")
            if case == "mixed":
                if (size["factorizations"], size["substitutions"]) != (1, 1):
                    raise ValueError(f"Wrong factorizations of the mixed plan {key}")
                # Both outputs and both regions of the solve read one register.
                if size["shared_uses"] != 4 or not size["rational_entries"]:
                    raise ValueError(f"Wrong uses of the shared contraction {key}")
                # The assembled contraction has 120 entries.
                if size["largest_array"] >= 120:
                    raise ValueError(f"Formed the Kronecker product {key}")
            if case in PENCIL_WORK:
                if (size["factorizations"], size["substitutions"]) != PENCIL_WORK[case]:
                    raise ValueError(f"Wrong factorizations of the pencil {key}")
                # The smallest coefficient here has 36 entries. No step may store it.
                if size["largest_array"] > 32:
                    raise ValueError(f"Formed the Kronecker pencil {key}")
        if route == "lean.prove":
            if row["declaration"] != (f"plan_certificate_{i}" if accepted else None):
                raise ValueError(f"Wrong root declaration {key}")
            if case == "diagonal" and row["bound_export"] != [
                DIAGONAL_EVIDENCE[row["output"]][2].__name__
            ]:
                raise ValueError(f"Wrong bound obligation {key}")
        if executed:
            runtime = row["runtime"]
            if case in BOUNDED:
                if not runtime.get("bounds"):
                    raise ValueError(f"Missing bound {key}")
                citations, kind = bound_evidence(case, row["output"])
                if row["citation"] != list(citations):
                    raise ValueError(f"Wrong citation {key}")
                for j, bound in enumerate(runtime["bounds"]):
                    validate_bound(bound, kind)
                    if "column" in bound and bound["column"] != j:
                        raise ValueError(f"Wrong bound column {key}")
                if len(runtime["bounds"]) != np.size(runtime["status"]):
                    raise ValueError(f"Wrong column count {key}")
            if case == "pivoted":
                np.testing.assert_array_equal(runtime["status"], [0, 2, 0])
            elif case == "update":
                # This residual is sensitive to the BLAS implementation.
                if len(runtime["status"]) != 3 or set(runtime["status"]) - {0, 2}:
                    raise ValueError("Unexpected standalone solve status")
            elif np.any(runtime["status"]):
                raise ValueError(f"Unexpected runtime failure {key}")
            allowed = {"status", "axes", "finite", "dtype", "shape"}
            if row["output"] == "solve":
                allowed.update({"backward_error", "residual_norm", "rhs_norm"})
            if case in BOUNDED:
                allowed.add("bounds")
            if set(runtime) != allowed:
                raise ValueError(f"Unexpected or missing runtime fields {key}")
        for field, value in axes(case, route, row).items():
            if row[field] != value or (isinstance(value, bool) and row[field] is not value):
                raise ValueError(f"Inconsistent {field} for {key}")
        if accepted and not row["trust"]:
            raise ValueError(f"Missing trust for {key}")
        if row["gaps"] != gaps(row):
            raise ValueError(f"Inconsistent gaps {key}")
        if executed and row["requested_guarantee"] == "bound" and not row["bound_established"]:
            raise ValueError(f"Unfulfilled bound request for {key}")
    if expected:
        raise ValueError(f"Missing rows {sorted(expected)}")


def describe_bound(b):
    if "forward_squared" in b:
        return f"forward² = {b['forward_squared_exact']} ≤ {b['forward_squared']}"
    if "direct_error" in b:
        return f"error = {b['direct_error']} ≤ {b['error']}"
    b = b.get("forward", b)
    return f"{b['lower']} ≤ error ≤ {b['upper']}"


def markdown(rows):
    lines = [
        "# Verification evidence for ca243bb workloads",
        "",
        "Each row covers one requested output on one route. All inputs are NumPy float64. "
        "Joint prices reverse work. All proofs cover only the forward computation.",
        "",
        "Generated and accepted refer to complete proofs. Binding identifies the frozen "
        "execution in JSON. Status 0 means OK and 2 means unresolved. An em dash means "
        "no applicable observation. A proof may cover the response to a failed column. "
        "An offline bound obligation is available for audit only. Established means "
        "the runtime checker confirmed every column in this sample.",
        "",
        "Case | Root | Output | Route | Checker | Generated | Accepted | Bound SSA | "
        "Status | Error evidence or gap | " + " | ".join((*AXES, "trust")),
        "|".join(["---"] * (11 + len(AXES))),
    ]
    for row in rows:
        run = row["runtime"]
        detail = row["reason"] or row["arithmetic"]
        if run and "bounds" in run:
            detail += (
                " (" + ", ".join(describe_bound(b) for b in run["bounds"] if b is not None) + ")"
            )
        if run and "residual_norm" in run:
            detail += f" (residual norms {run['residual_norm']})"
        cells = [
            row["case"],
            row["root"],
            row["output"],
            row["route"],
            row["checker"],
            row["generated"],
            row["accepted"],
            bool(row["executed_binding"]),
            run["status"] if run else "—",
            detail,
            *(row[key] if row[key] is not None else "—" for key in (*AXES, "trust")),
        ]
        lines.append(" | ".join(str(x).replace("|", r"\|").replace("\n", " ") for x in cells))
    lines.extend(
        [
            "",
            "## Inputs and caller assumptions",
            "",
            "Solve uses DX=B, (D+UW)X=B or [[A,B],[C,D]]X=R. The inverse product is diag((DE)⁻¹). "
            "Each pair shares its coefficient and has max_dense_entries=4, "
            "as do both standalone Woodbury solves. The block solve has "
            "max_dense_entries=16. Each Kronecker pencil has max_dense_entries equal to its "
            "largest factor. The mixed case returns one contraction and its solution with a "
            "block diagonal matrix. The Gram solve uses D + UUᵀ with max_dense_entries=4. "
            "Dense and banded definite solves bound the returned values without proving "
            "exact agreement. The large system exceeds the product limit.",
            "",
        ]
    )
    for name in BASELINE:
        row = next(r for r in rows if r["case"] == name)
        lines.append(
            f"- **{name}** {row['inputs']}. Caller promises "
            + (", ".join(row["caller_assumptions"]) or "none")
            + "."
        )
    lines.extend(
        [
            "",
            "The JSON records citations, exact rational bounds, premises, diagnostics "
            "and trust assumptions per row. Its gaps separate exact arithmetic, error "
            "transfer to the returned numbers, numerical witnesses and trusted lowering. "
            "Checked rows record the certificate size with "
            "the instructions, factorizations and substitutions it covers, the "
            "entries of the largest array the program stores, the instructions and uses "
            "shared with another output, and the numbers read again in exact arithmetic. "
            "Generic plan references are scoped to the "
            "whole export. A bound obligation alone supplies no runtime bound. "
            "Woodbury, block and Kronecker solves assume exact kernel equations on success. "
            "So does the agreement of the mixed solve, but not its error bound. "
            "Floating residuals give no rounding proof.",
            "",
        ]
    )
    return "\n".join(lines)


def artifacts(rows):
    return {
        "verification.json": json.dumps(
            rows, indent=2, ensure_ascii=False, allow_nan=False, default=str
        )
        + "\n",
        "verification.md": markdown(rows),
    }


def check(directory, measured):
    # Exact replay also rejects duplicate JSON keys, score fields and stale Markdown.
    for name, expected in artifacts(measured).items():
        if (directory / name).read_bytes() != expected.encode():
            raise ValueError(f"{name} differs from fresh per-output measurements")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    rows = measure()
    if args.check:
        check(args.directory, rows)
    else:
        args.directory.mkdir(parents=True, exist_ok=True)
        for name, content in artifacts(rows).items():
            (args.directory / name).write_bytes(content.encode())
    print(f"{len(rows)} evidence rows")
