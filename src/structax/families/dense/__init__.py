"""Paid dense factorizations. Each output provider owns its representation."""

from typing import Any

from ... import checks, kernels
from ...algebra import TensorNetwork
from ...checks import resolved
from ...ir import guard, require, verify_promise
from ...ir.trace import current
from ...kernels import Kernels
from ...operators import Dense, Operator, Product, dense
from ...properties import full_column_rank, full_row_rank, hermitian, positive_definite
from ...queries import Apply, TensorEntries
from ...result import Status
from ...rules import forms as factored_forms
from ...rules.codecs import Codecs
from ...rules.core import factorization, fusion, reduction
from ..diagonal import diag
from ..orthonormal import orthonormal, right_singular_vectors
from ..permutation import pivot_permutation
from ..triangular import packed_lu, triangular
from . import refinement, updates


def _hermitian_pairs(entries):
    """Compare adjoint entries on their own scale so large diagonals cannot mask skew."""
    magnitude = kernels.component_abs(entries)
    scale = kernels.maximum(magnitude, magnitude.T)
    # Cancellation can leave a tiny residual on just one side. Take roots
    # before multiplying so the diagonal product need not be representable.
    roots = kernels.sqrt(kernels.abs(kernels.diagonal(entries)))
    scale = kernels.maximum(scale, roots[:, None] * roots[None, :])
    error = kernels.component_abs(entries - kernels.conj(entries).T)
    return kernels.all(error <= checks.structure_tolerance(entries.shape[0], entries.dtype) * scale)


@factorization(
    factored_forms.sqrt_factor,
    when=(hermitian, positive_definite),
    proof="Structax.Dense.cholesky",
    gauge="lower-positive-diagonal",
    forms=factored_forms.stored_matrix,
    reference="Golub & Van Loan, Matrix Computations, 4th ed., §4.2",
)
def cholesky(a: Operator, stored: Any) -> Operator:
    """A = L Lᴴ with L lower triangular. For finite input, a breakdown refutes positive
    definiteness given that A is Hermitian. The factorization uses the lower triangle."""
    (form,) = stored
    (matrix,) = factored_forms.dense.parts(form)
    entries = matrix.matrix
    lower = kernels.cholesky(entries)
    finite = kernels.all(kernels.isfinite(entries))
    valid = verify_promise(positive_definite, a, kernels.all(kernels.isfinite(lower)))
    status = kernels.where(finite, valid, int(Status.UNRESOLVED))
    congruent = isinstance(a, Product) and factored_forms.congruent_product(a) is not None
    check_pairs = congruent or (isinstance(a, TensorNetwork) and bool(a._entrywise_operands))
    if check_pairs:
        # Cholesky reads one triangle, even for a product with promised inputs.
        symmetry = verify_promise(hermitian, a, _hermitian_pairs(entries) | ~finite)
        status = kernels.maximum(status, symmetry)
    if congruent and int(entries.shape[0]):
        # A singular Gram matrix can acquire a small positive pivot from
        # roundoff. Compare squared pivots on the original diagonal scale.
        pivots = kernels.real(kernels.diagonal(lower))
        scale = kernels.abs(kernels.diagonal(entries))
        status = kernels.maximum(status, require(resolved(pivots * pivots, scale)))
    factor = triangular(guard(lower, status))
    return matrix.in_orientation(factor @ factor.H)


@factorization(
    factored_forms.solvable,
    where=lambda a: int(a.shape[0]) == int(a.shape[1]),
    forms=factored_forms.stored_matrix,
    proof="Structax.Dense.lu",
    gauge="partial-pivoting-unit-lower",
    reference="Golub & Van Loan, §3.4",
)
def lu(a: Operator, stored: Any) -> Operator:
    """A = P L U with partial pivoting, for a square matrix.

    One witness P, L, U serves every substitution and the determinant:
    `Structax.IR.Factorization.solve` and `det_eq` read it separately from each use.
    The solve gathers rows by Pᵀ. `Structax.IR.PivotedSolve.solve` derives
    the unpermuted equation from Pᵀ A = L U and both substitution equations
    for one RHS column, using the same bijection for the matrix and RHS.
    """
    (form,) = stored
    (matrix,) = factored_forms.dense.parts(form)
    packed, pivots = kernels.lu(matrix.matrix)
    packed = guard(packed, require(kernels.all(kernels.isfinite(packed))))
    row_permutation = pivot_permutation(pivots)
    lower, upper = packed_lu(packed)
    factors = row_permutation.T @ lower @ upper
    return matrix.in_orientation(factors)


@factorization(
    factored_forms.eigen,
    when=hermitian,
    forms=factored_forms.stored_matrix,
    proof="Structax.Dense.eigh",
    reference="Golub & Van Loan, §8",
)
def eigh(a: Operator, stored: Any) -> Operator:
    """A = Q Λ Qᴴ with Q unitary and Λ real, reading the lower triangle only."""
    (matrix,) = factored_forms.dense.parts(stored[0])
    entries = matrix.matrix
    values, vectors = kernels.eigh(entries)
    valid = kernels.all(kernels.isfinite(values)) & kernels.all(kernels.isfinite(vectors))
    promises = ()
    if isinstance(a, TensorNetwork):
        finite = kernels.all(kernels.isfinite(entries))
        promises = (verify_promise(hermitian, a, checks.hermitian(entries) | ~finite),)
        valid = valid & finite
    status = require(valid)
    basis = orthonormal(guard(vectors, status, *promises))
    return matrix.in_orientation(basis @ diag(guard(values, status, *promises)) @ basis.H)


@factorization(
    factored_forms.isometric,
    where=lambda a: int(a.shape[0]) >= int(a.shape[1]),
    when=full_column_rank,
    forms=factored_forms.stored_matrix,
    proof="Structax.Dense.qr",
    reference="Golub & Van Loan, §5.2",
)
def qr(a: Operator, stored: Any) -> Operator:
    """A = Q R with Q of orthonormal columns and R upper triangular, for a tall matrix of
    full column rank."""
    (matrix,) = factored_forms.dense.parts(stored[0])
    return _qr(matrix.in_orientation(matrix.matrix))


@factorization(
    factored_forms.isometric,
    where=lambda a: int(a.shape[0]) <= int(a.shape[1]),
    when=full_row_rank,
    forms=factored_forms.stored_matrix,
    proof="Structax.Dense.lq",
)
def lq(a: Operator, stored: Any) -> Operator:
    """A = L Qᴴ with L lower triangular and Q of orthonormal columns, for a wide matrix of
    full row rank."""
    (matrix,) = factored_forms.dense.parts(stored[0])
    adjoint = matrix.H
    return _qr(adjoint.in_orientation(adjoint.matrix)).H


def _qr(matrix):
    q, r = kernels.qr(matrix)
    valid = require(kernels.all(kernels.isfinite(q)) & kernels.all(kernels.isfinite(r)))
    if int(r.shape[0]):
        valid_rank = require(resolved(kernels.diagonal(r), kernels.max(kernels.abs(r))))
        r = guard(r, valid_rank)
    return orthonormal(guard(q, valid)) @ triangular(r, lower=False)


@factorization(
    factored_forms.isometric,
    forms=factored_forms.stored_matrix,
    proof="Structax.Dense.svd",
    reference="Golub & Van Loan, §8.6",
)
def svd(a: Operator, stored: Any) -> Operator:
    """A = U Σ Vᴴ with U and V of orthonormal columns and Σ diagonal, nonnegative and
    decreasing, for a matrix of any shape and rank."""
    (matrix,) = factored_forms.dense.parts(stored[0])
    u, values, vh = kernels.svd(matrix.matrix)
    valid = require(
        kernels.all(kernels.isfinite(values))
        & kernels.all(kernels.isfinite(u))
        & kernels.all(kernels.isfinite(vh))
    )
    v = right_singular_vectors(vh)
    return matrix.in_orientation(orthonormal(u) @ diag(guard(values, valid)) @ v.H)


def dense_pair(a):
    return (
        len(a.factors) == 2
        and all(isinstance(f, Dense) for f in a.factors)
        and a.dtype.kind in "fc"
        and all(f.dtype == a.dtype and not f.stored_statuses for f in a.factors)
    )


@factorization(
    Product,
    gives=factored_forms.dense,
    where=dense_pair,
    materializes_dense=True,
    shares=True,
    theorem="Structax.Protocols.entries_product",
)
def form_dense_product(a: Product):
    """Store the matrix product once for every use of this form."""
    left, right = a.factors
    return dense(left.in_orientation(left.matrix) @ right.in_orientation(right.matrix), *a.promises)


@reduction(
    Apply,
    where=dense_pair,
    forms=lambda a: (factored_forms.dense.of(a),),
    batchable=True,
    shares=True,
    theorem="Structax.Closure.mul_mulVec",
)
def apply_shared_product(a: Product, forms, vector):
    """Apply the retained matrix to each RHS with its own status."""
    return forms[0].matvec(vector)


def vector_chain(network):
    """Read a plain two-matrix subchain with one free and one contracted end."""
    if (
        len(network.nodes) != 3
        or len(network.output_ports) != 1
        or network.input_ports
        or network._coefficients
        or network.coefficient != 1
        or network.promises
        or any(w.weight is not None for w in network.wires)
        or any(
            node.conjugated or node.properties or isinstance(node.value, Operator)
            for node in network.nodes
        )
    ):
        return None
    (port,) = network.output_ports
    remaining = list(network.nodes)
    factors = []
    visited = {port}
    for _ in range(2):
        candidates = [n for n in remaining if port in n.ports]
        if len(candidates) != 1 or len(candidates[0].ports) != 2:
            return None
        node = candidates[0]
        remaining.remove(node)
        if node.ports[0] == port:
            factors.append(dense(node.value))
            port = node.ports[1]
        else:
            factors.append(dense(node.value).T)
            port = node.ports[0]
        if port in visited:
            return None
        visited.add(port)
    (last,) = remaining
    pair = Product(tuple(factors))
    if last.ports == (port,) and dense_pair(pair) and last.value.dtype == pair.dtype:
        return pair, last.value
    return None


@reduction(
    TensorEntries,
    where=lambda a: vector_chain(a) is not None,
    forms=lambda a: (factored_forms.dense.of(vector_chain(a)[0]),),
    shares=True,
    theorem="Structax.Hypergraph.monoidal_interchange",
)
def apply_shared_contraction(a: TensorNetwork, forms):
    """Contract the two common matrix generators before the varying vector."""
    return forms[0].matvec(vector_chain(a)[1])


def _rhs_groups(queries, identify):
    # Stacking is dominated by separate products under the FLOP/storage
    # objective. It can win when a target prices latency or memory traffic.
    if current().limits.cost_model is None:
        return
    groups = {}
    for q in queries:
        if not (
            isinstance(q, Apply)
            and q.method is None
            and isinstance(q.operator, Product)
            and dense_pair(q.operator)
            and not q.operator.promises
            and not any(f.promises for f in q.operator.factors)
            and not isinstance(q.vector, Operator)
            and len(q.vector.shape) == 1
            and q.vector.dtype == q.operator.dtype
        ):
            continue
        groups.setdefault(identify(q.operator), (q.operator, []))[1].append(q)
    for op, group in groups.values():
        if len(group) > 1:
            yield op, group


@fusion(_rhs_groups, theorem="Structax.Krylov.shared_action")
def stacked_product(a: Product, queries):
    """Apply the factors to a block of columns and project each independent result."""
    left, right = a.factors
    rhs = kernels.stack(tuple(q.vector for q in queries), axis=1)
    result = left.matvec(right.matvec(rhs))
    for j in range(len(queries)):
        yield result[:, j]


FACTORIZATIONS = (
    qr,
    lq,
    svd,
    cholesky,
    lu,
    eigh,
    form_dense_product,
    apply_shared_product,
    apply_shared_contraction,
    stacked_product,
)


RULES = FACTORIZATIONS + updates.rules + refinement.rules
KERNELS = Kernels()
# Dense is a base storage record, including for low-rank factors.
CODECS = Codecs()
