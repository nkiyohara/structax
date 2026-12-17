"""Bind planner promises to root inputs and track erased cancellation subjects."""

from functools import cached_property
from itertools import islice
from math import prod

from ...algebra import TensorNetwork, TensorNode
from ...errors import Unsupported
from ...ir import Value
from ...ir.layout import layout_key
from ...operators import operators_in
from ...planner.goals import query_leaves
from ...planner.report import locations, questions
from ._manifest import Premise
from ._matrix import _matrix
from ._tensor import _matrix_entries, _Scalar


def _property_statement(matrix, prop):
    match prop.name:
        case "isometric":
            return f"{matrix}ᴴ * {matrix} = 1"
        case "unitary":
            return f"{matrix}ᴴ * {matrix} = 1 ∧ {matrix} * {matrix}ᴴ = 1"
        case "hermitian" | "symmetric" | "skew_hermitian":
            transpose = "ᵀ" if prop.name == "symmetric" else "ᴴ"
            sign = "-" if prop.name == "skew_hermitian" else ""
            return f"{matrix}{transpose} = {sign}{matrix}"
        case "normal":
            return f"{matrix}ᴴ * {matrix} = {matrix} * {matrix}ᴴ"
        case "positive_definite" | "positive_semidefinite":
            predicate = "PosDef" if prop.name == "positive_definite" else "PosSemidef"
            return f"Matrix.{predicate} {matrix}"
        case "invertible":
            return f"IsUnit {matrix}"
        case "full_column_rank":
            return f"Function.Injective (Matrix.mulVec {matrix})"
        case "full_row_rank":
            return f"Function.Surjective (Matrix.mulVec {matrix})"
        case _:
            raise Unsupported(f"no Lean premise for planner property {prop.name}")


def _subject_matrix(subject, context):
    if isinstance(subject, TensorNode):
        value = subject.value
        if isinstance(value, Value):
            shape = (subject.signature.outputs.size, subject.signature.inputs.size)
            tensor = context.resolve(value).reshape(shape)
        else:
            tensor = _matrix_entries(value, context.resolve, context.nonzero)
    else:
        tensor = _matrix_entries(subject, context.resolve, context.nonzero)
    if prod(tensor.shape) > 256:
        raise Unsupported("the premise matrix exceeds the coordinate proof size limit")
    m, n = tensor.shape

    def entry(i: int, j: int) -> str:
        scalar = tensor.at((i, j))
        if not isinstance(scalar, _Scalar):
            raise Unsupported("the premise matrix has an entry without a scalar term")
        return scalar.text

    rows = ("![" + ", ".join(entry(i, j) for j in range(n)) + "]" for i in range(m))
    return f"(Matrix.of ![{', '.join(rows)}] : {_matrix(tensor.shape)})"


class _PlanPremises:
    def __init__(self, plan):
        self.plan = plan
        # These are the path/property pairs appended to plan.relied_on during
        # canonicalization. Order follows traversal of the original query tree.
        records = iter(plan._cancellations)
        self.cancellations = []
        for query in query_leaves(plan._layout.tree):
            count = sum(
                len(coeff.cancellations)
                for op in operators_in(query)
                if isinstance(op, TensorNetwork)
                for coeff in op._coefficients
            )
            self.cancellations.append(tuple(islice(records, count)))
        if next(records, None) is not None:
            raise ValueError("canonical cancellations do not match the plan's root traversal")

    @cached_property
    def reported(self):
        return self.plan.relied_on

    @cached_property
    def locations(self):
        return locations(self.plan._assembled.graph)

    @cached_property
    def paths(self):
        return tuple(path for _, _, path, _ in questions(self.plan._assembled.graph))

    @cached_property
    def subject_roots(self):
        # The planner reports a shared subject at its first path. Every root
        # using that subject must still quantify its promise.
        roots: dict[object, set[str]] = {}
        for path, subject in self.locations.items():
            for root in self.paths:
                if path == root or path.startswith((root + ".", root + "[")):
                    roots.setdefault(layout_key(subject), set()).add(root)
        return roots

    def bind(self, context, index, candidates):
        pairs = []
        if any(c.relied_on for c in candidates):
            root = self.paths[index]
            for path, prop in self.reported:
                subject = self.locations.get(path)
                if subject is not None and root in self.subject_roots.get(layout_key(subject), ()):
                    matrix = _subject_matrix(subject, context)
                    pairs.append((path, prop, matrix))
                elif path == root or path.startswith((root + ".", root + "[")):
                    raise Unsupported(f"no retained premise subject for {path} {prop.name}")
                elif path.startswith("M") or path.startswith("method"):
                    raise Unsupported(f"unbound method premise for {path} {prop.name}")

        for i, ((path, prop), _) in enumerate(self.cancellations[index]):
            # The generator and its shape have been erased. State the actual
            # law abstractly and leave its binding to the original input open.
            m, n, matrix = f"rows{i}", f"cols{i}", f"cancelled{i}"
            context.variables[n] = "ℕ"
            if prop.name == "unitary":
                m = n
            else:
                context.variables[m] = "ℕ"
            context.variables[matrix] = f"Matrix (Fin {m}) (Fin {n}) 𝕜"
            pairs.append((path, prop, matrix))

        for path, prop, matrix in pairs:
            statement = _property_statement(matrix, prop)
            context.premises[path, prop] = Premise(
                f"h_{prop.name}_{len(context.premises)}",
                statement,
                f"{path} {prop.name}",
                "A property relied on by the plan, with no runtime verification.",
            )
