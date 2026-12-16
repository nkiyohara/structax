"""Check the symbolic records of a loaded plan against the patterns of its query.

A checkpoint stores level schedules, factor patterns and orderings next to the sparse
operators they came from. Running a plan compares only the query with its saved
structure, so a schedule for another pattern would give a wrong answer. Repeat the
symbolic analysis and compare.

Two matrices of one plan can have patterns of equal size and even share one array of
values, and the two directions of a solve differ only in their options. The saved
instructions therefore prove nothing about each other. Each one is derived again from the
operator of the selected rule that emitted it.
"""

from collections import Counter
from dataclasses import fields, is_dataclass
from itertools import accumulate

from ....errors import Unsupported
from ....ir import Instruction
from ....ir.program import instructions
from .analysis import SparseTriangular, StaticSparse, _inverse_order, _pattern, analyze_sparse
from .factor import (
    SparseQR,
    _ldlt_analysis,
    _lu_pattern,
    _SparsePermutation,
    _substitution_pattern,
)
from .kernels import KERNELS
from .selected_inverse import _SelectedSparseTriangular

_KERNELS = frozenset(KERNELS.specs)
_RECURRENCES = _KERNELS - {"_sparse_indices"}
_OPERATORS = StaticSparse, SparseTriangular, SparseQR, _SparsePermutation


def _walk(value, kinds):
    if isinstance(value, kinds):
        yield value
    if isinstance(value, dict):
        value = tuple(value.values())
    if isinstance(value, (tuple, list, set, frozenset)):
        for part in value:
            yield from _walk(part, kinds)
    elif is_dataclass(value) and not isinstance(value, type):
        for f in fields(value):
            yield from _walk(getattr(value, f.name, None), kinds)


class _Patterns:
    """Everything that the symbolic analysis of a set of sparse operators can produce."""

    def __init__(self, matrices, triangles):
        self.eliminations = {"cholesky": set(), "ldlt": set(), "lu": set()}
        self.orders = set()
        self.factors = set()
        self.substitutions = set()
        self.triangles = []
        for a in matrices:
            self._add_matrix(a)
        self.add_triangles(triangles)

    def add_triangles(self, triangles):
        for a in triangles:
            self.triangles.append(a)
            self._add_factor(a.rows, a.cols, a.shape[0])

    def _add_matrix(self, a):
        n = a.size[0]
        if n != a.size[1]:
            return

        def general():
            rows, cols = _pattern(a)
            return _lu_pattern(n, rows, cols, a.ordering, a.max_nnz)

        routes = {
            "cholesky": lambda: (analyze_sparse(a),),
            "ldlt": lambda: (_ldlt_analysis(a),),
            "lu": general,
        }
        for kind, route in routes.items():
            try:
                *orders, analysis = route()
            except Unsupported:
                # The fill limit refuses this factorization, so no plan can contain it.
                continue
            self.eliminations[kind].add((analysis.rows, analysis.column_ptr))
            for order in orders or (analysis.permutation,):
                self.orders |= {order, tuple(_inverse_order(order))}
            self._add_factor(analysis.rows, analysis.cols, n)

    def _add_factor(self, rows, cols, n):
        if (rows, cols) in self.factors:
            return
        self.factors |= {(rows, cols), (cols, rows)}
        for i, j in ((rows, cols), (cols, rows)):
            _, later, _, ptr = _substitution_pattern(i, j, n)
            self.substitutions.add((later, ptr, all(r >= c for r, c in zip(i, j))))

    def _selects(self, key):
        if any(key in patterns for patterns in self.eliminations.values()):
            return True
        # The rule needs a filled pattern, which the index tables of a schedule check again.
        for a in self.triangles:
            pairs = sorted(zip(a.cols, a.rows, strict=True))
            counts = Counter(a.cols)
            ptr = tuple(accumulate((counts[j] for j in range(a.shape[0])), initial=0))
            if key == (tuple(i for _, i in pairs), ptr):
                return True
        return False

    def admits(self, instruction):
        options = dict(instruction.static)
        schedule = options["schedule"]
        if instruction.op == "_sparse_substitute":
            key = schedule.cols, schedule.ptr, schedule.lower
            # A diagonal pattern has the same schedule in both directions.
            return schedule.lower == options["lower"] and (
                key in self.substitutions
                or not schedule.cols
                and (*key[:2], not schedule.lower) in self.substitutions
            )
        key = schedule.rows, schedule.ptr
        if instruction.op == "_sparse_eliminate":
            return key in self.eliminations.get(options["kind"], ())
        return self._selects(key)


def _recurrences(body):
    """The instructions that run over a symbolic pattern, also those inside loops."""
    for instruction in instructions(body):
        if instruction.op in _RECURRENCES:
            yield instruction


def _mismatch(candidate, patterns):
    """Say what differs in a body that its rule does not give."""
    own = tuple(_walk(candidate.operator, (StaticSparse, SparseTriangular)))
    local = _Patterns(
        [a for a in own if isinstance(a, StaticSparse)],
        [a for a in own if isinstance(a, SparseTriangular)],
    )
    for instruction in _recurrences(candidate.body):
        if "schedule" in dict(instruction.static) and not local.admits(instruction):
            other = patterns.admits(instruction)
            reason = "belongs to another matrix" if other else "does not match its pattern"
            return f"A saved schedule of {instruction.op} {reason}"
    name = "a stored form" if candidate.rule is None else candidate.rule.name
    return f"The saved instructions of {name} do not follow from its operator"


def _check_candidates(assembled, patterns, gives, reproduces):
    """Derive every sparse instruction again from the operator its rule was applied to.

    The trace of the rule fixes the direction, the unit diagonal, the conjugation, the
    factorization kind, the index vectors and the schedule. Reading any of these from the
    saved body would let a body and a program with the same error confirm each other.
    """
    for candidate in assembled.choice.values():
        recurrences = any(True for _ in _recurrences(candidate.body))
        if not recurrences and not any(True for _ in _walk(candidate.operator, _OPERATORS)):
            continue
        given = gives(candidate)
        if given is False or given is None and recurrences:
            raise ValueError(_mismatch(candidate, patterns))
    # The program holds its own instructions. Only a new assembly of the selected rules
    # tells what each of them must be.
    if not reproduces():
        raise ValueError("A saved sparse program does not match its rules")


def check_saved_patterns(structure, assembled, records, gives, reproduces):
    """Refuse a loaded plan whose sparse records do not follow from its own operators."""
    indexed = any(isinstance(r, Instruction) and r.op in _KERNELS for r in records)
    orders = [r for r in records if isinstance(r, _SparsePermutation)]
    selected = [r for r in records if isinstance(r, _SelectedSparseTriangular)]
    if not (indexed or orders or selected):
        return
    given = tuple(_walk(structure, (StaticSparse, SparseTriangular)))
    matrices = [r for r in given if isinstance(r, StaticSparse)]
    triangles = [r for r in given if isinstance(r, SparseTriangular)]
    known = {(a.rows, a.cols) for a in matrices}
    # Rules assemble products and sums into new sparse matrices, and preconditioners and
    # QR factorizations add triangles. No input holds those patterns.
    derived = [r for r in records if type(r) is StaticSparse and (r.rows, r.cols) not in known]
    patterns = _Patterns((*matrices, *derived), triangles)
    if any((a.rows, a.cols) not in patterns.factors for a in selected):
        raise ValueError("A saved selected inverse does not match its factor pattern")
    patterns.add_triangles(
        [
            r
            for r in records
            if type(r) is SparseTriangular and (r.rows, r.cols) not in patterns.factors
        ]
    )
    saved = {a.order for a in _walk(structure, _SparsePermutation)}
    for order in {a.order for a in orders} - patterns.orders - saved:
        if order != tuple(range(len(order))):
            raise ValueError("A saved sparse ordering does not match its pattern")
    _check_candidates(assembled, patterns, gives, reproduces)
