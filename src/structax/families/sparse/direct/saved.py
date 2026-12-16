"""Check the symbolic records of a loaded plan against the patterns of its query.

A checkpoint stores level schedules, factor patterns and orderings next to the sparse
operators they came from. Running a plan compares only the query with its saved
structure, so a schedule for another pattern would give a wrong answer. Repeat the
symbolic analysis and compare. This builds no layout and no index table.
"""

from dataclasses import fields, is_dataclass

from ....errors import Unsupported
from ....ir import Instruction
from ....ir.layout import InputSlot
from .analysis import SparseTriangular, StaticSparse, _inverse_order, _pattern, analyze_sparse
from .factor import _ldlt_analysis, _lu_pattern, _SparsePermutation, _substitution_pattern
from .selected_inverse import _selected_pattern, _SelectedSparseTriangular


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
        for a in self.triangles:
            try:
                rows, _, ptr, _ = _selected_pattern(a.rows, a.cols, a.shape[0])
            except Unsupported:
                continue
            if key == (rows, ptr):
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


def _matrix_inputs(program):
    """The program inputs that the matrix entries of each scheduled kernel depend on."""

    def visit(block, known):
        for ins in block.body:
            reads = frozenset()
            for child in ins.blocks():
                reads = reads.union(*(known.get(v, ()) for v in getattr(child, "captures", ())))
            values = [v for v in ins.inputs if not hasattr(v, "body")]
            reads = reads.union(*(known.get(v, ()) for v in values))
            for child in ins.blocks():
                # Each argument of a nested block can come from any operand of its caller.
                yield from visit(child, {**known, **dict.fromkeys(_arguments(child), reads)})
            if "schedule" in dict(ins.static):
                yield ins, known.get(ins.inputs[0], frozenset())
            known.update(dict.fromkeys(ins.outputs, reads))

    yield from visit(program, {v: frozenset({i}) for i, v in enumerate(program.inputs)})


def _arguments(block):
    return getattr(block, "params", None) or getattr(block, "inputs", ())


def check_saved_patterns(structure, program, records):
    """Refuse a loaded plan whose sparse records do not follow from its own operators."""
    instructions = [
        r for r in records if isinstance(r, Instruction) and "schedule" in dict(r.static)
    ]
    orders = [r for r in records if isinstance(r, _SparsePermutation)]
    selected = [r for r in records if isinstance(r, _SelectedSparseTriangular)]
    if not (instructions or orders or selected):
        return
    given = tuple(_walk(structure, (StaticSparse, SparseTriangular)))
    matrices = [r for r in given if isinstance(r, StaticSparse)]
    triangles = [r for r in given if isinstance(r, SparseTriangular)]
    known = {(a.rows, a.cols) for a in matrices}
    # Rules assemble products and sums into new sparse matrices, and preconditioners and
    # QR factorizations add triangles. No input holds those patterns.
    assembled = [r for r in records if type(r) is StaticSparse and (r.rows, r.cols) not in known]
    patterns = _Patterns((*matrices, *assembled), triangles)
    if any((a.rows, a.cols) not in patterns.factors for a in selected):
        raise ValueError("A saved selected inverse does not match its factor pattern")
    derived = [
        r
        for r in records
        if type(r) is SparseTriangular and (r.rows, r.cols) not in patterns.factors
    ]
    patterns.add_triangles(derived)
    for instruction in instructions:
        if not patterns.admits(instruction):
            raise ValueError(f"A saved schedule of {instruction.op} does not match its pattern")
    saved = {a.order for a in _walk(structure, _SparsePermutation)}
    for order in {a.order for a in orders} - patterns.orders - saved:
        if order != tuple(range(len(order))):
            raise ValueError("A saved sparse ordering does not match its pattern")
    # Two matrices of one plan can have patterns of equal size. Separate them by the
    # program inputs that hold their entries.
    local = {}
    for instruction, inputs in _matrix_inputs(program):
        if inputs not in local:
            own = [a for a in given if isinstance(a.values, InputSlot) and a.values.index in inputs]
            local[inputs] = _Patterns(
                (*(a for a in own if isinstance(a, StaticSparse)), *assembled),
                (*(a for a in own if isinstance(a, SparseTriangular)), *derived),
            )
        if not local[inputs].admits(instruction):
            raise ValueError(f"A saved schedule of {instruction.op} belongs to another matrix")
