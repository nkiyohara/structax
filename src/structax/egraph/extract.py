"""Joint selection of equivalent expressions and contraction paths for a set of roots."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field, replace
from math import ceil, log2, prod

from ..algebra.spokes import sequential_normal
from ..errors import PlanningError, SearchBudgetExceeded
from ..kernels.cost import Work
from ..limits import Limits
from .contraction import (
    ContractionTree,
    _atom_value,
    _Cost,
    _dense,
    _diagonal,
    _materialize,
    _step,
    _Value,
    contraction_paths,
    price,
)
from .graph import (
    AtomNode,
    DirectSumNode,
    ENode,
    FactoredNode,
    FunctionNode,
    HypergraphNode,
    InverseNode,
    QueryNode,
    SumNode,
    children,
)


@dataclass(frozen=True)
class _Choice:
    node: ENode
    strategy: str
    value: _Value
    setup: _Cost = _Cost()
    tree: ContractionTree | None = None
    checks: _Cost = _Cost()


@dataclass
class ExtractedPlan:
    roots: tuple[int, ...]
    chosen: dict[int, ENode]
    strategies: dict[int, str]
    contraction_trees: dict[int, ContractionTree]
    total_work: Work
    shared_eclasses: frozenset[int]
    local_work: dict[int, Work]
    peak_formation: int
    estimated_cost: object
    _numerical_work: dict[int, Work] = field(default_factory=dict, repr=False)
    _check_work: Work = field(default_factory=Work, repr=False)
    _check: bool = True
    _working_dtype: str | None = None
    _output_dtypes: dict = field(default_factory=dict)

    def explain(self):
        lines = ["Roots " + ", ".join(f"%{i}" for i in self.roots)]
        for i, node in self.chosen.items():
            deps = ", ".join(f"%{j}" for j in children(node))
            shared = " [shared]" if i in self.shared_eclasses else ""
            tree = self.contraction_trees.get(i)
            detail = f"  {tree.explain()}, peak {tree.peak} entries" if tree else ""
            lines.append(f"%{i} = {self.strategies[i]}({deps}){shared}{detail}")
        lines.append(
            f"Total: {self.total_work.flops} multiply-adds, "
            f"{self.total_work.memory} stored entries, depth {self.total_work.depth}"
        )
        return "\n".join(lines)


@dataclass
class _Search:
    graph: object
    limits: Limits
    target: object
    form: int
    check: bool
    paths: dict = field(default_factory=dict)

    def feasible(self, c):
        return (
            c.form <= self.form
            and (self.limits.memory is None or c.memory <= self.limits.memory)
            and (self.limits.flops is None or c.flops <= self.limits.flops)
        )

    def score(self, c):
        return price(
            c.flops,
            c.traffic,
            c.depth,
            self.limits,
            self.target,
            kernel_flops=(("contraction", c.contraction), ("other", c.flops - c.contraction)),
        )

    def options(self, i, node, args):
        g = self.graph
        s = g[i].signature
        m, n = s.cod.size, s.dom.size
        sigs = tuple(g[j].signature for j in children(node))

        def choose(label, value, setup=_Cost(), tree=None, checks=_Cost()):
            return _Choice(node, label, value, setup, tree, checks)

        match node:
            case AtomNode():
                yield choose(node.kind, _atom_value(node))
            case HypergraphNode():
                if node.permutation_axes is not None:
                    step = _step(0, m, m)
                    yield choose(
                        "boundary permutation", _Value(step, step, _Cost(), permutation=True)
                    )
                if node.spokes and all(v.dense for v in args):
                    rank = node.wire_axes[node.spokes.center].size
                    exposed = node.spokes.rows is None or node.spokes.cols is None
                    work = m * n if exposed else rank * (m + n)
                    step = _step(2 * work, m + n + rank, work + m + n)
                    row_entries = (
                        rank * m
                        if node.spokes.rows is not None
                        and (len(node.spokes.rows) != 1 or node.wire_weights[node.spokes.center])
                        else 0
                    )
                    col_entries = (
                        rank * n
                        if node.spokes.cols is not None and len(node.spokes.cols) != 1
                        else 0
                    )
                    side_entries = 0 if exposed else row_entries + col_entries
                    entries = m * n + side_entries
                    formation = _step(
                        m * n if exposed else rank * m * n + side_entries,
                        entries,
                        entries,
                        form=max(m * n, row_entries, col_entries) if not exposed else m * n,
                    )
                    yield choose("spider action", _Value(step, spokes=True, formation=formation))
                    if len(node.ports) > 2 or (exposed and len(node.ports) > 1):
                        return
                operands = tuple(zip(sigs, args, strict=True))
                for action in (False, True):
                    key = node, action, args
                    if key not in self.paths:
                        self.paths[key] = contraction_paths(
                            node,
                            self.limits,
                            self.target,
                            action=action,
                            form_limit=self.form,
                            operands=operands,
                        )
                    for t in self.paths[key]:
                        c = _Cost(t.flops, t.memory, t.depth, t.traffic, t.formed, t.flops)
                        if action:
                            yield choose("matrix-free contraction", _Value(c), tree=t)
                        else:
                            yield choose("contract", _dense(m, n), c, t)
            case SumNode() | DirectSumNode():
                k = len(args)
                if isinstance(node, SumNode) and all(v.diagonal for v in args) and m == n:
                    yield choose("diagonal sum", _diagonal(n), _step(k * n, n, k * n))
                step = sum((v.apply for v in args), _Cost()) + _step(k * m, m, k * m)
                if s.dom.axes:
                    yield choose(
                        "sum action" if isinstance(node, SumNode) else "direct sum", _Value(step)
                    )
                if all(v.dense for v in args):
                    yield choose(
                        "sum" if isinstance(node, SumNode) else "direct sum array",
                        _dense(m, n),
                        _step(k * m * n, m * n, k * m * n, form=m * n if s.dom.axes else 0),
                    )
            case InverseNode():
                (a,) = args
                if a.diagonal:
                    yield choose(
                        "diagonal inverse", replace(_diagonal(n), forward=a.apply), _step(n, n, n)
                    )
                if a.solve is not None:
                    yield choose("inverse action", _Value(a.solve, a.apply, forward=a.apply))
                prep = _materialize(a, s, self.limits)
                if prep is not None:
                    yield choose(
                        "dense inverse",
                        replace(_dense(n, n), forward=a.apply),
                        prep + _step(2 * n**3, n * n, n * n, form=n * n),
                    )
            case FunctionNode():
                (a,) = args
                if a.diagonal:
                    yield choose(node.name, _diagonal(n), _step(n, n, n))
                prep = _materialize(a, s, self.limits)
                if prep is not None:
                    yield choose(
                        node.name, _dense(n, n), prep + _step(3 * n**3, n * n, n * n, form=n * n)
                    )
            case FactoredNode(form=f):
                yield from self.factored(node, f, args, s, sigs, choose)
            case QueryNode():
                yield from self.query(node, args, s, sigs, choose)

    def factored(self, node, f, args, s, sigs, choose):
        m, n = s.cod.size, s.dom.size
        if f in ("spider_normal", "spider_norm", "spider_trace", "spider_variance"):
            if not args[0].spokes:
                return
            layout = next(
                h
                for h in self.graph[node.parts[0]].nodes
                if isinstance(h, HypergraphNode) and h.spokes
            )
            rank = layout.wire_axes[layout.spokes.center].size
            mode_sum = sum(
                a.size for j, a in enumerate(layout.wire_axes) if j != layout.spokes.center
            )
            if f == "spider_variance":
                if not args[1].diagonal:
                    return
                work = sum((v.apply.repeat(rank) for v in args[2:]), _Cost())
                work += _step(rank * (m + mode_sum), rank * mode_sum + m, rank * mode_sum)
                if self.graph[node.parts[1]].facts.identity and layout.spokes.cols is None:
                    yield choose(
                        "spider row norms", _dense(m, n), _step(rank * mode_sum, m, rank * mode_sum)
                    )
                else:
                    yield choose(f, _dense(m, n), work)
            else:
                work = _step(rank**2 * mode_sum, rank**2, rank * mode_sum)
                if f == "spider_normal":
                    if layout.spokes.rows is None or (
                        layout.spokes.cols is None
                        and sequential_normal(rank, layout.signature.cod.shape)
                    ):
                        yield choose(f, _Value(args[0].apply.repeat(2)))
                    else:
                        yield choose(f, _Value(args[0].apply), work)
                else:
                    yield choose(f, _dense(m, n), work)
            return
        if f == "checked_identity":
            yield choose(f, _diagonal(n), _step(2 * n, n, 2 * n))
        elif f == "sample_update":
            if not args[0].diagonal or len(args) != 4:
                return
            u, v = (_materialize(args[j], sigs[j], self.limits) for j in (1, 2))
            if u is None or v is None:
                return
            rank = sigs[1].dom.size
            thin = m * rank
            yield choose(
                f,
                _dense(m, n),
                u
                + v
                + _step(
                    5 * thin * rank + 3 * thin * n,
                    4 * thin + rank * rank + m * n,
                    4 * thin,
                    form=max(thin, rank * rank),
                ),
            )
        elif f == "scale":
            yield choose(f, _Value(args[1].apply + _step(m, m, m)))
        elif f in ("reshape", "with_status"):
            yield choose(f, args[0])
        elif f in ("real", "imag"):
            prep = _materialize(args[0], sigs[0], self.limits)
            if prep is not None:
                yield choose(f, _dense(m, n), prep + _step(m * n, m * n, m * n, form=m * n))
        elif f == "quadratic":
            yield choose(f, _dense(m, n), _step(sigs[0].cod.size * n, n, sigs[0].cod.size * n))
        elif f in ("cholesky", "lu", "qr", "schur", "eigh"):
            prep = _materialize(args[0], s, self.limits)
            if prep is None:
                return
            setup = _step(
                m * n * min(m, n) // (3 if f == "cholesky" else 1), m * n, m * n, form=m * n
            )
            if s.cod != s.dom:
                yield choose(f, _Value(_step(m * n, m, m * n + n)), prep + setup)
                return
            step = _step(n * n, n, n * n + n)
            yield choose(
                f,
                _Value(
                    args[0].apply, step, _step(n, 2, n), bound=args[0].bound or _dense(m, n).bound
                ),
                prep + setup,
            )
        elif f == "fourier_spectrum":
            yield choose(f, _diagonal(n), _step(n * max(1, ceil(log2(max(n, 1)))), n, n))
        elif f in ("basis", "fft_diag"):
            q, a = args
            # Q* reads the same coefficients as Q; rectangular Q* writes its domain.
            inner = sigs[0].dom.size
            adjoint = _Cost(q.apply.flops, inner, q.apply.depth, q.apply.traffic, q.apply.form)
            square = self.graph[node.parts[0]].facts.unitary
            yield choose(
                f,
                _Value(
                    adjoint + a.apply + q.apply,
                    adjoint + a.solve + q.apply if square and a.solve is not None else None,
                    a.determinant if square else None,
                    forward=adjoint + a.forward + q.apply if a.forward is not None else None,
                ),
            )
        elif f == "product":
            if all(v.diagonal for v in args):
                yield choose(
                    "diagonal product", _diagonal(n), _step(len(args) * n, n, len(args) * n)
                )
            yield choose(f, _Value(sum((v.apply for v in args), _Cost())))
        elif f == "kron_parts":

            def axis_work(attr):
                total = _Cost()
                width = n
                for a, sig in zip(args, sigs, strict=True):
                    cost = getattr(a, attr)
                    if cost is None:
                        return None
                    columns = width // max(sig.dom.size, 1)
                    total += cost.repeat(columns)
                    width = columns * sig.cod.size
                return total

            yield choose(
                f, _Value(axis_work("apply"), axis_work("solve"), forward=axis_work("forward"))
            )
        elif f == "permuted_kron":
            yield choose(f, args[0])
        elif f == "solve_columns":
            solver, rhs = args
            if solver.solve is not None:
                if rhs.spokes:
                    yield choose("solve after action", _Value(rhs.apply + solver.solve))
                    return
                prep = _materialize(rhs, s, self.limits)
                if prep is not None:
                    cost = solver.solve.repeat(n)
                    yield choose(
                        f,
                        _dense(m, n),
                        prep
                        + _Cost(
                            cost.flops,
                            cost.memory,
                            cost.depth,
                            cost.traffic,
                            m * n,
                            cost.contraction,
                        ),
                    )
        elif f == "capacitance":
            v, x = args
            if x.dense:
                cost = v.apply.repeat(n) + _step(n, n * n, n * n, form=n * n)
                yield choose("I + V X", _dense(n, n), cost)
            else:
                cost = (x.apply + v.apply).repeat(n) + _step(n, n * n, n * n, form=n * n)
                yield choose("stream capacitance columns", _dense(n, n), cost)
        elif f == "woodbury":
            base, x, c, v = args
            if base.solve is not None and c.solve is not None:
                act = base.solve + v.apply + c.solve + x.apply + _step(n, n, 2 * n)
                yield choose(
                    f, _Value(act, forward=base.apply + v.apply + x.apply + _step(n, n, 2 * n))
                )
        elif f in ("sylvester_schur", "shifted_kron_schur"):
            offset = 1 if f == "sylvester_schur" else 2
            # Apply axis Schur vectors and perform multi-index triangular substitution.
            cost = sum(
                (
                    a.apply.repeat(n // max(1, sg.dom.size))
                    for a, sg in zip(args[offset:], sigs[offset:], strict=True)
                ),
                _Cost(),
            )
            substitution = (
                n * sum(sg.dom.size for sg in sigs[offset:])
                if offset == 1
                else prod(sg.dom.size * (sg.dom.size + 1) // 2 for sg in sigs[offset:])
            )
            step = cost + cost + _step(substitution, n, n)
            yield choose(f, _Value(step, step, _step(len(args) * n, 2, n)))
        elif f == "inverse_diagonal" and args[0].solve is not None:
            if self.limits.column_loops is None or m <= self.limits.column_loops:
                yield choose(f, _dense(m, 1), args[0].solve.repeat(m) + _step(0, m, m))
        elif f in (
            "slogdet_lemma",
            "logdet_lemma",
            "kron_slogdet",
            "kron_logdet",
            "eigenvalue_products",
        ):
            yield choose(f, _dense(m, n), _step(len(args) * m, m, sum(sg.cod.size for sg in sigs)))
        elif f == "tucker":
            core, *factors = sigs
            width = core.cod.size
            apply = _materialize(args[0], core, self.limits)
            if apply is None:
                return
            for value, sig in zip(args[1:], factors, strict=True):
                width //= max(1, sig.dom.size)
                apply += value.apply.repeat(width)
                width *= sig.cod.size
            verification = _Cost()
            if self.check and all(v.equation for v in args[1:]):
                # Reconstruct the two mode products and compare their coordinates.
                verification = apply.repeat(2) + _step(12 * m * n, 3 * m * n, 4 * m * n)
            yield choose(f, _Value(apply), checks=verification)

    def query(self, node, args, s, sigs, choose):
        op = args[0]
        sig = sigs[0]
        n = sig.dom.size
        k = node.kind
        method = node.method
        result = _dense(s.cod.size, s.dom.size)
        if method not in (None, "factored", "cg", "gmres"):
            return
        if k in ("solve", "apply"):
            rhs = _materialize(args[1], sigs[1], self.limits)
            if rhs is None:
                return
            columns = sigs[1].dom.size
            forward = op.apply if k == "solve" else op.forward
            verification = _Cost()
            if self.check and forward is not None:
                # Forward evaluation and scaled norms of image, solution, RHS and residual.
                verification = (forward + _step(16 * n, 4 * n, 6 * n)).repeat(columns)
                if k == "solve" and op.bound is not None:
                    verification += op.bound
                result = replace(result, equation=True)
            if method in (None, "factored"):
                cost = op.apply if k == "apply" else op.solve
                if cost is not None:
                    setup = rhs + cost.repeat(columns)
                    yield choose(
                        k if method is None else k + " (" + method + ")",
                        result,
                        setup,
                        checks=verification,
                    )
            if k == "solve" and method != "factored":
                pd = self.graph[node.operands[0]].facts.positive_definite
                for alg in ("cg", "gmres") if pd else ("gmres",):
                    if method not in (None, alg):
                        continue
                    # Full dimension in exact arithmetic, including the GMRES Krylov basis.
                    extra = (
                        _step(8 * n, 4 * n, 10 * n).repeat(n)
                        if alg == "cg"
                        else _step(5 * n**3 + 8 * n**2, n * (n + 1), 5 * n**3)
                    )
                    # The Krylov solver also applies A once to certify its final iterate.
                    setup = rhs + (op.apply.repeat(n + 1) + extra + _step(4 * n, n, n)).repeat(
                        columns
                    )
                    yield choose(
                        alg,
                        result,
                        setup + _Cost(form=s.cod.size * columns if s.dom.axes else 0),
                        checks=verification,
                    )
            return
        if method in ("cg", "gmres"):
            return
        if k == "logdet" and not self.graph[node.operands[0]].facts.positive_definite:
            if op.diagonal:
                yield choose("positive diagonal logdet", result, _step(3 * n, n, n))
            else:
                prep = _materialize(op, sig, self.limits)
                if prep is not None:
                    yield choose(
                        "Cholesky logdet", result, prep + _step(n**3, n * n, n * n, form=n * n)
                    )
            return
        if k in ("logdet", "slogdet") and op.determinant is not None:
            yield choose(k, result, op.determinant)
            return
        if method == "factored":
            return
        if op.permutation and k in ("diagonal", "offset_diagonal", "trace", "eigvals"):
            yield choose("permutation " + k, result, _step(n, n, n))
            return
        if k in ("diagonal", "trace", "eigvals") and op.diagonal:
            yield choose(k, result, _step(n, s.cod.size, n))
            return
        prep = _materialize(op, sig, self.limits)
        if prep is None:
            return
        if k == "contract":
            yield choose(k, result, prep)
        elif k in ("trace", "diagonal", "offset_diagonal"):
            yield choose(k, result, prep + _step(n, s.cod.size, n))
        elif k in ("logdet", "slogdet", "eigvals", "sample"):
            label = (
                "Hermitian eigvals"
                if k == "eigvals" and self.graph[node.operands[0]].facts.hermitian
                else k
            )
            yield choose(label, result, prep + _step(n**3, n * n, n * n, form=n * n))


def extract(egraph, roots, limits=Limits(), target=None, *, check=True):
    """Enumerate acyclic assignments with a single representation per reachable class.

    The numeric search includes contraction frontiers. A bounded search that
    cannot certify the optimum reports exhaustion rather than returning its incumbent.
    """
    egraph.rebuild()
    roots = tuple(egraph.find(i) for i in ((roots,) if isinstance(roots, int) else roots))
    reachable = set()
    todo = list(roots)
    stored = []
    while todo:
        i = todo.pop()
        if i in reachable:
            continue
        reachable.add(i)
        for node in egraph[i].nodes:
            todo.extend(children(node))
            if isinstance(node, AtomNode):
                n, m = node.signature.dom.size, node.signature.cod.size
                stored.append(
                    dict(node.meta).get(
                        "storage_entries",
                        n * m
                        if node.kind in ("dense", "orthonormal", "unitary", "triangular")
                        else max(m, n),
                    )
                )
            if isinstance(node, HypergraphNode):
                stored.extend(
                    a.size
                    for a, w in zip(node.wire_axes, node.wire_weights, strict=True)
                    if w is not None
                )
    requested_roots = set(roots)
    pending = list(roots)
    while pending:
        for node in egraph[pending.pop()].nodes:
            if (
                isinstance(node, FactoredNode)
                and node.form == "with_status"
                and node.parts[0] not in requested_roots
            ):
                requested_roots.add(node.parts[0])
                pending.append(node.parts[0])
    operators = set(requested_roots)
    for i in requested_roots:
        operators.update(n.operands[0] for n in egraph[i].nodes if isinstance(n, QueryNode))
    dimension = max(
        (max(egraph[i].signature.cod.size, egraph[i].signature.dom.size) for i in operators),
        default=0,
    )
    # A contract root explicitly requests every output entry. The implicit
    # formation allowance includes this output; an explicit limit still wins.
    requested = [
        egraph[i].signature.cod.size * egraph[i].signature.dom.size
        for i in requested_roots
        if any(isinstance(n, QueryNode) and n.kind == "contract" for n in egraph[i].nodes)
    ]
    form = limits.form if limits.form is not None else max([dimension, *stored, *requested])
    search = _Search(egraph, limits, target, form, check)
    best = None
    visited = 0
    # The agenda holds (pending postorder visits, immutable assignment, setup cost).
    # Ancestors belong to a visit, so sibling queries can share a completed class.
    agenda = [([(i, None, frozenset()) for i in reversed(roots)], {}, _Cost())]
    while agenda:
        pending, chosen, cost = agenda.pop()
        if best and search.score(cost) >= best[0]:
            continue
        while pending and pending[-1][0] in chosen:
            pending = pending[:-1]
        if not pending:
            best = search.score(cost), cost, chosen
            continue
        i, node, path = pending[-1]
        rest = pending[:-1]
        if node is None:
            if i in path:
                continue
            ancestors = path | {i}
            for candidate in sorted(egraph[i].nodes, key=repr, reverse=True):
                deps = [(j, None, ancestors) for j in reversed(children(candidate))]
                agenda.append(([*rest, (i, candidate, path), *deps], chosen, cost))
            continue
        args = tuple(chosen[j].value for j in children(node))
        for choice in search.options(i, node, args):
            visited += 1
            if visited > limits.budget:
                raise SearchBudgetExceeded(
                    "joint extraction",
                    "DAG assignments",
                    ("search budget exhausted",),
                    ("Raise Limits.budget.",),
                )
            if i in roots:
                count = egraph[i].signature.cod.size * egraph[i].signature.dom.size
                choice = replace(choice, checks=choice.checks + _step(2 * count, count, count))
            total = cost + choice.setup + choice.checks
            if search.feasible(total):
                agenda.append((rest, chosen | {i: choice}, total))

    if best is None:
        raise PlanningError(
            "joint extraction",
            "e-graph roots",
            ("no feasible acyclic assignment",),
            ("Raise Limits or add a structured representation.",),
        )
    score, total, choices = best
    uses = Counter(roots)
    for c in choices.values():
        uses.update(children(c.node))
    return ExtractedPlan(
        roots,
        {i: c.node for i, c in choices.items()},
        {i: c.strategy for i, c in choices.items()},
        {i: c.tree for i, c in choices.items() if c.tree},
        total.work,
        frozenset(i for i, n in uses.items() if n > 1),
        {i: (c.setup + c.checks).work for i, c in choices.items()},
        total.form,
        score,
        {i: c.setup.work for i, c in choices.items()},
        sum((c.checks.work for c in choices.values()), Work()),
        check,
        limits.working_dtype,
    )
