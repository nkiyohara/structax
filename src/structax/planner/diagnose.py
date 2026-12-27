"""Explaining why there is no plan."""

from collections import deque
from dataclasses import dataclass, fields, replace
from inspect import signature
from math import ceil, prod
from typing import Any

from .. import backends, properties
from ..algebra import TensorNetwork, TensorNode
from ..errors import PlanningError, Unsupported
from ..fields import copy_structure, map_container, map_nodes
from ..ir import Builder, Value
from ..ir.pretty import ProgramPrinter
from ..kernels import Poly
from ..methods import CG, GMRES, MINRES, SLQ, Auto, Method
from ..operators import (
    Operator,
    PositiveScalar,
    coefficient,
    inv,
    inverse_operand,
    operators_in,
)
from ..operators.leaves import matrix_view
from ..properties import Property, assume
from ..queries import Apply, DenseEntries, LogDet, Query, TensorEntries
from ..rules.core import infer
from . import report
from .goals import Answer, Form, Refusal, operand
from .search import search
from .structure import bind_inputs, separate_inputs
from .trials import failed_trial

_MAX_DENSE_REMEDY = 100_000_000
_MAX_REMEDY_TRIALS = 10
_BUDGET_EXHAUSTED = object()
_UNCHANGED = object()
_SOLVER_PRIORITY: dict[type[Method], int] = {CG: 0, MINRES: 1, GMRES: 2}


def derivative_error(graph, reason, *, mode, root=None, works=None):
    """Why no derivative (`mode="reverse"`) or tangent (`"forward"`) could be planned for
    the queries of `graph`, or for `root` alone, and what would work."""
    questions = tuple(report.questions(graph))
    queries = tuple(q for q, *_ in questions)
    if root is not None:
        questions = (questions[root],)
    names = [f"{type(q).__name__}({type(q.operator).__name__})" for q, *_ in questions]
    locations = report.locations(graph)
    for query, _, path, _ in questions:
        descendants = [(p, a) for p, a in locations.items() if p.startswith(path + ".")]
        if not query.operator.variation_basis == "spectral" and any(
            getattr(a, "variation_basis", None) == "spectral" for _, a in descendants
        ):
            reason += (
                "; differentiating a matrix function inside a larger expression needs a saved "
                "unitary eigenbasis or Schur form for its exact Fréchet action"
            )
            break
        with Builder(graph.inputs, default_dtype=graph.default_dtype):
            whole_inverse = inverse_operand(query.operator) is not None
        if whole_inverse:
            continue
        for p, a in descendants:
            parent = p.rpartition(".factors[")[0]
            if (
                getattr(a, "inverse_source", None) is not None
                and getattr(locations.get(parent), "composition", None) is not None
            ):
                reason += (
                    f"; the inverse {p} sits inside a product and its derivative needs the "
                    "saved coefficient forms, or ask for solve(B, …) separately"
                )
                break
        else:
            continue
        break
    if works is not None:
        for query, _, _, _ in questions:
            if isinstance(query, LogDet) and isinstance(query.method, SLQ):
                option = _nested_solve(
                    graph.rules,
                    query.method,
                    lambda method: works(
                        tuple(replace(q, method=method) if q is query else q for q in queries)
                    ),
                )
                if option:
                    reason += f". Try {option}"
                    break
    kind = "tangent" if mode == "forward" else "derivative"
    return Unsupported(f"No admissible {kind} for {', '.join(names)}: {reason}")


def _subject(goal):
    return goal.operators if isinstance(goal, Form) else goal.operator


def _causes(graph, root, *, delegated=False):
    parents = {root: None}
    queue = deque([root])
    deepest = root
    while queue:
        deepest = queue.popleft()
        for refusal in graph.refusals.get(deepest, ()):
            need = refusal.need
            if delegated and not (
                refusal.rule and refusal.rule.method is Method and isinstance(need, Answer)
            ):
                continue
            if need is not None and need not in parents and not graph.candidates.get(need):
                parents[need] = deepest
                queue.append(need)
    return deepest, parents


def _settings(limits, **changes):
    limits = replace(limits, **changes)
    text = ", ".join(
        f"{f.name}={getattr(limits, f.name)!r}"
        for f in fields(limits)
        if getattr(limits, f.name) != f.default
    )
    return f"limits=stx.Limits({text})", limits


def _dense_limit(graph):
    dimension = 0
    for goal, _ in graph.roots:
        operator = goal.operator.structure.tree
        rows, columns = map(int, operator.shape)
        dimension = max(dimension, rows, columns)
        if (
            goal.query is TensorEntries
            or goal.query is DenseEntries
            and any(isinstance(part, TensorNetwork) for part in operators_in(operator))
        ):
            dimension = max(dimension, rows * columns)
    return graph.limits.dense_entry_limit(graph.inputs, dimension=dimension)


def _public_property(prop):
    return getattr(properties, prop.name, None) is prop


def _at_paths(missing, paths, graph):
    declarations: dict[str, dict[Property, None]] = {}
    for subject, props in missing:
        if not props or not all(_public_property(prop) for prop in props):
            return ()
        path = report.path_of(subject, paths)
        if path is None and graph.operator_egraph is not None:
            operator = subject.read()
            if isinstance(operator, Operator):
                # A rule can ask for a promise on a normalized expression. Locate
                # an equivalent original operand before rebuilding the query.
                equivalent = graph.operator_egraph.equivalents(operator)
                path = next(
                    (
                        path
                        for other, _ in equivalent
                        if (
                            path := report.path_of(operand(other, subject.structure.backend), paths)
                        )
                        is not None
                    ),
                    None,
                )
        if path is None:
            return ()
        declarations.setdefault(path, {}).update(dict.fromkeys(props))
    return tuple((path, tuple(props)) for path, props in declarations.items())


def _describe(declarations, display):
    def public_name(prop):
        namespace = "stx.properties" if prop.name in properties.__all__ else "stx"
        return f"{namespace}.{prop.name}"

    return " and ".join(
        f"stx.assume({display[path]}, {', '.join(public_name(p) for p in props)})"
        for path, props in declarations
    )


def _valid_declarations(declarations, operators):
    if not declarations:
        return False
    for path, props in declarations:
        if not isinstance(part := operators.get(path), Operator):
            return False
        try:
            assume(part, *props)
        except ValueError:
            return False
    return True


def _matrix_operands(operators, display=None):
    """Expose the matrix interpretation of a raw rank-two einsum operand to remedy trials."""
    locations = dict(operators)
    for path, node in operators.items():
        if isinstance(node, TensorNode) and isinstance(node.value, Value) and node.value.ndim == 2:
            key = f"stx.dense({path}.value)"
            locations[key] = matrix_view(node.value)
            if display is not None:
                display[key] = f"stx.dense({display[path]}.value)"
    return locations


def _declare_at(node, path, declarations):
    if isinstance(node, TensorNode) and (props := declarations.get(f"stx.dense({path}.value)")):
        matrix = assume(matrix_view(node.value), *props)
        space = node.signature.outputs * node.signature.inputs
        return replace(node, value=matrix, signature=space.split((0,), (1,)))
    if path in declarations:
        node = assume(node, *declarations[path])
    if not any(
        p.removeprefix("stx.dense(").startswith((path + ".", path + "[")) for p in declarations
    ):
        return node
    if isinstance(node, (tuple, list)):
        return map_container(node, lambda i, part: _declare_at(part, f"{path}[{i}]", declarations))
    copy = copy_structure(node)
    for field in fields(node):
        if not field.metadata.get("static"):
            part = _declare_at(getattr(node, field.name), f"{path}.{field.name}", declarations)
            object.__setattr__(copy, field.name, part)
    return copy


@dataclass(frozen=True)
class _RequiredMethod:
    kind: type[Method]
    parameters: tuple[str, ...]

    def describe(self):
        args = ", ".join(f"{name}=..." for name in self.parameters)
        return f"{self.kind._constructor_name()}({args})"


def method_probes(rules, *query_kinds):
    """Representative admissibility probes, or descriptions of required arguments."""
    kinds = dict.fromkeys(
        r.method for r in rules.reductions_for(query_kinds) if r.method not in (None, Method)
    )
    for kind in kinds:
        required = tuple(
            name
            for name, parameter in signature(kind).parameters.items()
            if parameter.default is parameter.empty
        )
        if any(name not in ("num_probes", "k", "key") for name in required):
            yield _RequiredMethod(kind, required)
        else:
            values = {"num_probes": 4, "k": 1, "key": Value((), "key")}
            try:
                yield kind(**{name: values[name] for name in required})
            except (TypeError, ValueError):
                # Extension methods may impose stronger constraints on a probe.
                yield _RequiredMethod(kind, required)


def _nested_solve(rules, estimator, works, *, known_properties=None):
    if estimator is None or not any(f.name == "inner_method" for f in fields(estimator)):
        return None
    if estimator.inner_method is None:
        candidates = (
            m for m in method_probes(rules, Apply) if isinstance(m, Method) and m._solves_system
        )
        for solve in sorted(candidates, key=lambda m: _SOLVER_PRIORITY.get(type(m), 3)):
            if known_properties is not None and not _inner_solver_plausible(
                rules, solve, known_properties
            ):
                continue
            method = replace(estimator, inner_method=solve)
            outcome = works(method)
            if outcome is _BUDGET_EXHAUSTED:
                return None
            if outcome:
                return f"method={method.describe()}"
    return None


def _when_properties(rule) -> tuple[Property, ...] | None:
    when = rule.when
    if not when:
        return ()
    items = (when,) if isinstance(when, Property) else when
    if not isinstance(items, tuple):
        return None
    if all(isinstance(prop, Property) and _public_property(prop) for prop in items):
        return items
    return None


def _rule_subject_type(rule) -> type | None:
    parameters = signature(rule.body).parameters
    if not parameters:
        return None
    annotation = next(iter(parameters.values())).annotation
    return annotation if isinstance(annotation, type) else None


def _inner_solver_plausible(rules, solve, known_properties) -> bool:
    matching = [r for r in rules.reductions_for(Apply) if r.method is type(solve)]
    if not matching:
        return False
    for rule in matching:
        required = _when_properties(rule)
        if required is None or all(prop in known_properties for prop in required):
            return True
    return False


def _failures(graph):
    return (
        refusal
        for goal, refusals in graph.refusals.items()
        if not graph.candidates.get(goal)
        for refusal in refusals
    )


def _formations(graph):
    formations = [r for r in _failures(graph) if r.entries is not None]
    # A contraction can reject all paths before any form producer reports a size.
    limit = _dense_limit(graph)
    for goal, candidates in graph.candidates.items():
        if not candidates and isinstance(goal, Answer) and goal.query is TensorEntries:
            tensor = goal.operator.structure.tree
            if isinstance(tensor, TensorNetwork) and (entries := prod(tensor.tensor_shape)) > limit:
                reason = (
                    f"the tensor has {entries:,} entries; Limits.max_dense_entries is {limit:,}"
                )
                formations.append(Refusal(goal, None, reason, entries=entries))
    return formations


def _hashable(value, backend):
    try:
        hash(value)
    except TypeError:
        return operand(value, backend)
    return value


class _TrialBudget:
    """One deterministic replan budget and request deduplicator for a failed query."""

    def __init__(self, limit: int = _MAX_REMEDY_TRIALS) -> None:
        self.limit = limit
        self.used = 0
        self.truncated = False
        self._cache: dict[tuple, object] = {}

    @property
    def exhausted(self) -> bool:
        return self.used >= self.limit

    def run(self, key: tuple, execute):
        if key in self._cache:
            return self._cache[key]
        if self.used >= self.limit:
            self.truncated = True
            return _BUDGET_EXHAUSTED
        self.used += 1
        result = execute()
        self._cache[key] = result
        return result


def _trial_query(graph, query, *, budget=None, **changes):
    backend = graph.structure.backend
    original = operand(query, backend)

    def execute():
        def update(node):
            if isinstance(node, Query) and operand(node, backend) == original:
                return replace(node, **changes)
            return node

        tree = map_nodes(bind_inputs(graph.structure, graph.inputs), update)
        structure, _ = separate_inputs(tree, backend=backend)
        return failed_trial(graph, structure, graph.limits, expand=search)

    if budget is None:
        return execute() is None
    cache_key = (
        "query",
        original,
        tuple((name, _hashable(value, backend)) for name, value in sorted(changes.items())),
    )
    outcome = budget.run(cache_key, execute)
    return outcome is None


def _key_option(graph, query, failures, *, budget=None):
    if (
        query.method is not None
        and query.key is None
        and any(r.missing_key for r in failures)
        and _trial_query(graph, query, budget=budget, key=Value((), "key"))
    ):
        return f"pass key=<backend key> and keep method={query.method.describe()}"
    return None


def _auto_option(graph, query, call, *, budget=None):
    if (
        query.method is None
        and isinstance(query, Apply)
        and report.solve_source(graph, query) is not None
        and _trial_query(graph, query, budget=budget, method=Auto())
    ):
        return call.remedy("stx.methods.Auto()")
    return None


def _query_options(node, method):
    """Build a probe from the method contract, independent of its display name."""
    options = {"method": method}
    if method is None:
        return options
    if "key" in method.probe_arguments and node.key is None:
        options["key"] = Value((), "key")
    if "k" in method.probe_arguments and hasattr(node, "k") and node.k is None:
        options["k"] = 1
    return options


def _unknown_real_weight(weight) -> bool:
    return (
        not isinstance(weight, PositiveScalar)
        and hasattr(weight, "dtype")
        and weight.dtype.kind in "iuf"
    )


class _RemedySearch:
    """Shared context, deduplicated trial execution, and budget for one failed query."""

    def __init__(self, graph, index, paths, operators, questions, display, budget):
        self.graph = graph
        self.index = index
        self.paths = paths
        self.operators = operators
        self.questions = questions
        self.display = display
        self.budget = budget
        self.query, _, _, self.call = questions[index]
        self.backend = graph.structure.backend
        self.original = operand(self.query, self.backend)
        self.source_queries = {
            operand(q, self.backend): (root, path) for q, root, path, _ in questions
        }
        methods = dict.fromkeys(
            operand(q.method, self.backend) for q, *_ in questions if q.method is not None
        )
        self.method_paths = {
            method: "method" if len(methods) == 1 else f"method[{i}]"
            for i, method in enumerate(methods)
        }
        self.failures = tuple(_failures(graph))
        self.independent_limit: int | None = None
        self._property_memo: dict = {}

    def inferred_properties(self, operator):
        found = set(infer(operator, self.graph.rules, memo=self._property_memo))
        if self.graph.operator_egraph is not None:
            for other, _ in self.graph.operator_egraph.equivalents(operator):
                found.update(infer(other, self.graph.rules, memo=self._property_memo))
        return frozenset(found)

    def try_plan(
        self,
        limits,
        declarations=(),
        method=_UNCHANGED,
        *,
        positive_weights=False,
        key=_UNCHANGED,
    ):
        canonical_declarations = tuple(sorted((path, tuple(props)) for path, props in declarations))
        method_key = _UNCHANGED if method is _UNCHANGED else _hashable(method, self.backend)
        key_marker = _UNCHANGED if key is _UNCHANGED else _hashable(key, self.backend)
        cache_key = (
            "plan",
            limits,
            canonical_declarations,
            method_key,
            positive_weights,
            key_marker,
        )

        def execute():
            changes = dict(declarations)

            def update(node):
                if isinstance(node, Query):
                    source = operand(node, self.backend)
                    options = (
                        _query_options(node, method)
                        if source == self.original and method is not _UNCHANGED
                        else {}
                    )
                    if source == self.original and key is not _UNCHANGED:
                        options["key"] = key
                    if declarations and source in self.source_queries:
                        root, at = self.source_queries[source]
                        updated = _declare_at(root, at, changes)
                        if updated is not root:
                            if isinstance(node, Apply) and coefficient(node.operator) is not None:
                                updated = inv(updated)
                            elif node.operator.inverse_source is not None:
                                target_op: Any = node.operator
                                updated = replace(target_op, operand=updated)
                            options["operator"] = updated
                        if node.method is not None and "method" not in options:
                            at = self.method_paths[operand(node.method, self.backend)]
                            updated = _declare_at(node.method, at, changes)
                            if updated is not node.method:
                                options["method"] = updated
                    return replace(node, **options) if options else node
                if positive_weights and getattr(node, "weighted_terms", None) is not None:
                    return replace(
                        node,
                        weights=tuple(
                            PositiveScalar(w) if _unknown_real_weight(w) else w
                            for w in node.weights
                        ),
                    )
                return node

            tree = bind_inputs(self.graph.structure, self.graph.inputs)
            if method is not _UNCHANGED or changes or positive_weights or key is not _UNCHANGED:
                with Builder(self.graph.inputs, default_dtype=self.graph.default_dtype):
                    tree = map_nodes(tree, update)
            structure, _ = separate_inputs(tree, backend=self.backend)
            return failed_trial(self.graph, structure, limits, expand=search)

        return self.budget.run(cache_key, execute)

    def try_backend(self, name, candidate):
        cache_key = ("backend", name, self.graph.limits, candidate.default_dtype)

        def execute():
            alternate = replace(self.graph.structure, backend=name)
            return failed_trial(
                self.graph,
                alternate,
                self.graph.limits,
                expand=search,
                default_dtype=candidate.default_dtype,
            )

        return self.budget.run(cache_key, execute)


def _auto_remedies(session: _RemedySearch):
    if (
        session.query.method is None
        and isinstance(session.query, Apply)
        and report.solve_source(session.graph, session.query) is not None
        and session.try_plan(session.graph.limits, method=Auto()) is None
    ):
        yield session.call.remedy("stx.methods.Auto()"), ()


def _key_remedies(session: _RemedySearch):
    if (
        session.query.method is not None
        and session.query.key is None
        and any(r.missing_key for r in session.failures)
        and session.try_plan(session.graph.limits, key=Value((), "key")) is None
    ):
        yield f"pass key=<backend key> and keep method={session.query.method.describe()}", ()


def _dense_limit_remedies(
    session: _RemedySearch,
    formation_graph,
    declarations=(),
    method=_UNCHANGED,
    *,
    below=None,
):
    formations = _formations(formation_graph)
    for entries in sorted({r.entries for r in formations}):
        if entries > _MAX_DENSE_REMEDY or below is not None and entries >= below:
            break
        text, limits = _settings(session.graph.limits, max_dense_entries=entries)
        outcome = session.try_plan(limits, declarations, method)
        if outcome is _BUDGET_EXHAUSTED:
            break
        if outcome is None:
            yield text, tuple(r for r in formations if r.entries <= entries)


def _superseded_dense_refusals(session: _RemedySearch, repaired) -> bool:
    """Whether every refusal in `repaired` needs a dense form beaten by `independent_limit`."""
    if session.independent_limit is None or not repaired:
        return False
    dense_limit = _dense_limit(session.graph)
    for refusal in repaired:
        if refusal.rule is None or not callable(refusal.rule.forms):
            return False
        subject = _subject(refusal.goal)
        if isinstance(subject, tuple):
            return False
        operator = subject.read()
        if not isinstance(operator, Operator):
            return False
        try:
            requests = refusal.rule.forms(operator)
        except TypeError:
            return False
        if not requests:
            return False
        blocked_by_dense = False
        for request in requests:
            shape = getattr(request, "shape", None)
            if getattr(shape, "name", None) != "dense":
                continue
            target = getattr(request, "operators", None)
            if not isinstance(target, Operator):
                continue
            entries = int(target.shape[0]) * int(target.shape[1])
            form_goal = Form(shape, operand(target, session.backend))
            if (
                entries > dense_limit
                and entries >= session.independent_limit
                and not session.graph.candidates.get(form_goal)
            ):
                blocked_by_dense = True
                break
        if not blocked_by_dense:
            return False
    return True


def _promise_remedies(session: _RemedySearch):
    groups: dict[tuple, list[Refusal]] = {}
    for refusal in session.failures:
        if refusal.missing:
            groups.setdefault(_at_paths(refusal.missing, session.paths, session.graph), []).append(
                refusal
            )
    for group, repaired in groups.items():
        if not _valid_declarations(group, session.operators):
            continue
        if _superseded_dense_refusals(session, repaired):
            continue
        trial = session.try_plan(session.graph.limits, group)
        if trial is _BUDGET_EXHAUSTED:
            return
        if trial is None:
            yield _describe(group, session.display), repaired
            continue
        yield from (
            (f"{_describe(group, session.display)} and {text}", (*repaired, *formations))
            for text, formations in _dense_limit_remedies(
                session, trial, group, below=session.independent_limit
            )
        )


def _positive_weight_remedies(session: _RemedySearch):
    if not any(
        getattr(a, "weighted_terms", None) is not None and any(map(_unknown_real_weight, a.weights))
        for a in session.operators.values()
    ):
        return
    guidance = "wrap positive scalar weights with stx.positive_scalar(s)"
    outcome = session.try_plan(session.graph.limits, positive_weights=True)
    if outcome is _BUDGET_EXHAUSTED:
        return
    if outcome is None:
        yield guidance, ()
        return
    if (
        isinstance(session.query, Apply)
        and session.try_plan(session.graph.limits, method=CG(), positive_weights=True) is None
    ):
        yield f"{guidance} and use method=stx.methods.CG()", ()


def _alternate_backend_remedies(session: _RemedySearch):
    providers = {
        candidate.name: candidate
        for refusal in session.failures
        if refusal.missing_kernel is not None
        for candidate in backends.providing(refusal.missing_kernel)
    }
    for name, candidate in sorted(providers.items()):
        outcome = session.try_backend(name, candidate)
        if outcome is _BUDGET_EXHAUSTED:
            return
        if outcome is None:
            yield (
                f"pass arrays of the {name} backend",
                [r for r in session.failures if r.missing_kernel in candidate.kernels],
            )


def _redundant_method_remedies(session: _RemedySearch):
    if (
        isinstance(session.query, Apply)
        and session.query.method is not None
        and session.query.method._solves_system
    ):
        with Builder(session.graph.inputs, default_dtype=session.graph.default_dtype):
            no_solve = coefficient(session.query.operator) is None
        if no_solve and session.try_plan(session.graph.limits, method=None) is None:
            yield "leave out method=", ()


def _has_failed_solve(graph) -> bool:
    return any(
        isinstance(goal, Answer) and goal.query is Apply and not graph.candidates.get(goal)
        for goal in graph.refusals
    )


def _nested_solve_remedies(session: _RemedySearch):
    if session.query.method is None or not _has_failed_solve(session.graph):
        return
    known = _inner_operator_properties(session)

    def works(candidate):
        outcome = session.try_plan(session.graph.limits, method=candidate)
        return _BUDGET_EXHAUSTED if outcome is _BUDGET_EXHAUSTED else outcome is None

    option = _nested_solve(session.graph.rules, session.query.method, works, known_properties=known)
    if option:
        yield option, ()


def _inner_operator_properties(session: _RemedySearch):
    with Builder(session.graph.inputs, default_dtype=session.graph.default_dtype):
        inner = inverse_operand(session.query.operator)
    if inner is None:
        return None
    return session.inferred_properties(inner)


def _goal_operators(graph, goal, *, solve_system: bool):
    subject = goal.operator.read()
    if not isinstance(subject, Operator):
        return ()
    candidates = [subject]
    if graph.operator_egraph is not None:
        candidates.extend(other for other, _ in graph.operator_egraph.equivalents(subject))
    if not solve_system:
        return tuple(candidates)
    resolved = []
    with Builder(graph.inputs, default_dtype=graph.default_dtype):
        for candidate in candidates:
            target = coefficient(candidate)
            if target is None:
                continue
            resolved.append(target)
            if graph.operator_egraph is not None:
                resolved.extend(other for other, _ in graph.operator_egraph.equivalents(target))
    return tuple(resolved)


def _matching_method_rules(graph, delegated, method):
    """Reductions for `type(method)` that can structurally match a delegated goal."""
    solve_system = isinstance(method, Method) and method._solves_system
    matched = []
    seen = set()
    for goal in delegated:
        if solve_system and goal.query is not Apply:
            continue
        operators = _goal_operators(graph, goal, solve_system=solve_system)
        if not operators:
            continue
        for rule in graph.rules.reductions_for(goal.query):
            if rule.method is not type(method) or rule in seen:
                continue
            subject_type = _rule_subject_type(rule)
            if subject_type is None or not issubclass(subject_type, Operator):
                seen.add(rule)
                matched.append((rule, operators[0]))
                continue
            for candidate in operators:
                if not isinstance(candidate, subject_type):
                    continue
                if rule.where is not None:
                    try:
                        if not rule.where(candidate):
                            continue
                    except Exception:
                        pass
                seen.add(rule)
                matched.append((rule, candidate))
                break
    return matched


def _krylov_equivalence_key(session: _RemedySearch, method, matched_rules):
    """Group built-in Krylov solvers with identical structural applicability when limits allow."""
    limits = session.graph.limits
    if limits.max_flops is not None or limits.max_stored_entries is not None:
        return None
    if not (
        isinstance(method, Method) and method._solves_system and method._supports_preconditioner
    ):
        return None
    if len(matched_rules) != 1:
        return None
    rule, _ = matched_rules[0]
    if (
        rule.query is not Apply
        or rule.proof is None
        or rule.where is not None
        or rule.forms
        or rule.some
        or _rule_subject_type(rule) is not Operator
    ):
        return None
    required = _when_properties(rule)
    if required is None:
        return None
    return (
        rule.query,
        required,
        method.preconditioner_requirement,
        method.required_dtypes,
        method.probe_arguments,
    )


def _known_missing_declarations(session: _RemedySearch, matched_rules):
    """Return missing `when` declarations if every matching rule is already known to lack them."""
    if not matched_rules:
        return None
    groups = []
    for rule, candidate in matched_rules:
        subject_type = _rule_subject_type(rule)
        if subject_type is None or not issubclass(subject_type, Operator):
            return None
        required = _when_properties(rule)
        if required is None:
            return None
        known = session.inferred_properties(candidate)
        missing = tuple(prop for prop in required if prop not in known)
        if not missing:
            return None
        path = report.path_of(operand(candidate, session.backend), session.paths)
        if path is None:
            return None
        group = ((path, missing),)
        if not _valid_declarations(group, session.operators):
            return None
        if group not in groups:
            groups.append(group)
    return tuple(groups)


def _method_suffix(query, method) -> str:
    required = _query_options(query, method)
    arguments = ", ".join(
        f"{key}=..." if key == "key" else f"{key}={value}"
        for key, value in required.items()
        if key != "method"
    )
    return f", {arguments}" if arguments else ""


def _cg_preconditioner_hints(session: _RemedySearch):
    for path, operator in session.operators.items():
        if isinstance(operator, Operator) and properties.positive_definite in properties.implied(
            operator.properties
        ):
            if hint := operator.preconditioner_hint(session.display[path]):
                yield hint, ()


def _try_method_with_declarations(
    session: _RemedySearch, methods: list[Method], representative: Method, groups
):
    for group in groups:
        if not _valid_declarations(group, session.operators):
            continue
        trial = session.try_plan(session.graph.limits, group, representative)
        if trial is _BUDGET_EXHAUSTED:
            return
        if trial is None:
            for sibling in methods:
                suffix = _method_suffix(session.query, sibling)
                yield (
                    f"{_describe(group, session.display)} with method={sibling.describe()}{suffix}",
                    (),
                )
        else:
            for text, formations in _dense_limit_remedies(
                session, trial, group, representative, below=session.independent_limit
            ):
                for sibling in methods:
                    suffix = _method_suffix(session.query, sibling)
                    yield (
                        f"{_describe(group, session.display)} "
                        f"with method={sibling.describe()}{suffix} and {text}",
                        formations,
                    )


def _method_probe_remedies(session: _RemedySearch):
    _, delegated = _causes(session.graph, session.graph.roots[session.index][0], delegated=True)
    grouped: list[tuple[list[Method], list[tuple]]] = []
    krylov_groups: dict[tuple, int] = {}

    for method in method_probes(session.graph.rules, *(goal.query for goal in delegated)):
        if isinstance(method, _RequiredMethod):
            yield f"consider method={method.describe()} with the required structural arguments", ()
            continue
        if method == session.query.method:
            continue
        matched_rules = _matching_method_rules(session.graph, delegated, method)
        if not matched_rules:
            continue
        key = _krylov_equivalence_key(session, method, matched_rules)
        if key is not None and key in krylov_groups:
            grouped[krylov_groups[key]][0].append(method)
            continue
        if key is not None:
            krylov_groups[key] = len(grouped)
        grouped.append(([method], matched_rules))

    # Evaluate canonical solvers (starting with already-satisfied ones) before specialized ones.
    def order(entry):
        methods, matched_rules = entry
        missing = _known_missing_declarations(session, matched_rules)
        best = min(_SOLVER_PRIORITY.get(type(m), 3) for m in methods)
        return (0 if best < 3 else 1, 1 if missing else 0, best)

    for methods, matched_rules in sorted(grouped, key=order):
        representative = min(methods, key=lambda m: _SOLVER_PRIORITY.get(type(m), 3))
        known_missing = _known_missing_declarations(session, matched_rules)
        if known_missing:
            yield from _try_method_with_declarations(
                session, methods, representative, known_missing
            )
            if session.budget.truncated:
                return
            continue

        failed = session.try_plan(session.graph.limits, method=representative)
        if failed is _BUDGET_EXHAUSTED:
            return
        if failed is None:
            for sibling in methods:
                suffix = _method_suffix(session.query, sibling)
                yield session.call.remedy(sibling.describe(), suffix), ()
                if type(sibling) is CG:
                    yield from _cg_preconditioner_hints(session)
            continue

        suffix = _method_suffix(session.query, representative)
        if _has_failed_solve(failed):
            known = _inner_operator_properties(session)

            def nested_works(candidate):
                outcome = session.try_plan(session.graph.limits, method=candidate)
                return _BUDGET_EXHAUSTED if outcome is _BUDGET_EXHAUSTED else outcome is None

            nested = _nested_solve(
                session.graph.rules, representative, nested_works, known_properties=known
            )
            if nested:
                yield f"{nested}{suffix}", ()
            if session.budget.truncated:
                return

        root, _ = failed.roots[session.index]
        if failed.candidates.get(root):
            continue
        trial_paths = {
            operand(op, session.backend): path
            for path, op in _matrix_operands(report.locations(failed)).items()
        }
        missing_groups = dict.fromkeys(
            _at_paths(r.missing, trial_paths, failed)
            for r in failed.refusals[root]
            if r.missing and r.rule.method is type(representative)
        )
        yield from _try_method_with_declarations(session, methods, representative, missing_groups)
        if session.budget.truncated:
            return


def _remedies(graph, index, paths, operators, questions, display, *, budget=None):
    session = _RemedySearch(
        graph,
        index,
        paths,
        operators,
        questions,
        display,
        budget if budget is not None else _TrialBudget(_MAX_REMEDY_TRIALS),
    )
    yield from _auto_remedies(session)
    found_key = False
    for item in _key_remedies(session):
        found_key = True
        yield item
    if found_key:
        return

    dense = tuple(_dense_limit_remedies(session, graph))
    session.independent_limit = min(
        (max(r.entries for r in group) for _, group in dense), default=None
    )
    yield from _promise_remedies(session)
    yield from _positive_weight_remedies(session)
    yield from dense
    yield from _alternate_backend_remedies(session)
    yield from _redundant_method_remedies(session)
    yield from _nested_solve_remedies(session)
    yield from _method_probe_remedies(session)


def trial_program(graph, compile_program):
    """The `works` callback for `derivative_error`: whether other queries plan in full
    under the rules, limits, backend and default dtype of `graph`, and whether
    `compile_program` then compiles the derivative program that failed."""

    def works(queries):
        structure, _ = separate_inputs(queries, backend=graph.structure.backend)
        return (
            failed_trial(
                graph, structure, graph.limits, expand=search, compile_program=compile_program
            )
            is None
        )

    return works


def _symbols(poly):
    for powers, _ in poly.terms:
        for atom, _ in powers:
            if isinstance(atom, str):
                yield atom
            else:
                yield from _symbols(atom.size)


def planning_error(graph, *, work=None, names=None, context=None):
    """Describe the failed goal or the exceeded cost, with remedies that actually fit."""
    questions = tuple(report.question_calls(graph, names))
    outputs = report.output_keys(graph.structure.tree)
    places = report.locations(graph, original_questions=questions)
    display = {path: report.display_path(path, names) for path in places}
    operators = _matrix_operands(places, display)
    backend = graph.structure.backend
    paths = {operand(a, backend): path for path, a in reversed(operators.items())}
    if work is not None:
        exceeded = {}
        reasons = []
        changes = {}
        equal_axes = []
        for query, op, _, _ in questions:
            if isinstance(query, LogDet) or report.solve_source(graph, query) is not None:
                equal_axes.append(op.shape)
            if isinstance(query, Apply) and isinstance(query.vector, Value):
                equal_axes.append((op.shape[1], query.vector.shape[0]))
        printer = ProgramPrinter(graph.inputs, equal_axes=equal_axes)
        for name, field in (("flops", "max_flops"), ("stored_entries", "max_stored_entries")):
            cost, limit = Poly.constant(getattr(work, name)), getattr(graph.limits, field)
            if limit is not None and cost.value > limit:
                formula = printer.polynomial(cost)
                amount = int(cost.value) if int(cost.value) == cost.value else float(cost.value)
                exceeded[name] = dict(formula=formula, value=amount, limit=limit)
                changes[field] = ceil(cost.value)
                total = f"{round(amount):,}"
                if formula != str(amount):
                    total = f"{formula} = {total}"
                symbols = set(_symbols(cost.substitute(printer.dims)))
                sizes = ", ".join(f"{k} = {n}" for k, n in printer.sizes.items() if k in symbols)
                bindings = f" ({sizes})" if sizes else ""
                reasons.append(
                    f"the plan needs {total} {name.replace('_', ' ')}{bindings}; "
                    f"Limits.max_{name} is {limit:,}"
                )
        option, _ = _settings(graph.limits, **changes)
        budget = _TrialBudget(_MAX_REMEDY_TRIALS)
        seen_options: dict[str, None] = {}
        for (query, _, _, call), (goal, _) in zip(questions, graph.roots, strict=True):
            if remedy := _auto_option(graph, query, call, budget=budget) or _key_option(
                graph, query, graph.refusals.get(goal, ()), budget=budget
            ):
                seen_options[remedy] = None
            if budget.truncated:
                break
        seen_options[option] = None
        work_options = list(seen_options)
        labels = [call.label() for *_, call in questions]
        locations = [display[path] for path in dict.fromkeys(q[2] for q in questions)]
        details = dict(
            backend=backend,
            query=", ".join(labels),
            where=", ".join(locations),
            exceeded=exceeded,
            required_limits=changes,
            options=work_options,
            **({"outputs": list(outputs)} if any(k is not None for k in outputs) else {}),
        )
        if budget.truncated:
            details["remedy_search_truncated"] = True
            details["remedy_trial_limit"] = budget.limit
        return PlanningError(
            ", ".join(labels),
            ", ".join(locations),
            reasons,
            work_options,
            context=context,
            details=details,
        )

    index = next((i for i, (g, _) in enumerate(graph.roots) if not graph.candidates.get(g)), 0)
    root, _ = graph.roots[index]
    goal, parents = _causes(graph, root)
    budget = _TrialBudget(_MAX_REMEDY_TRIALS)
    remedies = list(_remedies(graph, index, paths, operators, questions, display, budget=budget))
    options = list(dict.fromkeys(text for text, _ in remedies))
    refusals = graph.refusals.get(goal, ())
    if not options:
        for cause in _ancestors(goal, parents):
            for refusal in graph.refusals.get(cause, ()):
                declarations = _at_paths(refusal.missing, paths, graph)
                if _valid_declarations(declarations, operators):
                    options.append(
                        f"if these properties hold, use {_describe(declarations, display)} "
                        "and replan"
                    )
                    break
            if options:
                break
    for _, repaired in remedies:
        reachable = [r for r in repaired if r.goal in parents]
        if reachable:
            chosen = next((r for r in reachable if r.goal == goal), reachable[0])
            goal, refusals = chosen.goal, (chosen,)
            break
    _, _, root_path, call = questions[index]
    label = call.label()
    where = display[root_path]
    shown_paths = {subject: display[path] for subject, path in paths.items()}
    for cause in _ancestors(goal, parents):
        path = report.path_of(_subject(cause), shown_paths)
        if path is not None:
            where = path
            break
    originals = {
        subject: tuple(display[path] for path in locations)
        for subject, locations in report.choice_paths(graph, operators).items()
    }

    def label_of(refusal):
        at = report.path_of(_subject(refusal.goal), shown_paths) or where
        return report.choice_text(refusal.choice_label, originals, shown_paths, at)

    def need_reason(refusal):
        reason = refusal.reason
        if refusal.need is not None:
            path = report.path_of(_subject(refusal.need), shown_paths)
            if path:
                return f"{reason} of {path}"
        return reason

    attempts = [
        dict(
            at=report.path_of(_subject(g), shown_paths) or where,
            rule=r.rule.name if r.rule else None,
            reason=need_reason(r),
            **({"choice": label_of(r)} if r.choice_label is not None else {}),
            **({"entries": r.entries} if r.entries is not None else {}),
        )
        for g in parents
        for r in graph.refusals.get(g, ())
    ]
    reasons = []
    alternatives = (
        r for g in parents for r in graph.refusals.get(g, ()) if r.choice_label is not None
    )
    for refusal in (*refusals, *alternatives):
        reason = need_reason(refusal)
        declarations = _at_paths(refusal.missing, paths, graph)
        if declarations and any(display[p] != where for p, _ in declarations):
            reason = "requires " + " and ".join(
                f"{', '.join(prop.name for prop in props)} on {display[path]}"
                for path, props in declarations
            )
        if refusal.rule:
            name = refusal.rule.name
            if refusal.choice_label is not None:
                name += f" [{label_of(refusal)}]"
                if refusal.need is not None:
                    cause, _ = _causes(graph, refusal.need)
                    failures = graph.refusals.get(cause, ())
                    if failures:
                        reason += f" ({need_reason(failures[0])})"
            reason = f"{name}: {reason}"
        if reason not in reasons:
            reasons.append(reason)
    if not reasons:
        name = goal.shape.description if isinstance(goal, Form) else report.query_name(goal.query)
        reasons.append(f"no rule supplies {name}")
    task = dict(
        query=label,
        where=where,
        backend=backend,
        operators=[_describe_location(display[path], part) for path, part in operators.items()],
        attempts=attempts,
        options=options,
    )
    if outputs[index] is not None:
        task["output"] = outputs[index]
    dense_entries = min(
        (
            max(entries)
            for _, repaired in remedies
            if (entries := [r.entries for r in repaired if r.entries is not None])
        ),
        default=None,
    )
    if dense_entries is not None:
        limit = _dense_limit(graph)
        task["required_limits"] = {"max_dense_entries": dense_entries}
        task["exceeded"] = {
            "dense_entries": dict(formula=str(dense_entries), value=dense_entries, limit=limit)
        }
    if budget.truncated:
        task["remedy_search_truncated"] = True
        task["remedy_trial_limit"] = budget.limit
    return PlanningError(
        label,
        where,
        reasons,
        options,
        context=context,
        details=task,
    )


def _describe_location(path, part):
    tensor = isinstance(part, TensorNode)
    shape = tuple(a.size for a in part.signature.axes) if tensor else part.shape
    dtype = part.value.dtype if tensor else part.dtype
    details = dict(
        path=path,
        kind=type(part).__name__,
        shape=list(map(int, shape)),
        dtype=str(dtype),
        promises=sorted(prop.name for prop in part.properties),
    )
    if isinstance(part, TensorNetwork):
        details["tensor_shape"] = list(part.tensor_shape)
    return details


def _ancestors(goal, parents):
    while goal is not None:
        yield goal
        goal = parents[goal]
