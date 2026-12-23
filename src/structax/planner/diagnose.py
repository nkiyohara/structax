"""Explaining why there is no plan."""

from collections import deque
from dataclasses import dataclass, fields, replace
from inspect import signature
from math import ceil, prod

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
from ..properties import assume
from ..queries import Apply, DenseEntries, LogDet, Query, TensorEntries
from . import report
from .goals import Answer, Form, Refusal, operand
from .search import search
from .structure import bind_inputs, separate_inputs
from .trials import failed_trial

_MAX_DENSE_REMEDY = 100_000_000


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
    declarations = {}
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
        return f"stx.{self.kind._public_namespace}.{self.kind.__name__}({args})"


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


def _nested_solve(rules, estimator, works):
    if estimator is None or not any(f.name == "inner_method" for f in fields(estimator)):
        return None
    if estimator.inner_method is None:
        priority = {CG: 0, MINRES: 1, GMRES: 2}
        candidates = (m for m in method_probes(rules, Apply) if isinstance(m, Method))
        for solve in sorted(candidates, key=lambda m: priority.get(type(m), 2)):
            method = replace(estimator, inner_method=solve)
            if works(method):
                return f"method={method.describe()}"
    return None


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


def _trial_query(graph, query, **changes):
    backend = graph.structure.backend
    original = operand(query, backend)

    def update(node):
        if isinstance(node, Query) and operand(node, backend) == original:
            return replace(node, **changes)
        return node

    tree = map_nodes(bind_inputs(graph.structure, graph.inputs), update)
    structure, _ = separate_inputs(tree, backend=backend)
    return failed_trial(graph, structure, graph.limits, expand=search) is None


def _key_option(graph, query, failures):
    if (
        query.method is not None
        and query.key is None
        and any(r.missing_key for r in failures)
        and _trial_query(graph, query, key=Value((), "key"))
    ):
        return f"pass key=<backend key> and keep method={query.method.describe()}"
    return None


def _auto_option(graph, query, call):
    if (
        query.method is None
        and isinstance(query, Apply)
        and report.solve_source(graph, query) is not None
        and _trial_query(graph, query, method=Auto())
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


def _remedies(graph, index, paths, operators, questions, display):
    query, _, _, call = questions[index]
    backend = graph.structure.backend
    original = operand(query, backend)
    source_queries = {operand(q, backend): (root, path) for q, root, path, _ in questions}
    methods = dict.fromkeys(
        operand(q.method, backend) for q, *_ in questions if q.method is not None
    )
    method_paths = {
        method: "method" if len(methods) == 1 else f"method[{i}]"
        for i, method in enumerate(methods)
    }
    unchanged = object()

    def unknown_real_weight(weight):
        return (
            not isinstance(weight, PositiveScalar)
            and hasattr(weight, "dtype")
            and weight.dtype.kind in "iuf"
        )

    def try_plan(limits, declarations=(), method=unchanged, *, positive_weights=False):
        changes = dict(declarations)

        def update(node):
            if isinstance(node, Query):
                source = operand(node, backend)
                options = (
                    _query_options(node, method)
                    if source == original and method is not unchanged
                    else {}
                )
                if declarations and source in source_queries:
                    root, at = source_queries[source]
                    updated = _declare_at(root, at, changes)
                    if updated is not root:
                        if isinstance(node, Apply) and coefficient(node.operator) is not None:
                            updated = inv(updated)
                        elif node.operator.inverse_source is not None:
                            updated = replace(node.operator, operand=updated)
                        options["operator"] = updated
                    if node.method is not None and "method" not in options:
                        at = method_paths[operand(node.method, backend)]
                        updated = _declare_at(node.method, at, changes)
                        if updated is not node.method:
                            options["method"] = updated
                return replace(node, **options) if options else node
            if positive_weights and getattr(node, "weighted_terms", None) is not None:
                return replace(
                    node,
                    weights=tuple(
                        PositiveScalar(w) if unknown_real_weight(w) else w for w in node.weights
                    ),
                )
            return node

        tree = bind_inputs(graph.structure, graph.inputs)
        if method is not unchanged or changes or positive_weights:
            with Builder(graph.inputs, default_dtype=graph.default_dtype):
                tree = map_nodes(tree, update)
        structure, _ = separate_inputs(tree, backend=backend)
        return failed_trial(graph, structure, limits, expand=search)

    def dense_remedies(formation_graph, declarations=(), method=unchanged, *, below=None):
        formations = _formations(formation_graph)
        for entries in sorted({r.entries for r in formations}):
            if entries > _MAX_DENSE_REMEDY or below is not None and entries >= below:
                break
            text, limits = _settings(graph.limits, max_dense_entries=entries)
            if try_plan(limits, declarations, method) is None:
                yield text, tuple(r for r in formations if r.entries <= entries)

    failures = tuple(_failures(graph))
    if option := _auto_option(graph, query, call):
        yield option, ()
    if option := _key_option(graph, query, failures):
        yield option, ()
        return

    groups = {}
    for refusal in failures:
        if refusal.missing:
            groups.setdefault(_at_paths(refusal.missing, paths, graph), []).append(refusal)
    dense = tuple(dense_remedies(graph))
    independent_limit = min((max(r.entries for r in group) for _, group in dense), default=None)
    for group, repaired in groups.items():
        if not _valid_declarations(group, operators):
            continue
        trial = try_plan(graph.limits, group)
        if trial is None:
            yield _describe(group, display), repaired
            continue
        for text, formations in dense_remedies(trial, group, below=independent_limit):
            yield f"{_describe(group, display)} and {text}", (*repaired, *formations)
    if any(
        getattr(a, "weighted_terms", None) is not None and any(map(unknown_real_weight, a.weights))
        for a in operators.values()
    ):
        guidance = "wrap positive scalar weights with stx.positive_scalar(s)"
        if try_plan(graph.limits, positive_weights=True) is None:
            yield guidance, ()
        elif (
            isinstance(query, Apply)
            and try_plan(graph.limits, method=CG(), positive_weights=True) is None
        ):
            yield f"{guidance} and use method=stx.methods.CG()", ()
    yield from dense

    providers = {
        candidate.name: candidate
        for refusal in failures
        if refusal.missing_kernel is not None
        for candidate in backends.providing(refusal.missing_kernel)
    }
    for name, candidate in sorted(providers.items()):
        alternate = replace(graph.structure, backend=name)
        if (
            failed_trial(
                graph, alternate, graph.limits, expand=search, default_dtype=candidate.default_dtype
            )
            is None
        ):
            yield (
                f"pass arrays of the {name} backend",
                [r for r in failures if r.missing_kernel in candidate.kernels],
            )

    if isinstance(query, Apply) and query.method is not None and query.method._solves_system:
        with Builder(graph.inputs, default_dtype=graph.default_dtype):
            no_solve = coefficient(query.operator) is None
        if no_solve and try_plan(graph.limits, method=None) is None:
            yield "leave out method=", ()
    option = _nested_solve(
        graph.rules, query.method, lambda method: try_plan(graph.limits, method=method) is None
    )
    if option:
        yield option, ()
    _, delegated = _causes(graph, graph.roots[index][0], delegated=True)
    for method in method_probes(graph.rules, *(goal.query for goal in delegated)):
        if isinstance(method, _RequiredMethod):
            yield f"consider method={method.describe()} with the required structural arguments", ()
            continue
        if method == query.method:
            continue
        name = method.describe()
        required = _query_options(query, method)
        arguments = ", ".join(
            f"{key}=..." if key == "key" else f"{key}={value}"
            for key, value in required.items()
            if key != "method"
        )
        suffix = f", {arguments}" if arguments else ""
        failed = try_plan(graph.limits, method=method)
        if failed is None:
            yield call.remedy(name, suffix), ()
            if type(method) is CG:
                for path, operator in operators.items():
                    if isinstance(
                        operator, Operator
                    ) and properties.positive_definite in properties.implied(operator.properties):
                        if hint := operator.preconditioner_hint(display[path]):
                            yield hint, ()
            continue
        nested = _nested_solve(
            graph.rules,
            method,
            lambda candidate: try_plan(graph.limits, method=candidate) is None,
        )
        if nested:
            yield f"{nested}{suffix}", ()
        root, _ = failed.roots[index]
        if failed.candidates.get(root):
            continue
        trial_paths = {
            operand(op, backend): path
            for path, op in _matrix_operands(report.locations(failed)).items()
        }
        groups = dict.fromkeys(
            _at_paths(r.missing, trial_paths, failed)
            for r in failed.refusals[root]
            if r.missing and r.rule.method is type(method)
        )
        for group in groups:
            if _valid_declarations(group, operators):
                trial = try_plan(graph.limits, group, method)
                if trial is None:
                    yield f"{_describe(group, display)} with method={name}{suffix}", ()
                else:
                    for text, formations in dense_remedies(
                        trial, group, method, below=independent_limit
                    ):
                        yield (
                            f"{_describe(group, display)} with method={name}{suffix} and {text}",
                            formations,
                        )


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
        options = {}
        for (query, _, _, call), (goal, _) in zip(questions, graph.roots, strict=True):
            if remedy := _auto_option(graph, query, call) or _key_option(
                graph, query, graph.refusals.get(goal, ())
            ):
                options[remedy] = None
        options[option] = None
        options = list(options)
        labels = [call.label() for *_, call in questions]
        locations = [display[path] for path in dict.fromkeys(q[2] for q in questions)]
        return PlanningError(
            ", ".join(labels),
            ", ".join(locations),
            reasons,
            options,
            context=context,
            details=dict(
                backend=backend,
                query=", ".join(labels),
                where=", ".join(locations),
                exceeded=exceeded,
                required_limits=changes,
                options=options,
                **({"outputs": list(outputs)} if any(k is not None for k in outputs) else {}),
            ),
        )

    index = next((i for i, (g, _) in enumerate(graph.roots) if not graph.candidates.get(g)), 0)
    root, _ = graph.roots[index]
    goal, parents = _causes(graph, root)
    remedies = list(_remedies(graph, index, paths, operators, questions, display))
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
