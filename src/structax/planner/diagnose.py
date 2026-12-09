"""Explaining why there is no plan."""

from collections import deque
from dataclasses import dataclass, fields, replace
from inspect import signature
from math import ceil, prod

from .. import backends, properties
from ..algebra import TensorNetwork, TensorNode
from ..errors import PlanningError, Unsupported
from ..fields import map_nodes
from ..ir import Builder, Value
from ..kernels import Poly
from ..methods import CG, GMRES, MINRES, SLQ, Method
from ..operators import (
    Applied,
    Inverse,
    Operator,
    PositiveScalar,
    Product,
    Sum,
    Toeplitz,
    coefficient,
    inverse_operand,
)
from ..properties import assume
from ..queries import Apply, Contract, LogDet, Query
from . import report
from .goals import Answer, Form, Refusal, operand
from .search import search
from .structure import bind_inputs, separate_inputs
from .trials import failed_trial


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
        if not isinstance(query.operator, Applied) and any(
            isinstance(a, Applied) for _, a in descendants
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
            if isinstance(a, Inverse) and isinstance(locations.get(parent), Product):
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
    dimension = max(int(n) for goal, _ in graph.roots for n in goal.operator.structure.tree.shape)
    return graph.limits.dense_entry_limit(graph.inputs, dimension=dimension)


def _public_property(prop):
    return getattr(properties, prop.name, None) is prop


def _at_paths(missing, paths):
    declarations = []
    for subject, props in missing:
        if not all(_public_property(prop) for prop in props):
            return ()
        path = report.path_of(subject, paths)
        if path is None:
            return ()
        declarations.append((path, props))
    return tuple(declarations)


def _describe(declarations):
    return " and ".join(
        f"stx.assume({path}, {', '.join('stx.' + p.name for p in props)})"
        for path, props in declarations
    )


@dataclass(frozen=True)
class _RequiredMethod:
    kind: type[Method]
    parameters: tuple[str, ...]

    def describe(self):
        args = ", ".join(f"{name}=..." for name in self.parameters)
        return f"stx.{self.kind.__name__}({args})"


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
        if any(name not in ("probes", "k", "key") for name in required):
            yield _RequiredMethod(kind, required)
        else:
            values = {"probes": 4, "k": 1, "key": Value((), "key")}
            try:
                yield kind(**{name: values[name] for name in required})
            except (TypeError, ValueError):
                # Extension methods may impose stronger constraints on a probe.
                yield _RequiredMethod(kind, required)


def _nested_solve(rules, estimator, works):
    if estimator is None or not any(f.name == "solve" for f in fields(estimator)):
        return None
    if estimator.solve is None:
        priority = {CG: 0, MINRES: 1, GMRES: 2}
        candidates = (m for m in method_probes(rules, Apply) if isinstance(m, Method))
        for solve in sorted(candidates, key=lambda m: priority.get(type(m), 2)):
            method = replace(estimator, solve=solve)
            if works(method):
                return f"method={method.describe()}"
    return None


def _remedies(graph, index, paths, operators, question):
    query, _, _, label = question
    backend = graph.structure.backend
    original = operand(query, backend)
    unchanged = object()

    def query_options(node, method):
        options = dict(method=method)
        name = type(method).__name__
        if name in (
            "Lanczos",
            "LOBPCG",
            "RandomizedSVD",
            "SLQ",
            "Hutchinson",
            "HutchPP",
            "XTrace",
            "XDiag",
        ):
            if node.key is None:
                options["key"] = Value((), "key")
            if hasattr(node, "k") and node.k is None:
                options["k"] = 1
        return options

    def unknown_real_weight(weight):
        return (
            not isinstance(weight, PositiveScalar)
            and hasattr(weight, "dtype")
            and weight.dtype.kind in "iuf"
        )

    def try_plan(limits, declarations=(), method=unchanged, *, positive_weights=False):
        changes = {operand(operators[path], backend): props for path, props in declarations}

        def update(node):
            if (
                isinstance(node, Query)
                and method is not unchanged
                and operand(node, backend) == original
            ):
                return replace(node, **query_options(node, method))
            if isinstance(node, Operator) and changes:
                props = changes.get(operand(node, backend))
                if props:
                    return assume(node, *props)
            if positive_weights and isinstance(node, Sum):
                return replace(
                    node,
                    weights=tuple(
                        PositiveScalar(w) if unknown_real_weight(w) else w for w in node.weights
                    ),
                )
            return node

        tree = bind_inputs(graph.structure, graph.inputs)
        if method is not unchanged or changes or positive_weights:
            tree = map_nodes(tree, update)
        structure, _ = separate_inputs(tree, backend=backend)
        return failed_trial(graph, structure, limits, expand=search)

    failures = [
        refusal
        for goal, refusals in graph.refusals.items()
        if not graph.candidates.get(goal)
        for refusal in refusals
    ]
    groups = {}
    for refusal in failures:
        if refusal.missing:
            groups.setdefault(_at_paths(refusal.missing, paths), []).append(refusal)
    for group, repaired in groups.items():
        if not group or any(
            not isinstance(part := operators[path], Operator)
            or properties.shape_conflict(part.shape, ps)
            for path, ps in group
        ):
            continue
        if try_plan(graph.limits, group) is None:
            yield _describe(group), repaired
    if any(
        isinstance(a, Sum) and any(map(unknown_real_weight, a.weights)) for a in operators.values()
    ):
        guidance = "wrap positive scalar weights with stx.positive_scalar(s)"
        if try_plan(graph.limits, positive_weights=True) is None:
            yield guidance, ()
        elif (
            isinstance(query, Apply)
            and try_plan(graph.limits, method=CG(), positive_weights=True) is None
        ):
            yield f"{guidance} and use method=stx.CG()", ()
    formations = [r for r in failures if r.entries is not None]
    # A contraction can reject all paths before any form producer reports a size.
    # Probe its output size under the other limits before offering that setting.
    limit = _dense_limit(graph)
    for goal, candidates in graph.candidates.items():
        if not candidates and isinstance(goal, Answer) and goal.query is Contract:
            tensor = goal.operator.structure.tree
            if isinstance(tensor, TensorNetwork) and (entries := prod(tensor.tensor_shape)) > limit:
                reason = f"the tensor has {entries} entries; the formation limit is {limit}"
                formations.append(Refusal(goal, None, reason, entries=entries))
    for entries in sorted({r.entries for r in formations}):
        text, limits = _settings(graph.limits, max_dense_entries=entries)
        if try_plan(limits) is None:
            yield text, [r for r in formations if r.entries <= entries]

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

    if isinstance(query, Apply) and getattr(query.method, "_solves_system", False):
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
        required = query_options(query, method)
        arguments = ", ".join(
            f"{key}=..." if key == "key" else f"{key}={value}"
            for key, value in required.items()
            if key != "method"
        )
        suffix = f", {arguments}" if arguments else ""
        failed = try_plan(graph.limits, method=method)
        if failed is None:
            prefix = label.rpartition(")")[0].split(", method=")[0]
            yield f"stx.{prefix}, method={name}{suffix})", ()
            if type(method) is CG:
                for path, operator in operators.items():
                    if isinstance(
                        operator, Toeplitz
                    ) and properties.positive_definite in properties.implied(operator.properties):
                        yield (
                            "consider Chan circulant preconditioning with "
                            "stx.CG(preconditioner="
                            f"stx.preconditioning.chan_preconditioner({path})); "
                            f"stx.preconditioning.strang_preconditioner({path}) "
                            "is also an option when "
                            "its positive definiteness is established",
                            (),
                        )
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
        trial_paths = {operand(op, backend): path for path, op in report.locations(failed).items()}
        groups = dict.fromkeys(
            _at_paths(r.missing, trial_paths)
            for r in failed.refusals[root]
            if r.missing and r.rule.method is type(method)
        )
        for group in groups:
            if group and all(path in operators for path, _ in group):
                if try_plan(graph.limits, group, method) is None:
                    yield f"{_describe(group)} with method={name}{suffix}", ()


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


def planning_error(graph, *, work=None):
    """Describe the failed goal or the exceeded cost, with remedies that actually fit."""
    questions = tuple(report.questions(graph))
    outputs = report.output_keys(graph.structure.tree)
    operators = report.locations(graph)
    backend = graph.structure.backend
    paths = {operand(a, backend): path for path, a in reversed(operators.items())}
    if work is not None:
        exceeded = {}
        changes = {}
        sizes = {
            f"${i}.{axis}": f"input[{i}].shape[{axis}]"
            for i, v in enumerate(graph.inputs)
            for axis in range(len(v.shape))
        }
        for name, field in (("flops", "max_flops"), ("memory", "max_memory_entries")):
            cost, limit = Poly.constant(getattr(work, name)), getattr(graph.limits, field)
            if limit is not None and cost.value > limit:
                formula = str(cost.substitute(sizes))
                exceeded[name] = dict(formula=formula, value=float(cost.value), limit=limit)
                changes[field] = ceil(cost.value)
        option, _ = _settings(graph.limits, **changes)
        labels = [q[3] for q in questions]
        locations = list(dict.fromkeys(q[2] for q in questions))
        reasons = [
            f"{n} requires {d['formula']} = {d['value']}, limit {d['limit']}"
            for n, d in exceeded.items()
        ]
        return PlanningError(
            ", ".join(labels),
            ", ".join(locations),
            reasons,
            (option,),
            task=dict(
                backend=backend,
                queries=labels,
                paths=locations,
                exceeded=exceeded,
                required_limits=changes,
                options=[option],
                **({"outputs": list(outputs)} if any(k is not None for k in outputs) else {}),
            ),
        )

    index = next((i for i, (g, _) in enumerate(graph.roots) if not graph.candidates.get(g)), 0)
    root, _ = graph.roots[index]
    goal, parents = _causes(graph, root)
    remedies = list(_remedies(graph, index, paths, operators, questions[index]))
    options = list(dict.fromkeys(text for text, _ in remedies))
    refusals = graph.refusals.get(goal, ())
    for _, repaired in remedies:
        reachable = [r for r in repaired if r.goal in parents]
        if reachable:
            chosen = next((r for r in reachable if r.goal == goal), reachable[0])
            goal, refusals = chosen.goal, (chosen,)
            break
    _, _, where, label = questions[index]
    for cause in _ancestors(goal, parents):
        path = report.path_of(_subject(cause), paths)
        if path is not None:
            where = path
            break
    originals = report.choice_paths(graph, operators)

    def label_of(refusal):
        at = report.path_of(_subject(refusal.goal), paths) or where
        return report.choice_text(refusal.choice_label, originals, paths, at)

    attempts = [
        dict(
            at=report.path_of(_subject(g), paths) or where,
            rule=r.rule.name if r.rule else None,
            reason=r.reason,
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
        reason = refusal.reason
        declarations = _at_paths(refusal.missing, paths)
        if declarations and any(p != where for p, _ in declarations):
            reason = "requires " + " and ".join(
                f"{', '.join(prop.name for prop in props)} on {path}"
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
                        reason += f" ({failures[0].reason})"
            reason = f"{name}: {reason}"
        if reason not in reasons:
            reasons.append(reason)
    if not reasons:
        name = goal.shape.name + " form" if isinstance(goal, Form) else goal.query.__name__
        reasons.append(f"no rule supplies the {name}")
    task = dict(
        query=label,
        where=where,
        backend=backend,
        operators=[_describe_location(path, part) for path, part in operators.items()],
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
        task=task,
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
