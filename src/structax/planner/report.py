"""Explaining a plan in the terms of the user's expression."""

from collections import Counter, defaultdict, deque
from collections.abc import Mapping
from dataclasses import dataclass, field, fields, replace
from functools import partial
from itertools import chain
from numbers import Number

from .. import checks
from ..algebra import TensorNetwork, TensorNode
from ..backends import by_name
from ..errors import PlanningError, Unsupported
from ..fields import map_leaves
from ..ir import Builder, Value
from ..ir.pretty import cost_symbol_bounds, validate_axis_name
from ..ir.retained import inverse_positions
from ..ir.trace import project
from ..kernels import Cost, Poly, Work, declaration
from ..kernels.cost import JointCost
from ..methods import Method
from ..operators import (
    Leaf,
    Operator,
    coefficient,
    inv,
    inverse_operand,
)
from ..properties import Property, implied
from ..queries import Apply, LeastSquares, promoted_working_dtype, query_name
from ..rules import infer
from .assemble import Assembled, components
from .goals import (
    Answer,
    Form,
    Goal,
    GoalGraph,
    concrete_method,
    make_query,
    operand,
    uses_auto_method,
)
from .internal_queries import JointQuery
from .semantics import derivative_semantics
from .structure import InputSlot


def _available_label(name, taken):
    if name not in taken:
        return name
    index = 2
    while (label := f"{name} [{index}]") in taken:
        index += 1
    return label


def output_keys(tree):
    """Mapping keys, including their container paths, in query-leaf order."""

    def walk(tree, path="", named=False):
        if isinstance(tree, Mapping):
            for key, child in tree.items():
                part = str(key)
                yield from walk(child, f"{path}.{part}" if path else part, named=True)
        elif isinstance(tree, (list, tuple)):
            for index, child in enumerate(tree):
                yield from walk(child, f"{path}[{index}]", named)
        else:
            yield path if named else None

    names = tuple(walk(tree))
    reserved, used = set(names), set()
    labels = []
    for name in names:
        if name is not None:
            if name in used:
                name = _available_label(name, reserved | used)
            used.add(name)
        labels.append(name)
    return tuple(labels)


def right_hand_sides(graph):
    """Display paths for distinct right-hand sides, in root order."""
    vectors = {}
    for goal, values in graph.roots:
        for name, slot in goal.arguments:
            if name == "vector":
                if isinstance(slot, InputSlot):
                    value = values[slot.index]
                    key = value
                else:
                    value = make_query(goal, values, selected=False).vector
                    key = operand(value, graph.structure.backend)
                vectors.setdefault(key, value)
    return {
        "y" if len(vectors) == 1 else f"y[{i}]": vector for i, vector in enumerate(vectors.values())
    }


def solve_source(graph, query):
    """Recover the coefficient of a solve even for normalized weighted sums."""
    if not isinstance(query, Apply):
        return None
    with _report_builder(graph, graph.inputs):
        return coefficient(query.operator)


@dataclass(frozen=True)
class QueryCall:
    """Keep positional arguments separate when suggesting a replacement method."""

    name: str
    arguments: tuple[str, ...]
    method: str | None
    occurrence: int | None = None

    def label(self) -> str:
        args = self.arguments
        if self.method is not None:
            args = (*args, f"method={self.method}")
        suffix = f" [{self.occurrence}]" if self.occurrence is not None else ""
        return f"{self.name}({', '.join(args)}){suffix}"

    def remedy(self, method: str, suffix: str = "") -> str:
        # query_name can return a lowercased class name. Translate it only for
        # suggestions so that labels and saved query descriptions stay stable.
        name = {
            "compatiblesolve": "compatible_solve",
            "shifted_solve": "shifted_solves",
            "generalizedschur": "generalized_schur",
            "pencileigenpairs": "generalized_eigenpairs",
            "principalangles": "principal_angles",
            "krylovprojection": "krylov_projection",
            "phiaction": "phi_sum",
            "chebyshevaction": "chebyshev_action",
            "_chebyshevactions": "chebyshev_actions",
            "singulartriplets": "singular_triplets",
        }.get(self.name, self.name)
        specialized = name in {
            "compatible_solve",
            "constrained_solve",
            "shifted_solves",
            "dense_entries",
            "entries",
            "cond",
            "rcond",
            "log_pdet",
            "restricted_logdet",
            "det_polynomial",
            "inertia",
            "sqrt_factor",
            "generalized_schur",
            "generalized_eigenpairs",
            "principal_angles",
            "krylov_projection",
            "phi_sum",
            "chebyshev_action",
            "chebyshev_actions",
            "rational_action",
            "rational_residuals",
        }
        prefix = "stx.linalg" if specialized else "stx"
        return f"{prefix}.{name}({', '.join(self.arguments)}, method={method}{suffix})"


def questions(graph, names=None):
    for query, root, path, call in question_calls(graph, names):
        yield query, root, path, call.label()


def question_calls(graph, names=None):
    """The user's queries with their original operator, path and display label, in order."""
    entries, indices = [], {}
    known = set(graph.inputs)
    for goal, values in graph.roots:
        query = make_query(goal, values, selected=False)
        # Inverting a normalized weighted solve may transform a symbolic weight.
        # Its input expression still provides a stable identity for the displayed root.
        original = solve_source(graph, query)
        if original is not None:
            root = original
        elif query.operator.inverse_source is not None:
            root = query.operator.operand
        else:
            root = query.operator
        source = operand(root, graph.structure.backend)
        key = source if known.issuperset(source.values) else goal.operator
        index = indices.setdefault(key, len(indices))
        entries.append((query, root, index, original is not None))
    vectors = {
        operand(v, graph.structure.backend) if isinstance(v, Operator) else v: p
        for p, v in right_hand_sides(graph).items()
    }
    named = []
    for query, root, index, solve in entries:
        path = "K" if len(indices) == 1 else f"K[{index}]"
        name = "solve" if solve else query_name(type(query))
        inverse = query.operator.inverse_source is not None and not solve
        display = display_path(path, names)
        args = [f"inv({display})" if inverse else display]
        if hasattr(query, "vector"):
            vector = query.vector
            key = (
                operand(vector, graph.structure.backend) if isinstance(vector, Operator) else vector
            )
            args.append(display_path(vectors.get(key, "y"), names))
        method = query.method.describe() if query.method is not None else None
        named.append((query, root, path, QueryCall(name, tuple(args), method)))
    repeats = Counter(call for _, _, _, call in named)
    seen = Counter()
    for query, root, path, call in named:
        if repeats[call] > 1:
            seen[call] += 1
            call = replace(call, occurrence=seen[call])
        yield query, root, path, call


def _walk(value, path, blocks=None):
    if isinstance(value, (Operator, Method, TensorNode)):
        if isinstance(value, (Operator, TensorNode)):
            yield path, value
        if getattr(value, "retained_factor", None) is not None:
            yield from _walk(value.operator, f"{path}.operator", blocks)
            return
        if getattr(value, "mapped_blocks", None) is not None and blocks is not None:
            for block in blocks(value):
                yield from _walk(block, f"{path}.operand", blocks)
            return
        for item in fields(value):
            if not item.metadata.get("static"):
                yield from _walk(getattr(value, item.name), f"{path}.{item.name}", blocks)
    elif isinstance(value, (tuple, list)):
        for index, part in enumerate(value):
            yield from _walk(part, f"{path}[{index}]", blocks)


def locations(graph: GoalGraph, *, original_questions=None) -> dict[str, Operator | TensorNode]:
    """Operators and tensor generators at the paths in the user's queries."""
    return dict(_locations(graph, original_questions=original_questions))


def display_path(path, names):
    if names:
        for prefix in sorted(names, key=len, reverse=True):
            if path == prefix or path.startswith((prefix + ".", prefix + "[", prefix + " (")):
                return names[prefix] + path[len(prefix) :]
    return path


def _locations(graph, blocks=None, *, original_questions=None):
    roots = set()
    methods = {}
    for query, root, name, _ in (
        questions(graph) if original_questions is None else original_questions
    ):
        if name not in roots:
            roots.add(name)
            yield from _walk(root, name, blocks)
        if query.method is not None:
            methods.setdefault(operand(query.method, graph.structure.backend), query.method)
    for path, vector in right_hand_sides(graph).items():
        if isinstance(vector, Operator):
            yield from _walk(vector, path, blocks)
    for i, method in enumerate(methods.values()):
        name = "method" if len(methods) == 1 else f"method[{i}]"
        yield from _walk(method, name, blocks)


def _paths(graph, locations):
    paths = {}
    for where, operator in locations.items():
        paths.setdefault(operand(operator, graph.structure.backend), where)
    return paths


def input_labels(graph, names=None):
    """Name each storage slot by its closest operator or right-hand side."""
    labels = {}
    for path, operator in locations(graph).items():
        storage = {}

        def collect(suffix, value):
            if isinstance(value, Value):
                storage.setdefault(value, suffix)
            return value

        map_leaves(operator, collect)
        for value, suffix in storage.items():
            label = path if len(storage) == 1 else path + suffix
            labels[value] = display_path(label, names)
    labels.update((v, display_path(p, names)) for p, v in right_hand_sides(graph).items())
    return [labels.get(v, f"input {i}") for i, v in enumerate(graph.inputs)]


def choice_paths(graph, places):
    paths = defaultdict(list)
    for path, part in places.items():
        paths[operand(part, graph.structure.backend)].append(path)
    return paths


def choice_text(label, originals, paths, parent):
    role, subject = label
    names = originals.get(subject)
    location = (
        " or ".join(names) if names else path_of(subject, paths) or f"intermediate of {parent}"
    )
    if role.startswith("contraction path "):
        return f"{role} of {location}"
    if role.endswith(" of"):
        return f"{role} {location}"
    return f"{role}: {location}"


def _plan_paths(assembled, places, blocks=None):
    graph = assembled.graph
    paths = _paths(graph, places)
    matrices = {}
    for step in assembled.choice.values():
        if step.preconditioner:
            for matrix, _ in _preconditioners(step, graph):
                if matrix is not None:
                    matrices.setdefault(operand(matrix, graph.structure.backend), matrix)
    for i, matrix in enumerate(matrices.values()):
        name = "M" if len(matrices) == 1 else f"M[{i}]"
        for path, part in _walk(matrix, name):
            paths.setdefault(operand(part, graph.structure.backend), path)
    if not any(getattr(op, "mapped_blocks", None) is not None for op in places.values()):
        return paths
    for path, part in _locations(graph, blocks or _block_slices(assembled.choice)):
        paths.setdefault(operand(part, graph.structure.backend), path)
    return paths


def _block_slices(choice):
    regions = defaultdict(list)
    for step in choice.values():
        if getattr(step.operator.structure.tree, "mapped_blocks", None) is None:
            continue
        for ins in step.body:
            for spec in declaration(ins.op).regions(*ins.inputs, **dict(ins.static)):
                if spec.position >= len(ins.inputs):
                    continue
                params = ins.inputs[spec.position].params
                slices = {
                    source: param
                    for (source, shape), param in zip(spec.parameters, params, strict=True)
                    if shape == source.shape[1:]
                }
                regions[frozenset(step.operator.values)].append(slices)

    def blocks(stack):
        arrays = stack.arrays()
        for slices in regions.get(frozenset(arrays), ()):
            if all(v in slices for v in arrays):
                yield stack.bind_block(tuple(slices[v] for v in arrays))

    return blocks


def _subject(goal):
    return goal.operators if isinstance(goal, Form) else goal.operator


def path_of(subject, paths):
    """The original path of an operand, its inverse, or the members of a joint form."""
    direct = paths.get(subject)
    if direct is not None:
        return direct
    operator = subject.read()
    if getattr(operator, "inverse_source", None) is not None:
        return paths.get(operand(operator.operand, subject.structure.backend))
    if isinstance(operator, tuple):
        members = (paths.get(operand(part, subject.structure.backend)) for part in operator)
        known = tuple(dict.fromkeys(p for p in members if p is not None))
        if known:
            return ", ".join(known)
    return None


def _statement(rule):
    source = " · ".join(s for s in (rule.reference, rule.proof) if s)
    statement = " ".join(rule.statement.split())
    label = f"{rule.name}  {statement}" if statement else rule.name
    return f"{label}  [{source}]" if source else label


def _reachable(choice, root):
    stack = [root]
    seen = set()
    while stack:
        goal = stack.pop()
        if goal in seen:
            continue
        seen.add(goal)
        yield goal
        stack.extend(reversed(choice[goal].needs))


def _scale(weight):
    if isinstance(weight, Number):
        if weight == 1:
            return "A"
        if weight == -1:
            return "-A"
        return f"{weight} * A"
    return "c * A"


def _report_builder(graph, values, **kwargs):
    return Builder(
        values,
        binding=graph.rules.bind(by_name(graph.structure.backend)),
        default_dtype=graph.default_dtype,
        **kwargs,
    )


def _preconditioners(step, graph):
    choice = step.preconditioner
    if choice:
        for reason in choice.skipped:
            yield None, reason
    for ins in step.body:
        regions = declaration(ins.op).regions(*ins.inputs, **dict(ins.static))
        precondition = next((spec for spec in regions if spec.name == "precondition"), None)
        if precondition is None:
            continue
        if precondition.position >= len(ins.inputs):
            yield None, "no preconditioner"
            continue
        (result,) = ins.inputs[precondition.position].results
        for goal, args, answer, _, _ in step.holes:
            if answer is result:
                with _report_builder(graph, args):
                    matrix = inv(make_query(goal, args).operator)
                name = f" ({choice.factory})" if choice and choice.factory else ""
                yield matrix, f"preconditioner: {type(matrix).__name__}{name}"
                break
        else:
            yield None, "preconditioner from the iteration’s kernel region"


class _FormPaths:
    def __init__(self, assembled, places, names):
        self.backend = assembled.graph.structure.backend
        self.properties = partial(infer, rules=assembled.graph.rules)
        self.blocks = _block_slices(assembled.choice)
        self.names = {
            operator: display_path(path, names)
            for operator, path in _plan_paths(assembled, places, self.blocks).items()
        }
        self.depths = dict.fromkeys(self.names, -1)

    def location(self, subject, *, solve=False):
        operator = subject.read()
        if getattr(operator, "inverse_source", None) is not None:
            matrix = self.names.get(operand(operator.operand, self.backend))
            if matrix is not None:
                if solve:
                    return matrix
                return self.names.get(subject, f"inv({matrix})")
        return path_of(subject, self.names)

    def _label(self, part, name, depth=0):
        key = operand(part, self.backend)
        if key in self.depths and self.depths[key] <= depth:
            return
        self.names[key] = name
        self.depths[key] = depth
        try:
            adjoint = operand(part.H, self.backend)
        except Unsupported:
            pass
        else:
            if adjoint not in self.depths or self.depths[adjoint] > depth:
                self.names[adjoint] = f"{name}, adjoint"
                self.depths[adjoint] = depth
        if getattr(part, "mapped_blocks", None) is not None:
            for block in self.blocks(part):
                self._label(block, name, depth + 1)
            return
        role, children = part.labelled_parts()
        for i, child in enumerate(children):
            self._label(child, f"{role} {i} of {name}", depth + 1)

    def locate(self, step, graph):
        for form, producer in step.forms:
            template = producer.result if producer is not None else graph.placeholders[form]
            sources = components(form.operators.read())
            origins = [self.location(operand(source, self.backend)) for source in sources]
            if not all(origins):
                continue
            for made, origin in zip(components(template), origins, strict=True):
                self.names.setdefault(operand(made, self.backend), origin)
            if not form.shape.part_names or producer and not producer.rule and producer.forms:
                continue
            with _report_builder(graph, form.operators.values, properties=self.properties):
                parts = graph.rules.recognize(form.shape, template)
                if parts is None:
                    continue
                labels = [" and ".join(dict.fromkeys(origins))] * len(parts)
                if isinstance(template, tuple) and len(parts) == 1 + len(origins):
                    labels[1:] = origins
                roles = form.shape.part_names
                if len(roles) < len(parts):
                    roles += (roles[-1],) * (len(parts) - len(roles))
                for part, role, origin in zip(parts, roles, labels, strict=True):
                    self._label(part, f"the {role} of {origin}")


def selected_steps(assembled):
    """Yield selected steps once, following query and residual dependencies."""
    roots = [root for root, _ in assembled.graph.roots]
    roots.extend(assembled.graph.residuals.values())
    goals = dict.fromkeys(goal for root in roots for goal in _reachable(assembled.choice, root))
    for goal in goals:
        yield assembled.choice[goal]


def rewrite_steps(assembled):
    """The selected rewrites in query and dependency order."""
    return tuple(rewrite for step in selected_steps(assembled) for rewrite in step.rewrites)


def methods_used(assembled):
    """The concrete method classes of the selected reductions, each once."""
    return tuple(
        dict.fromkeys(
            method for step in selected_steps(assembled) if (method := concrete_method(step))
        )
    )


def with_key_options(graph, error):
    """Keep missing keys actionable when the diagnosis follows a failed exact route."""
    resources = error.details().get("exceeded", {})
    limited_roots = (
        {goal for goal, _ in graph.roots}
        if {"stored_entries", "flops"} & resources.keys()
        else set()
    )
    refusals = tuple(
        refusal
        for goal, group in graph.refusals.items()
        if goal in limited_roots or not graph.candidates.get(goal)
        for refusal in group
        if refusal.option is not None
    )
    if not refusals and len(error.options) < 3:
        return error
    reasons = tuple(dict.fromkeys((*error.missing, *(r.option for r in refusals))))
    options = tuple(
        dict.fromkeys((*error.options, *(r.option for r in refusals if not r.missing_key)))
    )
    return PlanningError(
        error.query,
        error.where,
        reasons,
        options,
        details=error.details() | {"options": list(options)},
        context=error.context,
    )


def _legend(assembled, facts):
    rules = {}
    for step in selected_steps(assembled):
        rules.update(dict.fromkeys(rewrite.rule for rewrite in step.rewrites))
        if step.rule:
            rules[step.rule] = None
    rules.update(dict.fromkeys(rule for rule in assembled.graph.rules if rule in facts))
    return tuple(rules)


def rules_used(assembled):
    derived = any(
        prop not in implied(subject.structure.tree.properties)
        for step in assembled.choice.values()
        for subject, prop in step.relied_on
    )
    facts = _promise_report(assembled)[3] if derived else ()
    return _legend(assembled, facts)


def warnings(assembled):
    """Performance hazards in the executed IR, after common subexpression sharing."""
    from ..ir.program import column_loops

    count = column_loops(assembled.program)
    messages = []
    if count:
        messages.append(f"{count} column loop(s): basis-column actions can require O(n^2) work")
    factors = {}
    for ins in assembled.program.body:
        if ins.op in ("cholesky", "lu", "eigh", "qr", "svd"):
            factors.setdefault(ins.inputs[0], []).append(ins.op)
    for operations in factors.values():
        if len(operations) > 1:
            messages.append("duplicate factorization of the same core: " + ", ".join(operations))
    return tuple(messages)


def derivative_tree(assembled, program, rules_used, names):
    """Show the invoked differential rules and the primal arrays the derivative reads."""
    lines = []
    graph = assembled.graph
    by_root = tuple(questions(graph, names))
    previous = None
    for (root, parents), rule in rules_used.items():
        _, _, path, label = by_root[root]
        if root != previous:
            lines.append(label)
            previous = root
        lines.append(f"{'  ' * (len(parents) + 1)}{rule.name}  ({display_path(path, names)})")

    # The derivative's input layout starts with primal inputs, then retained arrays.
    used = set(project(program, program.results).inputs)
    offset = len(graph.inputs) - len(graph.roots)
    places = _plan_paths(assembled, locations(graph))
    factors = set()
    for form in assembled.requested_forms:
        _, positions = assembled.forms[form]
        if any(program.inputs[offset + i] in used for i in positions):
            path = path_of(form.operators, places)
            producer = assembled.choice[form].rule
            name = (
                "Cholesky factor"
                if producer and producer.name == "cholesky"
                else form.shape.description.removeprefix("a ")
                .removeprefix("an ")
                .removeprefix("the ")
            )
            factors.add(f"{name} of {display_path(path, names)}" if path else name)
    contractions = {
        name
        for group in assembled.held
        for _, indices in group.values()
        for name, i in indices.items()
        if program.inputs[offset + i] in used and i not in inverse_positions(group)
    }
    if any(
        program.inputs[offset + i] in used
        for group in assembled.held
        for i in inverse_positions(group)
    ):
        factors.add("retained approximate inverse")
    if factors:
        lines.append("Reused from the forward plan: " + ", ".join(sorted(factors)))
    if contractions:
        lines.append("Reused tensor contractions: " + ", ".join(sorted(contractions)))

    return lines


def derivative_lines(assembled, names=None):
    """What the first derivative of each output computes, when it is not exact."""
    semantics = derivative_semantics(assembled)
    if all(s.exact for s in semantics):
        return []
    lines = ["Derivatives"]
    for (_, _, _, label), entry in zip(questions(assembled.graph, names), semantics, strict=True):
        lines.append(f"{label}  {entry.kind}")
        lines.extend(f"  {line}" for line in entry.describe().splitlines())
    return lines


def solve_tolerances(assembled: Assembled) -> tuple[float | None, ...]:
    """Direct root cutoffs use the original coefficient and public output dtype."""
    graph = assembled.graph
    if not graph.verify_residuals:
        return ()
    tolerances = []
    for i, (goal, args) in enumerate(graph.roots):
        result = assembled.program.results[i]
        cutoff = None
        if any(key == "backward_error" for key, _ in result.diagnostics):
            query = make_query(goal, args)
            if query.method is None:
                a = (
                    query.operator
                    if isinstance(query, LeastSquares)
                    else solve_source(graph, query)
                )
                if a is not None:
                    dtype = components(result.value)[0].dtype
                    cutoff = checks.solve_tolerance(max(a.shape, key=int), dtype)
        tolerances.append(cutoff)
    return tuple(tolerances)


def checks_summary(assembled: Assembled, stages: Cost) -> str:
    """Compare evaluated work at the input sizes used for this explanation."""
    if not assembled.graph.verify_residuals:
        return "checks: fast (verify_residuals=False; residual verification omitted)"
    compute, validation = stages.compute.flops.value, stages.checks.flops.value
    text = (
        f"checks: full (verify_residuals=True) — compute {round(compute)} flops "
        f"vs checks {round(validation)} flops"
    )
    if validation > compute > 0:
        text += "; pass verify_residuals=False to skip residual checks"
    return text


def explain(
    assembled: Assembled,
    names: Mapping[str, str] | None = None,
    *,
    brief: bool = False,
    cancellations=(),
    extra_relied_on=(),
    summarize=True,
    derivatives=True,
) -> str:
    """The chosen rules as a tree, with shared steps, followed by their statements and
    sources, and what the derivative of each output computes when it is not exact."""
    graph, choice = assembled.graph, assembled.choice
    places = locations(graph)
    forms = _FormPaths(assembled, places, names)
    paths = forms.names
    originals = {
        operator: tuple(dict.fromkeys(display_path(path, names) for path in paths))
        for operator, paths in choice_paths(graph, places).items()
    }
    roots = [
        (f"{key} = {label}" if key is not None else label, display_path(path, names), root)
        for key, (_, _, path, label), (root, _) in zip(
            output_keys(graph.structure.tree), questions(graph, names), graph.roots, strict=True
        )
    ]
    for (i, part), residual in graph.residuals.items():
        label, path, _ = roots[i]
        if part == "rhs":
            check = "residual right-hand side"
        else:
            check = "adjoint residual check" if part else "residual check"
        roots.append((f"{check} for {label}", path, residual))
    owners = defaultdict(list)
    for label, _, root in roots:
        for goal in _reachable(choice, root):
            if isinstance(goal, Form) or goal.query is JointQuery:
                owners[goal].append(label)
    lines = [
        f"{display_path(p, names)} = {_scale(terms[0][0])}"
        for p, a in places.items()
        if isinstance(a, Operator)
        and (terms := a.weighted_terms) is not None
        and len(terms[1]) == 1
    ]
    shown = set()
    for label, path, root in roots:
        lines.append(label)
        stack: list[tuple[Goal, int, str]] = [(root, 1, path)]
        seen = set()
        while stack:
            goal, depth, parent = stack.pop()
            step = choice[goal]
            subject = _subject(goal)
            here = forms.location(subject, solve=not isinstance(goal, Form) and goal.query is Apply)
            if here is None and isinstance(operator := subject.read(), Operator):
                with _report_builder(graph, subject.values):
                    original = inverse_operand(operator)
                if original is not None:
                    here = path_of(operand(original, graph.structure.backend), paths)
            location = here or (parent if goal == root else f"intermediate of {parent}")
            if goal in shown:
                rule = step.rule or step.rewrites[0].rule
                lines.append(f"{'  ' * depth}{rule.name}  ({location})  [shared]")
                continue
            if goal in seen:
                continue
            seen.add(goal)
            forms.locate(step, graph)
            for rewrite in step.rewrites:
                source = operand(rewrite.source, graph.structure.backend)
                origin = (
                    forms.location(source, solve=isinstance(goal, Answer) and goal.query is Apply)
                    or location
                )
                text = f"{'  ' * depth}{rewrite.rule.name}  ({origin})"
                if rewrite.label is not None:
                    text += f"  [{choice_text(rewrite.label, originals, paths, origin)}]"
                if rewrite.backwards:
                    text += "  [reverse equality]"
                lines.append(text)
                depth += 1
            if step.rule:
                text = f"{'  ' * depth}{step.rule.name}  ({location})"
                if step.choice_label is not None:
                    text += (
                        f"  [{choice_text(step.choice_label, originals, paths, here or parent)}]"
                    )
                if step.settings is not None and uses_auto_method(goal):
                    text += f"  [{step.settings.read().describe()}]"
                if len(owners.get(goal, ())) > 1:
                    text += f"  [shared by {', '.join(owners[goal])}]"
                lines.append(text)
                depth += 1
            if step.rule or step.rewrites:
                if goal in owners:
                    shown.add(goal)
                lines.extend(
                    f"{'  ' * depth}{detail}" for _, detail in _preconditioners(step, graph)
                )
            stack.extend((need, depth, here or parent) for need in reversed(step.needs))
    retained_positions = Counter(
        frozenset(positions)
        for form, (_, positions) in assembled.forms.items()
        if form in assembled.requested_forms
    )
    if any(count > 1 for count in retained_positions.values()) and not any(
        "[shared" in line for line in lines
    ):
        lines.append("  factor arrays reused by distinct form requests [shared]")
    lines.extend(f"Warning: {message}" for message in warnings(assembled))
    if brief:
        return "\n".join(lines)
    verified, relied, derivations, facts = _promise_report(assembled)
    cancellations = tuple(cancellations)
    relied = tuple(dict.fromkeys((*relied, *(p for p, _ in cancellations), *extra_relied_on)))
    legend = (*_legend(assembled, facts), *(step.rule for _, step in cancellations))
    if legend:
        lines.extend(("", "Rules"))
        lines.extend(_statement(rule) for rule in legend)
    for label, pairs in (("verified", verified), ("relied on", relied)):
        entries = []
        for path, prop in pairs:
            entry = f"{display_path(path, names)} {prop.name}"
            if origins := derivations.get((path, prop)):
                display_origins = []
                for source, fact in sorted(origins):
                    display_origins.append(f"{display_path(source, names)} {fact}")
                entry += "  (" + ", ".join(display_origins) + ")"
            entries.append(entry)
        if entries:
            lines.append(f"{label}  " + ", ".join(entries))
    if derivatives:
        lines.extend(derivative_lines(assembled, names))
    if graph.limits.cost_model is not None:
        from .extract import choice_score

        seconds, *_ = choice_score(graph, choice)
        lines.append(
            f"objective  {graph.limits.cost_model.name}: estimated {float(seconds):.6g} s"
            " for numerical work before assembly"
        )
    stages = cost(assembled, None, labels=names)
    lines.append(str(stages))
    if summarize:
        lines.append(checks_summary(assembled, stages))
    return "\n".join(lines)


def _forms(choice):
    for goal, step in choice.items():
        if isinstance(goal, Form):
            yield from zip(components(goal.operators.read()), components(step.result), strict=True)


def _propagate(names, pairs, *, unique=False):
    adjacent = defaultdict(set)
    for a, b in pairs:
        adjacent[a].add(b)
        adjacent[b].add(a)
    pending = deque(names)
    while pending:
        a = pending.popleft()
        for b in adjacent[a]:
            if b not in names:
                names[b] = names[a]
                pending.append(b)
            elif unique and names[b] != names[a]:
                raise ValueError(f"One dimension has two names, {names[a]!r} and {names[b]!r}")


def promises(
    assembled: Assembled,
) -> tuple[tuple[tuple[str, Property], ...], tuple[tuple[str, Property], ...]]:
    """`(verified, relied_on)`: the promises the chosen rules confirm when the plan
    runs, and the ones they use without confirming, each with the path of the operator
    it is about.

    The selected program's `verify_promise` calls supply the verification
    evidence. A Cholesky factorization checks definiteness given Hermitian
    input, so `hermitian` stays relied on unless independently verified.
    """
    verified, relied, _, _ = _promise_report(assembled)
    return verified, relied


def _promise_report(assembled):
    graph, choice = assembled.graph, assembled.choice
    paths = _plan_paths(assembled, locations(graph))
    backend = graph.structure.backend
    selected = tuple(selected_steps(assembled))
    rewrites = ((_subject(step.goal), step.operator) for step in selected)
    equalities = (
        (operand(step.source, backend), operand(step.result, backend))
        for candidate in selected
        for step in candidate.rewrites
    )
    forms = ((operand(a, backend), operand(b, backend)) for a, b in _forms(choice))
    _propagate(paths, chain(rewrites, equalities, forms))

    def ordered(records):
        return tuple(sorted(records, key=lambda pair: (pair[0], pair[1].name)))

    checked = {pair for step in selected for pair in step.verified}
    verified = {(path, prop) for sub, prop in checked if (path := path_of(sub, paths))}
    requirements = defaultdict(set)
    for step in selected:
        for sub, prop in step.relied_on:
            requirements[sub].add(prop)

    relied = set()
    derivations = defaultdict(set)
    facts = set()
    for subject, required in requirements.items():
        a = subject.read()
        path = path_of(subject, paths)
        required = {
            p for p in required if (subject, p) not in checked and (path, p) not in verified
        }
        provenance = {}
        if required - implied(a.properties):
            with _report_builder(graph, subject.values):
                infer(a, graph.rules, provenance=provenance)
        pending = []
        for prop in sorted(required, key=lambda p: p.name, reverse=True):
            proof = provenance.get((a, prop))
            origin = (path, f"{prop.name} by {proof[0].name}") if path and proof else None
            pending.append((a, prop, path, origin))

        seen = set()
        while pending:
            op, prop, path, origin = pending.pop()
            if (op, prop, origin) in seen or (path, prop) in verified:
                continue
            seen.add((op, prop, origin))
            if proof := provenance.get((op, prop)):
                fact, premises = proof
                facts.add(fact)
                for part, premise in reversed(premises):
                    part_subject = operand(part, backend)
                    if (part_subject, premise) in checked:
                        continue
                    part_path = path_of(part_subject, paths)
                    if getattr(op, "mapped_blocks", None) is not None and path and not part_path:
                        part_path = f"{path}.operand"
                        for name, node in _walk(part, part_path):
                            paths.setdefault(operand(node, backend), name)
                    pending.append((part, premise, part_path, origin))
            elif path:
                # A conditional verification (e.g. Cholesky on a Hermitian matrix)
                # leaves its weaker, independently required premise in the report.
                declared = sorted(op.properties, key=lambda p: p.name)
                source = next((p for p in declared if prop in implied((p,))), None)
                if source is not None:
                    promise = prop if prop in declared or (path, source) in verified else source
                    relied.add((path, promise))
                    if origin:
                        derivations[path, promise].add(origin)
    return ordered(verified), ordered(relied), derivations, facts


def _atom(size):
    match Poly.constant(size).terms:
        case ((((name, 1),), 1),):
            return name
        case _:
            return None


def _tensor_dimensions(network, ports):
    """Storage dimensions that measure the given boundary of a tensor network."""
    for node in network.nodes:
        if isinstance(node.value, Operator):
            for cut, size in zip(
                (node.output_ports, node.input_ports), node.value.shape, strict=True
            ):
                if cut and set(cut) == set(ports) and len(cut) == len(set(cut)):
                    yield size
        elif len(ports) == 1:
            for wire, size in zip(node.ports, node.value.shape, strict=True):
                if wire == ports[0]:
                    yield size
    if len(ports) == 1 and (weight := network.wires[ports[0]].weight) is not None:
        yield weight.shape[0]


def _axis_names(graph, choice, places, names):
    axes = {atom: int(n) for value in graph.inputs for n in value.shape if (atom := _atom(n))}
    sizes, named = {}, {}
    if names and any(getattr(op, "mapped_blocks", None) is not None for op in places.values()):
        places = dict(_locations(graph, lambda stack: (stack.bind_block(),)))
    stored = {
        p
        for p, a in places.items()
        if isinstance(a, TensorNetwork)
        or isinstance(a, Leaf)
        and (_atom(a.shape[0]) or a.stored_axis_lengths is not None)
    }
    toeplitz = {}
    for path, name in names.items():
        if path not in places:
            raise ValueError(
                f"Unknown operator path {path!r}; available paths: {', '.join(places)}"
            )
        if not isinstance(name, str) or not name:
            raise ValueError(f"Expected a nonempty size name at {path}")
        validate_axis_name(name)
        if path not in stored:
            leaves = sorted(p for p in stored if p.startswith(path + "."))
            options = ", ".join(leaves) if leaves else "none at this path"
            raise ValueError(
                f"{path} has no stored size of its own. Name its stored leaves: {options}"
            )
        operator = places[path]
        rows, columns = operator.shape
        size = max(int(rows), int(columns)) if isinstance(operator, TensorNetwork) else int(rows)
        if sizes.setdefault(name, size) != size:
            raise ValueError(f"The size {name!r} has different values at {path}")
        if isinstance(operator, TensorNetwork):
            dimensions = (
                n
                for boundary in (operator.output_ports, operator.input_ports)
                for n in _tensor_dimensions(operator, boundary)
                if int(n) == size
            )
        elif operator.stored_axis_lengths is not None:
            toeplitz[operand(operator, graph.structure.backend)] = name
            dimensions = operator.stored_axis_lengths
        else:
            dimensions = (rows, columns) if int(rows) == int(columns) else (rows,)
        for n in dimensions:
            axis = _atom(n)
            if axis and named.setdefault(axis, name) != name:
                raise ValueError(f"{path} labels a size already named {named[axis]!r}")
    if names:
        # A change of form preserves dimensions. A query's right-hand side uses the column size.
        forms = (pair for a, b in _forms(choice) for pair in zip(a.shape, b.shape, strict=True))
        rhs = []
        for q, root, *_ in questions(graph):
            if not hasattr(q, "vector"):
                continue
            size = q.operator.shape[0 if isinstance(q, LeastSquares) else 1]
            length = q.vector.shape[0]
            if (name := toeplitz.get(operand(root, graph.structure.backend))) is not None:
                if (axis := _atom(length)) is not None and named.setdefault(axis, name) != name:
                    raise ValueError(
                        f"The right-hand side labels a size already named {named[axis]!r}"
                    )
            rhs.append((size, length))
        pairs = ((_atom(a), _atom(b)) for a, b in chain(forms, rhs))
        _propagate(named, ((a, b) for a, b in pairs if a and b), unique=True)
    axes.update(named)
    if named:
        for size, length in rhs:
            vector = _atom(length)
            if vector and vector not in named and _atom(size) is None:
                formula = Poly.constant(size).substitute(axes)
                if any(powers for powers, _ in formula.terms):
                    axes[vector] = formula
    return axes, sizes


@dataclass(frozen=True)
class StageWork:
    """A stage priced for one lane or for the entire batch."""

    label: str
    work: Work
    per_lane: bool = field(default=True, kw_only=True)


@dataclass(frozen=True)
class CostStages:
    """Keep stage scope until the public cost table is rendered."""

    factor: Work
    queries: tuple[StageWork, ...]
    checks: Work
    sizes: Mapping[str, int]
    joint: JointCost | None = None

    def render(self) -> Cost:
        queries = {stage.label: stage.work for stage in self.queries}
        return Cost(self.factor, queries, self.checks, self.sizes, self.joint)


def cost(assembled: Assembled, names, *, labels=None) -> Cost:
    return cost_stages(assembled, names, labels=labels).render()


def cost_stages(
    assembled: Assembled,
    names: Mapping[str, str] | None,
    *,
    labels: Mapping[str, str] | None = None,
    derivative=None,
    mode=None,
    derivative_work=None,
    stages: tuple[StageWork, ...] = (),
    joint: JointCost | None = None,
) -> CostStages:
    """The plan's cost in the named sizes: the work shared by the queries once, then
    each query's own. `names` gives operator sizes and right-hand-side labels."""
    graph = assembled.graph
    places = locations(graph)
    rhs = right_hand_sides(graph)
    dimensions = {path: name for path, name in (names or {}).items() if path not in rhs}
    axes, sizes = _axis_names(graph, assembled.choice, places, dimensions)
    if labels is None:
        labels = {path: name for path, name in (names or {}).items() if path in rhs}
    program = assembled.program
    sizes.update(cost_symbol_bounds(program.body))
    factor_results = {i for group in assembled.held for i in inverse_positions(group)}
    intermediates = {}
    arguments = {
        values[slot.index]
        for goal, values in graph.roots
        for _, slot in goal.arguments
        if isinstance(slot, InputSlot)
    }
    for form, (_, positions) in assembled.forms.items():
        fragment = project(program, tuple(program.results[i] for i in positions))
        if form in assembled.requested_forms and arguments.isdisjoint(fragment.inputs):
            factor_results.update(positions)
        else:
            intermediates[form] = positions

    def instructions(positions):
        # Literal backend arrays (such as fixed random keys) need not be hashable.
        fragment = project(program, [program.results[i] for i in sorted(positions)])
        return {id(ins) for ins in fragment.body}

    def work(instructions):
        amount = sum((ins.work for ins in program.body if id(ins) in instructions), Work())
        return amount.substitute(axes)

    checks = {id(ins) for ins in assembled.checks}
    factor = instructions(factor_results) - checks
    paid = factor | checks
    quantities = []
    keys = output_keys(graph.structure.tree)
    used_labels = {*keys, "retained intermediates"}
    for i, (key, (root, _), (_, _, _, label)) in enumerate(
        zip(keys, graph.roots, questions(graph, labels), strict=True)
    ):
        label = key if key is not None else _available_label(label, used_labels)
        used_labels.add(label)
        # Charge each retained intermediate to the query that asked for it.
        positions = {i}
        for goal in _reachable(assembled.choice, root):
            positions.update(intermediates.get(goal, ()))
        needed = instructions(positions)
        quantities.append(StageWork(label, work(needed - paid)))
        paid.update(needed)
    retained = {id(ins) for ins in program.body} - paid - checks
    if retained:
        label = _available_label("retained intermediates", {stage.label for stage in quantities})
        quantities.append(StageWork(label, work(retained)))
    if derivative is not None:
        for name, bound in cost_symbol_bounds(derivative.body).items():
            sizes[name] = max(sizes.get(name, 0), bound)
        amount = derivative.work if derivative_work is None else derivative_work
        label = "reverse derivative (estimate)" if mode == "reverse" else "forward derivative"
        quantities = [replace(stage, label=f"primal: {stage.label}") for stage in quantities]
        quantities.extend(
            replace(stage, work=stage.work.substitute(axes))
            for stage in stages or (StageWork(label, amount),)
        )
    return CostStages(work(factor), tuple(quantities), work(checks), sizes, joint)


@dataclass(frozen=True)
class Precision:
    """Resolved arithmetic for one root. Multi-result queries retain component order."""

    factor_dtypes: tuple[str, ...]
    working_dtype: str | tuple[str, ...]
    residual_dtype: str | None
    output_dtype: str | tuple[str, ...]
    original_operator_checked: bool
    assumptions: tuple[str, ...]

    @property
    def factor_dtype(self) -> str | None:
        """The common factor dtype, if one exists."""
        return self.factor_dtypes[0] if len(self.factor_dtypes) == 1 else None


def precision(assembled: Assembled) -> tuple[Precision, ...]:
    """Inspect the frozen program, including casts and retained solve operands."""
    working = assembled.working or assembled
    program = working.program

    def dtypes(value):
        names = tuple(str(v.dtype) for v in components(value))
        return names[0] if len(names) == 1 else names

    inventory = []
    for i, (goal, args) in enumerate(working.graph.roots):
        result = program.results[i]
        query = make_query(goal, args)
        positions = inverse_positions(working.held[i])
        approximate = bool(positions)
        for form in _reachable(working.choice, goal):
            if form in working.requested_forms:
                positions.update(working.forms[form][1])
        factors = {
            v.dtype
            for j in positions
            for v in components(program.results[j].value)
            if getattr(v.dtype, "kind", None) in ("f", "c")
        }
        checked = any(name == "backward_error" for name, _ in result.diagnostics)
        residual = None
        assumptions = []
        if checked or approximate:
            floor = getattr(query.method, "residual_dtype", None)
            dtype = promoted_working_dtype(components(result.value)[0].dtype, floor)
            residual = str(dtype)
            assumptions.append("A residual test alone gives no forward error bound.")
            if approximate and any(f.itemsize < dtype.itemsize for f in factors):
                assumptions.append("A low-precision factor alone gives no bound on the answer.")
        inventory.append(
            Precision(
                tuple(sorted(map(str, factors))),
                dtypes(result.value),
                residual,
                dtypes(assembled.program.results[i].value),
                checked,
                tuple(assumptions),
            )
        )
    return tuple(inventory)
