"""Trace one matched rule and check its result at the original query boundary."""

from dataclasses import dataclass
from functools import lru_cache
from inspect import signature
from typing import get_type_hints

from .. import kernels
from ..ir import Instruction, Value, guard
from ..ir.trace import verify_promises
from ..operators import Operator
from ..queries import Apply, LeastSquares, QuadraticForm, Query, TensorEntries
from ..rules import Rule
from ..rules.forms import in_entry_template
from ..rules.forwarding import as_original
from .goals import Goal, Operand, RewriteStep, make_query
from .preconditioners import PreconditionerChoice


@lru_cache(maxsize=256)
def rule_signature(rule):
    params = tuple(signature(rule.body).parameters)
    return params, get_type_hints(rule.body).get(params[0], Operator)


def _check_schema(name, parts, expected):
    actual = tuple((v.shape, v.dtype) for v in parts)
    if actual != expected:
        raise ValueError(f"{name} returned {actual}; expected {expected}")


def _promote(parts, expected):
    """Only an integral answer may be promoted to a declared floating type."""
    if len(parts) != len(expected):
        return parts
    return tuple(
        kernels.astype(v, dtype=dtype) if v.dtype.kind in "biu" and dtype.kind in "fc" else v
        for v, (_, dtype) in zip(parts, expected, strict=True)
    )


@dataclass(frozen=True)
class AnswerBoundary:
    """Conversion from a possibly rewritten query back to the requested layout."""

    query: Query
    statuses: tuple[Value, ...]
    flat_shape: tuple | None
    from_saved_form: bool

    def finish(self, builder, name, result, expected, rewritten):
        values = result if isinstance(result, tuple) else (result,)
        if self.from_saved_form:
            saved = builder.descriptions(self.query)
            parts = _promote(values, saved)
            _check_schema(name, parts, saved)
            if len(parts) == len(expected):
                parts = tuple(
                    as_original(v, dtype) for v, (_, dtype) in zip(parts, expected, strict=True)
                )
        else:
            parts = _promote(values, expected)

        source = self.flat_shape
        # A retained or equivalent matrix can have flat coordinates even when
        # the planner recorded no explicit rewrite steps.
        if isinstance(self.query, TensorEntries):
            source = self.query.operator.tensor_shape
        elif rewritten and isinstance(self.query, (Apply, QuadraticForm)):
            source = builder.descriptions(self.query)[0][0]
        if (
            source is not None
            and len(parts) == len(expected) == 1
            and parts[0].shape == source
            and source != expected[0][0]
        ):
            parts = (kernels.reshape(parts[0], shape=expected[0][0]),)
        _check_schema(name, parts, expected)
        if self.statuses:
            parts = tuple(guard(v, *self.statuses) for v in parts)
        output = parts if isinstance(result, tuple) else parts[0]
        return builder.result(output, tuple(builder.diagnostics.items()))

    def roots(self, builder, name, result):
        """Values and evidence kept live by the answer contract."""
        values = result.value if isinstance(result.value, tuple) else (result.value,)
        checks = (result.status, *(v for _, v in result.diagnostics), *builder.held.values())
        direction = builder.norm_direction
        if direction is not None:
            if not isinstance(self.query, LeastSquares) or (direction.shape, direction.dtype) != (
                values[0].shape,
                values[0].dtype,
            ):
                raise ValueError(
                    f"{name}: a norm witness must match the least-squares solution shape and dtype"
                )
            checks += (direction,)
        return values, checks


@dataclass(frozen=True)
class RuleMatch:
    """Fixed inputs of a rule before choosing forms and reduction alternatives."""

    goal: Goal
    rule: Rule
    subject: Operator | Query | tuple[Operator, ...]
    rewrites: tuple[RewriteStep, ...]
    params: tuple[Value, ...]
    prefix: tuple[Instruction, ...]
    prefix_holes: tuple = ()
    boundary: AnswerBoundary | None = None
    factory: PreconditionerChoice | None = None
    settings: Operand | None = None

    @property
    def operator(self):
        return self.boundary.query.operator if self.boundary else self.subject

    def trace(self, builder, forms, requests, choice, template, schemas):
        rule = self.rule
        names, _ = rule_signature(rule)
        inputs = (self.subject, forms) if rule.forms is not None else (self.subject,)
        args = {}
        if self.boundary and not isinstance(self.subject, Query):
            query = self.boundary.query
            args = {
                n: getattr(query, n)
                for n in names[len(inputs) :]
                if n not in ("bindings", "requests") and (n != "choice" or rule.choices is None)
            }
        if rule.choices is not None:
            args["choice"] = choice
        if "requests" in names:
            args["requests"] = requests
        result = verify_promises(self.operator, rule.invoke(*inputs, **args))
        if template is not None:
            result = in_entry_template(result, template, rule.name)
        if self.boundary is None:
            return result
        if self.goal not in schemas:
            schemas[self.goal] = builder.descriptions(make_query(self.goal, self.params))
        return self.boundary.finish(builder, rule.name, result, schemas[self.goal], self.rewrites)
