"""Resolve retained representations and their guarded structural orientations."""

from dataclasses import fields, replace

from .. import operators
from ..ir import guard
from ..operators import Operator, inv
from .goals import operand
from .structure import bind_inputs, separate_inputs


def _stored_forms(engine, source):
    """Read retained forms after the latest class merges, including joint forms."""
    joint = isinstance(source, tuple)
    parts = source if joint else (source,)
    for op in parts:
        engine.state.egraph.equivalents(op, defer_rewrites=engine.policy.defer_rewrites)
    roots = tuple(map(engine.state.egraph.add, parts))
    for (grouped, ids), options in engine.state.saved_forms.items():
        if grouped == joint and tuple(map(engine.state.egraph.find, ids)) == roots:
            yield from options.values()


def retain(engine, source, form, status=None):
    """Index the form and its structural orientations once, on their source classes."""
    stored = operand(form, engine.backend)
    oriented = [lambda a: a]
    if isinstance(source, Operator) and isinstance(form, Operator):
        oriented += [lambda a: a.T, lambda a: a.H, lambda a: a.T.H]
    seen = set()
    for orient in oriented:
        with engine.builder() as builder:
            view = orient(source)
        if builder.body or builder.holes:
            continue
        joint = isinstance(view, tuple)
        ids = tuple(map(engine.state.egraph.add, view if joint else (view,)))
        if ids not in seen:
            seen.add(ids)
            engine.state.index_form(joint, ids, stored, status, form, orient)
    engine.state.save_inputs(stored.values)
    if status is not None:
        engine.state.save_inputs((status,))


def _guarded_form(engine, form, status):
    if status is None:
        return form
    structure, values = separate_inputs(form, backend=engine.backend)
    return bind_inputs(structure, tuple(guard(v, status) for v in values))


def resolve(engine, operator, *, original=False):
    if getattr(operator, "guarded_source", None) is not None:
        engine.state.save_inputs((operator.status,))
        inner = resolve(engine, operator.operator, original=original)
        return _guarded_form(engine, inner, operator.status)
    if getattr(operator, "retained_factor", None) is not None:
        # Primary forms need their guard bindings even without extra saved forms.
        engine.state.save_inputs((operator.status,))
        if original:
            return _guarded_form(
                engine, resolve(engine, operator.operator, original=True), operator.status
            )
        engine.state.save_inputs(operand(operator.factorization, engine.backend).values)
        primary = _guarded_form(engine, operator.factorization, operator.status)
        for source, form in operator.cached_factorizations:
            # The status guard scopes each operand to its own snapshot.
            if operators.same(source, operator.operator):
                representation = primary
            else:
                representation = _guarded_form(engine, source, operator.status)
            retain(engine, representation, form, operator.status)
        return primary
    if isinstance(operator, tuple):
        return tuple(resolve(engine, v, original=original) for v in operator)
    if not isinstance(operator, Operator) or getattr(operator, "mapped_blocks", None) is not None:
        return operator
    updates = {}
    for f in fields(operator):
        if not f.metadata.get("static"):
            part = getattr(operator, f.name)
            new = resolve(engine, part, original=original)
            if new is not part:
                updates[f.name] = new
    if getattr(operator, "inverse_source", None) is not None and "operand" in updates:
        return inv(updates["operand"])
    return replace(operator, **updates) if updates else operator


def alternatives(engine, start):
    """Offer each indexed orientation with the instructions needed to guard it."""
    if engine.state.saved_forms:
        inverse = getattr(start, "inverse_source", None) is not None
        source = start.operand if inverse else start
        for form, status, orient in _stored_forms(engine, source):
            with engine.builder() as stored:
                form = orient(form)
                other = _guarded_form(engine, form, status)
                if inverse:
                    other = inv(other)
            yield other, tuple(stored.body)
