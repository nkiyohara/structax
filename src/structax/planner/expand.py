"""Expand admissible answer, form and original-system check goals."""


def expand(engine, roots, held, *, verify_residuals):
    for source, form in held:
        engine.retain_form(source, form)
    engine.complete = engine.egraph.complete
    for goal, _ in roots:
        engine.expand(goal)
    return engine.residuals(roots) if verify_residuals else {}
