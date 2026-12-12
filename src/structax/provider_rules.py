"""Provider bundles for composition in the v0.3 core rule library."""

from .families.dense import RULES as dense
from .families.dense.updates import rules as updates


def legacy(rules, name):
    """Resolve a pre-migration rule name without creating a second rule object."""
    for rule in rules:
        if rule.name == name:
            return rule
    raise AttributeError(name)


__all__ = ["dense", "updates", "legacy"]
