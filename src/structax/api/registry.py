"""Default rule assembly for public planning and execution."""

from ..preconditioning import rules as preconditioning_rules
from ..rule_library import library_rules

default_rules = library_rules(preconditioning_rules)
"""The built-in rules: what `compute`, `plan` and `factor` use when no `rules=` is
given. Extend them with `default_rules.extend(my_rule)`."""

__all__ = ["default_rules"]
