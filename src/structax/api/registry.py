"""Default rule assembly for public planning and execution."""

from ..preconditioning import rules as preconditioning_rules
from ..rule_library import library_rules

default_rules = library_rules(preconditioning_rules)

__all__ = ["default_rules"]
