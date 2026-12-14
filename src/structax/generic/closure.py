"""The closure rules in declaration order."""

from ..calculus.blocks import diagonal_block_parts as diagonal_block_parts
from ..calculus.closure_parts import determinant_of_part as determinant_of_part
from ..rules.forwarding import as_original as as_original
from . import (
    closure_apply,
    closure_det,
    closure_diag,
    closure_forms,
    closure_sample,
    closure_updates,
)
from .closure_apply import original_action as original_action

rules = (
    *closure_apply.rules,
    *closure_det.rules,
    *closure_diag.rules,
    *closure_forms.rules,
    *closure_sample.rules,
    *closure_updates.rules,
)
pending = ()


def __getattr__(name):
    for rule in rules:
        if rule.name == name:
            return rule
    raise AttributeError(name)
