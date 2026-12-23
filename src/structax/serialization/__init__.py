"""Operators and plans on disk, in versioned formats.

An operator is saved as a NumPy archive with a JSON manifest. A plan is saved as JSON
with its selected policy and is restored without searching again; loading checks it
against the installed rules and schema.
"""

# Initialize rules before the serialization adapters take the rules.codecs import lock.
from .. import rules as _rules  # noqa: F401

# isort: split
from .codecs import Codec, Codecs, codec
from .operators import load_operator, save_operator
from .plans import load_plan, plan_summary, save_plan, save_plan_metadata

__all__ = [
    "Codec",
    "Codecs",
    "codec",
    "save_operator",
    "load_operator",
    "save_plan",
    "load_plan",
    "plan_summary",
    "save_plan_metadata",
]
