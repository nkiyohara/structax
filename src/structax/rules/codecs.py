"""Explicit trust for external operator records. Checkpoints contain data only."""

from collections.abc import Callable
from dataclasses import dataclass, is_dataclass
from enum import Enum
from types import MappingProxyType

from ..operators import Operator


def qualified_name(kind):
    return f"{kind.__module__}.{kind.__qualname__}"


@dataclass(frozen=True, slots=True)
class Codec:
    kind: type[Operator]
    id: str
    version: int = 1

    def __post_init__(self):
        if not (
            isinstance(self.kind, type)
            and issubclass(self.kind, Operator)
            and is_dataclass(self.kind)
            and self.kind is not Operator
        ):
            raise TypeError("A codec requires an operator dataclass")
        if (
            not isinstance(self.id, str)
            or "." not in self.id
            or not all(part.isidentifier() for part in self.id.split("."))
        ):
            raise ValueError("Expected a namespaced codec ID")
        if type(self.version) is not int or self.version < 1:
            raise ValueError("Expected a positive codec version")

    @property
    def key(self):
        return f"operator:{self.id}@{self.version}"


def codec(kind, *, id, version=1):
    """Trust a record constructor with a stable, provider-owned wire identity."""
    return Codec(kind, id, version)


@dataclass(frozen=True, slots=True, init=False)
class Codecs:
    """Records a provider trusts, and checks of the records in a loaded plan.

    A check takes the query layout, the assembled plan, every decoded record and two
    functions. The first tells whether the rule of a selected candidate gives its saved
    instructions, or None if no single trace defines them. The second tells whether the
    selected candidates answer the query with the saved program. The check raises
    ValueError for records that do not follow from the query.
    """

    entries: tuple[Codec, ...]

    builtin: tuple[type, ...]
    plan_types: tuple[type, ...]
    plan_checks: tuple[Callable, ...]

    def __init__(self, *entries, builtin=(), plan_types=(), plan_checks=()):
        by_id, kinds = set(), set()
        for item in entries:
            if not isinstance(item, Codec):
                raise TypeError("Expected a Codec")
            if item.id in by_id or item.kind in kinds:
                raise ValueError(f"Duplicate operator codec {item.id}")
            by_id.add(item.id)
            kinds.add(item.kind)
        names = set()
        for record in builtin:
            name = qualified_name(record) if issubclass(record, Enum) else record.__name__
            if name in names or record in kinds:
                raise ValueError(f"Duplicate checkpoint record name {name!r}")
            if not is_dataclass(record) and not issubclass(record, Enum):
                raise TypeError("Expected a record class")
            names.add(name)
            kinds.add(record)
        for record in plan_types:
            if record in kinds or not is_dataclass(record):
                raise ValueError(f"Invalid or duplicate plan record {record!r}")
            kinds.add(record)
        object.__setattr__(self, "entries", tuple(entries))
        object.__setattr__(self, "builtin", tuple(builtin))
        object.__setattr__(self, "plan_types", tuple(plan_types))
        object.__setattr__(self, "plan_checks", tuple(plan_checks))

    @classmethod
    def compose(cls, *groups):
        return cls(
            *(item for group in groups for item in group.entries),
            builtin=tuple(t for group in groups for t in group.builtin),
            plan_types=tuple(t for group in groups for t in group.plan_types),
            plan_checks=tuple(c for group in groups for c in group.plan_checks),
        )

    @property
    def contract(self):
        return (
            tuple((entry.key, qualified_name(entry.kind)) for entry in self.entries),
            tuple(map(qualified_name, self.builtin)),
            tuple(map(qualified_name, self.plan_types)),
        )

    @property
    def records(self):
        table = {qualified_name(t) if issubclass(t, Enum) else t.__name__: t for t in self.builtin}
        table.update({item.key: item.kind for item in self.entries})
        return MappingProxyType(table)
