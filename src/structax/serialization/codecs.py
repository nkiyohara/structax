"""Explicit trust for external operator records. Checkpoints contain data only."""

from dataclasses import dataclass, is_dataclass
from importlib import import_module
from types import MappingProxyType

from ..algebra import Axis, Signature, TensorNode, TensorSpace, Wire
from ..operators import MatrixFunction, Operator
from ..properties import Property
from ..structures.hierarchical.operators import CHECKPOINT_RECORDS
from ..structures.sparse_direct import SparseAnalysis, SparseOrdering, SparseQRAnalysis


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
    entries: tuple[Codec, ...]

    def __init__(self, *entries):
        by_id, kinds = set(), set()
        for item in entries:
            if not isinstance(item, Codec):
                raise TypeError("Expected a Codec")
            if item.id in by_id or item.kind in kinds:
                raise ValueError(f"Duplicate operator codec {item.id}")
            by_id.add(item.id)
            kinds.add(item.kind)
        object.__setattr__(self, "entries", tuple(entries))

    @classmethod
    def compose(cls, *groups):
        return cls(*(item for group in groups for item in group.entries))

    @property
    def records(self):
        return MappingProxyType({item.key: item.kind for item in self.entries})


# Built-in v0.3 archive records remain available during migration.
default_codecs = Codecs()


def qualified_name(kind):
    return f"{kind.__module__}.{kind.__qualname__}"


enum_records = MappingProxyType({qualified_name(SparseOrdering): SparseOrdering})


# compat(v0.4) Read existing v1 archives while the built-in families migrate.
def operator_records():
    """Discover stored operator records after the public package loads its families."""
    import_module("structax")
    records = {
        kind.__name__: kind
        for kind in (
            Property,
            MatrixFunction,
            SparseAnalysis,
            SparseQRAnalysis,
            *CHECKPOINT_RECORDS,
            Axis,
            TensorNode,
            *(
                kind
                for kind in TensorNode.__subclasses__()
                if kind.__module__ == TensorNode.__module__
            ),
            Signature,
            TensorSpace,
            Wire,
        )
    }
    pending = list(Operator.__subclasses__())
    seen = set()
    while pending:
        kind = pending.pop()
        if kind in seen:
            continue
        seen.add(kind)
        pending.extend(kind.__subclasses__())
        if (
            not kind.__module__.startswith("structax.")
            or kind.shape is Operator.shape
            or not kind._serializable
        ):
            continue
        name = kind.__name__
        if name in records and records[name] is not kind:
            raise ValueError(
                f"Duplicate checkpoint record name {name!r}: "
                f"{qualified_name(records[name])} and {qualified_name(kind)}"
            )
        records[name] = kind
    return records
