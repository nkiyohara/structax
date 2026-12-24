"""Closed rule, kernel and checkpoint selections for planning and execution."""

from dataclasses import dataclass
from typing import TYPE_CHECKING

from ..kernels import Kernels
from .codecs import Codecs

if TYPE_CHECKING:
    from .core import Rule


def _identity(name, version):
    if (
        not isinstance(name, str)
        or "." not in name
        or not all(part.isidentifier() for part in name.split("."))
    ):
        raise ValueError(f"Expected a namespaced provider ID, got {name!r}")
    if type(version) is not int or version < 1:
        raise ValueError(f"Expected a positive provider version for {name}")


@dataclass(frozen=True, slots=True)
class Provider:
    """A named contribution. Dependencies pin the exact public contract version."""

    id: str
    version: int
    rules: tuple["Rule", ...] = ()
    kernels: Kernels = Kernels()
    codecs: Codecs = Codecs()
    requires: tuple[tuple[str, int], ...] = ()

    def __post_init__(self):
        _identity(self.id, self.version)
        if not isinstance(self.rules, tuple) or not isinstance(self.requires, tuple):
            raise TypeError("Rules and prerequisites must be immutable tuples")
        if not isinstance(self.kernels, Kernels) or not isinstance(self.codecs, Codecs):
            raise TypeError("Expected Kernels and Codecs")
        seen = set()
        for dependency in self.requires:
            if type(dependency) is not tuple:
                raise TypeError("Expected (id, version) prerequisites")
            name, version = dependency
            _identity(name, version)
            if name in seen:
                raise ValueError(f"Duplicate prerequisite {name}")
            seen.add(name)
