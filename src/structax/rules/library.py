"""Closed rule, kernel and checkpoint selections for planning and execution."""

from dataclasses import dataclass
from graphlib import TopologicalSorter

from ..kernels import CORE, Kernels
from .codecs import Codecs
from .core import Rule, Rules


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
    rules: tuple[Rule, ...] = ()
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


@dataclass(frozen=True, slots=True, init=False)
class Library:
    """An immutable, explicit selection. Composition never replaces a declaration."""

    providers: tuple[Provider, ...]
    rules: Rules

    def __init__(self, *providers: Provider) -> None:
        versions = {}
        for provider in providers:
            if not isinstance(provider, Provider):
                raise TypeError("Expected a Provider or a composed Library")
            if provider.id in versions:
                raise ValueError(f"Duplicate provider {provider.id}")
            versions[provider.id] = provider.version
        dependencies = {}
        for p in providers:
            for name, version in p.requires:
                if versions.get(name) != version:
                    raise ValueError(f"{p.id} requires {name}@{version}")
            dependencies[p.id] = tuple(name for name, _ in p.requires)
        TopologicalSorter(dependencies).prepare()
        kernels = Kernels.compose(CORE, *(p.kernels for p in providers))
        edges = {name: spec.requires for name, spec in kernels.specs.items()}
        for name, required in edges.items():
            missing = set(required) - edges.keys()
            if missing:
                raise ValueError(f"Unresolved kernel dependency of {name}: {sorted(missing)}")
        TopologicalSorter(edges).prepare()
        codecs = Codecs.compose(*(p.codecs for p in providers))
        declarations = tuple(rule for p in providers for rule in p.rules)
        if len({rule.id for rule in declarations}) != len(declarations):
            raise ValueError("Duplicate rule ID in library")
        contracts = tuple((p.id, p.version, p.requires) for p in providers)
        rules = Rules(declarations, kernels, providers=contracts, codecs=codecs).finalize()
        object.__setattr__(self, "providers", providers)
        object.__setattr__(self, "rules", rules)

    @classmethod
    def compose(cls, *groups: "Provider | Library") -> "Library":
        return cls(
            *(
                p
                for group in groups
                for p in (group.providers if isinstance(group, Library) else (group,))
            )
        )

    @property
    def kernels(self) -> Kernels:
        return self.rules.kernels

    @property
    def codecs(self) -> Codecs:
        return self.rules.codecs


def select(library, rules, codecs, default_rules):
    """Explicit legacy arguments must agree with an explicit library."""
    if library is not None:
        if not isinstance(library, Library):
            raise TypeError("Expected a Library")
        if rules is not None and rules is not library.rules:
            raise ValueError("rules and library select different bindings")
        if codecs is not None and codecs != library.codecs:
            raise ValueError("codecs and library select different bindings")
        return library.rules, library.codecs
    rules = default_rules if rules is None else rules
    bound = rules.codecs or default_rules.codecs
    if codecs is not None and codecs != bound:
        if codecs.builtin:
            raise ValueError("Cannot override selected built-in codecs")
        bound = Codecs.compose(bound, codecs)
    return rules, bound
