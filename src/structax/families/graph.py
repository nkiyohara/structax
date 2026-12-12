"""Direct dependencies for explicitly supplied family modules."""

import tomllib
from graphlib import TopologicalSorter
from importlib.resources import files
from types import MappingProxyType

from ..rules.library import Provider


def manifest():
    return tomllib.loads(files(__package__).joinpath("families.toml").read_text("utf-8"))


def waves(requires):
    for key, deps in requires.items():
        if len(deps) != len(set(deps)):
            raise ValueError(f"Duplicate prerequisite of {key}")
        if set(deps) - requires.keys():
            raise ValueError(f"Unknown dependency of {key}")
    sorter = TopologicalSorter(requires)
    sorter.prepare()
    while sorter.is_active():
        ready = tuple(sorted(sorter.get_ready()))
        yield ready
        sorter.done(*ready)


def closure(requires, *names):
    ordered = tuple(name for wave in waves(requires) for name in wave)
    selected = set(names)
    if selected - requires.keys():
        raise ValueError("Unknown family")
    for name in reversed(ordered):
        if name in selected:
            selected.update(requires[name])
    return tuple(name for name in ordered if name in selected)


def family_providers(*modules, names=None):
    """Validate the whole catalog or an explicitly requested prerequisite closure."""
    graph = manifest()["families"]
    requires = {name: spec["requires"] for name, spec in graph.items()}
    selected = set(graph) if names is None else set(closure(requires, *names))
    known = {m.__name__.rsplit(".", 1)[1]: m for m in modules}
    if known.keys() != selected or len(known) != len(modules):
        raise ValueError("Missing or duplicate family declaration")
    providers = {}
    for wave in waves(requires):
        for name in wave:
            if name not in selected:
                continue
            module = known[name]
            providers[name] = Provider(
                f"families.{name}",
                1,
                module.RULES,
                module.KERNELS,
                module.CODECS,
                tuple((providers[dep].id, providers[dep].version) for dep in requires[name]),
            )
    return MappingProxyType(providers)


def integration(module):
    """Build only an explicitly requested integration, with no provider discovery."""
    package, name = module.__name__.rsplit(".", 1)
    if package != "structax.integrations":
        raise ValueError("Expected an integration module")
    spec = manifest()["integrations"][name]
    return Provider(
        f"integrations.{name}",
        1,
        module.RULES,
        module.KERNELS,
        module.CODECS,
        tuple((dep, 1) for dep in spec["requires"]),
    )
