"""Connect existing PyTrees when the caller first imports JAX."""

import sys
from contextlib import suppress
from importlib.util import find_spec
from threading import local

from .pytree import Literal as Literal
from .pytree import Registration

registered: set[type] = set()


def register(kind, data, static):
    if kind in registered:
        return
    import jax

    registration = Registration(kind, data, static, jax.tree.flatten, jax.tree_util.PyTreeDef)

    def flatten(node):
        children, context = registration.flatten(node)
        if registration.shared:
            keys = map(jax.tree_util.FlattenedIndexKey, range(len(children)))
        else:
            keys = map(jax.tree_util.GetAttrKey, data)
        return tuple(zip(keys, children, strict=True)), context

    jax.tree_util.register_pytree_with_keys(kind, flatten, registration.unflatten)
    registered.add(kind)


class _Loader:
    def __init__(self, loader, finder):
        self.loader = loader
        self.finder = finder

    def __getattr__(self, name):
        return getattr(self.loader, name)

    def create_module(self, spec):
        return self.loader.create_module(spec)

    def exec_module(self, module):
        # Leave the original loader in place for resources, introspection and reload.
        module.__loader__ = module.__spec__.loader = self.loader
        self.loader.exec_module(module)
        self.finder.finish()


class _AfterJaxImport:
    def __init__(self, install):
        self.install = install
        self.state = local()

    def find_spec(self, fullname, path=None, target=None):
        if fullname != "jax" or target is not None or getattr(self.state, "finding", False):
            return None
        # Delegate to the caller's finders, including custom importers, in order.
        self.state.finding = True
        try:
            spec = find_spec("jax")
        finally:
            self.state.finding = False
        if spec is not None and hasattr(spec.loader, "exec_module"):
            spec.loader = _Loader(spec.loader, self)
        return spec

    def finish(self):
        self.install()
        # A concurrent initializer may already have removed this finder.
        with suppress(ValueError):
            sys.meta_path.remove(self)


def when_imported(install):
    """Watch only the first successful import, including one already in progress."""
    if sys.modules.get("jax") is not None:
        install()
        return
    finder = _AfterJaxImport(install)
    sys.meta_path.insert(0, finder)
    # Close the gap if the import started before insertion.
    if sys.modules.get("jax") is not None:
        finder.finish()
