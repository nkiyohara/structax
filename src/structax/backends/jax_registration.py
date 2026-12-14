"""Connect existing PyTrees when the caller first imports JAX."""

import sys
import warnings
from contextlib import suppress
from functools import cache
from importlib.util import find_spec
from threading import Lock, local

from .pytree import Literal as Literal
from .pytree import Registration

registered: set[type] = set()


@cache
def register_literal(tree_util):
    """Like individual kinds, keep successful static registration across retries."""
    tree_util.register_static(Literal)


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
        self.lock = Lock()
        self.spec = None

    def find_spec(self, fullname, path=None, target=None):
        # If JAX had already chosen its loader, its first child import is our
        # first chance to see the parent after create_module. A find_spec probe
        # may have supplied a different spec, so compare identities in observe.
        if fullname.startswith("jax."):
            self.observe()
        if fullname != "jax" or target is not None or getattr(self.state, "finding", False):
            return None
        # Delegate to the caller's finders, including custom importers, in order.
        self.state.finding = True
        try:
            spec = find_spec("jax")
        finally:
            self.state.finding = False
        if spec is not None and hasattr(spec.loader, "exec_module"):
            self.spec = spec
            spec.loader = _Loader(spec.loader, self)
        return spec

    def observe(self):
        with self.lock:
            module = sys.modules.get("jax")
            if module is None:
                return
            spec = module.__spec__
            if spec is not None and spec is self.spec:
                return
            if getattr(spec, "_initializing", False):
                # exec_module is already running and may itself be waiting for
                # Structax. Observe importlib's completion flag on this spec only.
                self.spec = spec
                original = type(spec)

                class CompletingSpec(original):
                    __slots__ = ()

                    def __setattr__(inner, name, value):
                        if name != "_initializing" or value:
                            return super().__setattr__(name, value)
                        # Keep other importers waiting until registration finishes.
                        try:
                            if sys.modules.get("jax") is module:
                                self.finish()
                        finally:
                            super().__setattr__(name, value)
                            inner.__class__ = original

                spec.__class__ = CompletingSpec
                if spec._initializing:
                    return
                # Execution finished while we were attaching the observer.
                spec.__class__ = original
        if sys.modules.get("jax") is module:
            self.finish()

    def finish(self):
        with self.lock:
            if self not in sys.meta_path:
                return
            sys.meta_path.remove(self)
        try:
            self.install()
        except Exception as exc:
            # Explicit backend selection retries registration. Even a warnings
            # filter set to "error" must not invalidate a successful JAX import.
            with suppress(RuntimeWarning):
                warnings.warn(f"Structax PyTree registration failed: {exc}", RuntimeWarning, 2)


def imported():
    module = sys.modules.get("jax")
    return module is not None and not getattr(module.__spec__, "_initializing", False)


def when_imported(install):
    """Watch only the first successful import, including one already in progress."""
    if imported():
        install()
        return
    finder = _AfterJaxImport(install)
    sys.meta_path.insert(0, finder)
    # Close the gap if the import started before insertion.
    finder.observe()
