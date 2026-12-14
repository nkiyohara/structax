"""Reuse the same outlined body at every call site of a given specialization."""

from functools import lru_cache, partial, update_wrapper

from ..backends import backend_of
from ..errors import Unsupported
from ..fields import literal_key
from .declare import SymbolicValue, active_builder, composite_kernel
from .library import Kernels


def _signature(value):
    if isinstance(value, tuple):
        return tuple(map(_signature, value))
    return value.dtype, tuple(map(int, value.shape))


class Subprogram:
    """A pure, shape-specialized function of arrays with static keyword options."""

    def __init__(self, function, *, algorithm_id=None):
        update_wrapper(self, function)
        self.algorithm_id = algorithm_id or f"{function.__module__}.{function.__qualname__}"
        self._specialize = lru_cache(maxsize=256)(self._compile)

    def _compile(self, backend, key, options):
        return backend.outline(partial(self.__wrapped__, **dict(options)))

    def __call__(self, *inputs, **options):
        if any(isinstance(x, SymbolicValue) for x in inputs):
            builder = active_builder.get(None)
            if builder is None:
                raise Unsupported("Symbolic subprogram needs an active builder")
            return builder.outline(self, inputs, options)
        backend = options.get("backend") or backend_of(*inputs)
        if not backend.outlines:
            return self.__wrapped__(*inputs, **options)
        static = tuple(sorted(options.items()))
        key = (self.algorithm_id, tuple(map(_signature, inputs)), literal_key(static))
        return self._specialize(backend, key, static)(*inputs)


def subprogram(function=None, *, algorithm_id=None):
    """Outline a reusable computation. Keyword arguments must be hashable constants."""
    if function is None:
        return partial(Subprogram, algorithm_id=algorithm_id)
    return Subprogram(function, algorithm_id=algorithm_id)


@composite_kernel(
    name="subprogram",
    modes=("eager", "compiled"),
    result=lambda *args, body: body.outputs,
    flops=lambda *args, body: body.work.flops,
    memory=lambda *args, body: body.work.stored_entries,
    depth=lambda *args, body: body.work.depth,
)
def _invoke(*args, body, backend):
    return body.execute(backend, *args)


KERNELS = Kernels(
    _invoke,
)
