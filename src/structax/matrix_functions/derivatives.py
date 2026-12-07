"""Temporary redirect to :mod:`structax.functions.matrix_functions`."""

from ..functions.matrix_functions import derivatives as _target


def __getattr__(name):
    return getattr(_target, name)
