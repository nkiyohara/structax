"""Temporary redirect to :mod:`structax.functions.matrix_functions`."""

from ..functions import matrix_functions as _target


def __getattr__(name):
    return getattr(_target, name)
