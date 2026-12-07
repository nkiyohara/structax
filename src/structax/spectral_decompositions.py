"""Temporary redirect to :mod:`structax.functions.spectral`."""

from .functions import spectral as _target


def __getattr__(name):
    return getattr(_target, name)
