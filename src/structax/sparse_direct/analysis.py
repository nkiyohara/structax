"""Temporary compatibility redirect for the relocated sparse direct module."""

from ..structures.sparse_direct import analysis as _target


def __getattr__(name):
    return getattr(_target, name)
