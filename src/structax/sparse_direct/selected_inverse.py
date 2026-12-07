"""Temporary compatibility redirect for the relocated sparse direct module."""

from ..structures.sparse_direct import selected_inverse as _target


def __getattr__(name):
    return getattr(_target, name)
