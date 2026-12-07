"""Temporary compatibility redirect for the relocated sparse direct module."""

from ..structures import sparse_direct as _target


def __getattr__(name):
    return getattr(_target, name)
