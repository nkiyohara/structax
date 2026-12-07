"""Temporary compatibility redirect for the relocated tiled module."""

from .structures import tiled as _target


def __getattr__(name):
    return getattr(_target, name)
