"""Temporary compatibility redirect for the relocated tensor_train module."""

from .structures import tensor_train as _target


def __getattr__(name):
    return getattr(_target, name)
