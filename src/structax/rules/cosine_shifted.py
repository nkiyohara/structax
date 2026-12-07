"""Temporary compatibility redirect for the package entry point."""


def __getattr__(name):
    from . import shifted_spectral

    return getattr(shifted_spectral, name)
