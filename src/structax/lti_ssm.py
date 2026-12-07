"""Temporary redirect to `structax.structures.lti_ssm` until Wave 1.5 Batch B2 integration."""

from .structures import lti_ssm as _target

__all__ = list(_target.__all__)


def __getattr__(name: str):
    return getattr(_target, name)


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(dir(_target)))
