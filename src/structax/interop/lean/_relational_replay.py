"""Adapt relational certificates to the same pinned replay as checked executions."""

from pathlib import Path
from typing import NamedTuple

from ...planner.verification import ProofRejected
from . import _checked


class VerificationResult(NamedTuple):
    ok: bool
    returncode: int
    stdout: str
    stderr: str


def audit() -> str:
    return _checked._audit("certified") + _checked._CONFIRM


def verify_certificate(
    source: str, lean_root: str | Path, *, timeout: float = 240.0
) -> VerificationResult:
    """Preserve proof diagnostics while propagating timeouts and checker unavailability."""
    deadline = _checked._deadline(timeout)
    if not source.endswith(audit()):
        return VerificationResult(False, 1, "", "Missing relational theorem audit")
    try:
        pins = _checked._verified_replay(source, lean_root, deadline, lambda env: env)
    except (ProofRejected, _checked.CheckerProtocolError) as error:
        return VerificationResult(False, 1, "", str(error))
    return VerificationResult(True, 0, pins.confirmation, "")
