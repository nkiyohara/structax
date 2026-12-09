"""Errors raised by planning and explicit result checks.

Numerical trouble is returned as `Status`; explicitly unwrapping failure raises NumericalError.
"""

from collections.abc import Mapping, Sequence
from typing import Any


class StructaxError(Exception):
    """Base class for Structax planning, capability and numerical errors."""


class NumericalError(StructaxError, RuntimeError):
    """A failed Result explicitly unwrapped by the caller."""

    def __init__(self, message, *, status, diagnostics):
        self.status = status
        self.diagnostics = diagnostics
        super().__init__(message)


class Unsupported(StructaxError):
    """An operation that this operator, backend or rule does not provide."""


class PlanningError(StructaxError):
    """No plan answers the queries under the given rules, limits and promises.

    The message has four parts: the query, where in the expression planning stopped,
    what was missing there, and the changes that would make a plan exist.
    """

    query: str
    where: str
    missing: tuple[str, ...]
    options: tuple[str, ...]

    def __init__(
        self,
        query: str,
        where: str,
        missing: Sequence[str],
        options: Sequence[str],
        *,
        task: Mapping[str, Any] | None = None,
    ) -> None:
        self.query = query
        self.where = where
        self.missing = tuple(missing)
        self.options = tuple(options)
        self._task = dict(task or {})
        super().__init__(query, where, self.missing, self.options)

    def task(self) -> Mapping[str, Any]:
        """The failure as plain data: the structure, shapes, dtypes and promises of the
        expression, the rules that were tried and why each stopped, and the options.

        It contains no array values, so it can be shared to ask for a missing rule.
        """
        return self._task.copy()

    def __str__(self):
        missing = "\n           ".join(self.missing)
        options = "\n           ".join(self.options) or "none"
        return (
            f"cannot answer  {self.query}\n  at       {self.where}\n"
            f"  missing  {missing}\n  options  {options}"
        )


class SearchBudgetExceeded(PlanningError):
    """The search stopped at `Limits.search_budget` before it found a plan or ruled one out."""
