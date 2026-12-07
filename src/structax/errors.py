"""The errors Structax raises before any numerical work starts.

Numerical trouble is never an exception: it is the `Status` of an answer.
"""

from collections.abc import Mapping, Sequence
from typing import Any


class Unsupported(Exception):
    """An operation that this operator, backend or rule does not provide."""


class PlanningError(Exception):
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
    """The search stopped at `Limits.budget` before it found a plan or ruled one out."""
