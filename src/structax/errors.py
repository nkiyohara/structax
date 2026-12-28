"""Errors raised by planning and explicit result checks.

Numerical trouble is returned as `Status`; explicitly unwrapping failure raises NumericalError.
"""

import re
from collections import defaultdict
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


class RuleDefinitionError(StructaxError, ValueError):
    """An invalid declaration detected while composing a rule library."""


class RuleError(StructaxError, ValueError):
    """A matched rule violated its declared contract."""

    def __init__(self, rule_id, binding, root, cause):
        self.rule_id, self.binding, self.root, self.cause = rule_id, binding, root, cause
        super().__init__(f"{rule_id} failed for {type(binding).__name__}: {cause}")


class Unsupported(StructaxError):
    """An operation that this operator, backend or rule does not provide."""


class Declined(Unsupported):
    """A matched rule cannot supply this candidate. Other rules may still apply."""

    @property
    def reason(self) -> str:
        return str(self)


class MissingQueryKey(Declined):
    """A reduction needs the query's random key to draw its inputs."""


_KRYLOV_OPTION = re.compile(
    r"method=stx\.methods\.("
    r"CG|GMRES|MINRES|BiCGSTAB|FlexibleCG|FlexibleGMRES|BlockCG|BlockGMRES|Chebyshev)\(\)"
)


class PlanningContext:
    """Internal evidence for diagnosis, kept separate from the public task data."""


def remedy_search_note(count: int) -> str:
    return f"\n  note     Remedy search truncated after {count} trials."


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
        details: Mapping[str, Any] | None = None,
        context: PlanningContext | None = None,
    ) -> None:
        self.context = context
        self.query = query
        self.where = where
        self.missing = tuple(missing)
        self.options = tuple(options)
        self._details = dict(details or {})
        super().__init__(query, where, self.missing, self.options)

    def __reduce__(self):
        """Keep the local search graph and its rule functions out of pickles."""
        state = vars(self).copy()
        state.pop("context", None)
        return type(self), self.args, state

    def details(self) -> Mapping[str, Any]:
        """The failure as plain data: the structure, shapes, dtypes and promises of the
        expression, the rules that were tried and why each stopped, and the options.

        It contains no array values, so it can be shared to ask for a missing rule.
        """
        return self._details.copy()

    def _display_options(self):
        groups: defaultdict[str, list[tuple[str, str]]] = defaultdict(list)
        for option in self.options:
            match = _KRYLOV_OPTION.search(option)
            if match:
                groups[_KRYLOV_OPTION.sub("method={}", option)].append((option, match[1]))
        display: dict[str, str | None] = dict.fromkeys(self.options)
        for alternatives in groups.values():
            if len(alternatives) < 3:
                continue
            example = next((a for a in alternatives if a[1] in {"CG", "GMRES"}), alternatives[0])
            others = ", ".join(method for _, method in alternatives if method != example[1])
            display[alternatives[0][0]] = f"{example[0]} (also {others})"
            for option, _ in alternatives[1:]:
                del display[option]
        return [summary or option for option, summary in display.items()]

    def __str__(self):
        missing = "\n           ".join(self.missing)
        options = "\n           ".join(self._display_options()) or "none"
        message = (
            f"cannot answer  {self.query}\n  at       {self.where}\n"
            f"  missing  {missing}\n  options  {options}"
        )
        if self._details.get("remedy_search_truncated"):
            message += remedy_search_note(self._details["remedy_trials"])
        return message


class SearchBudgetExceeded(PlanningError):
    """The search stopped at `Limits.search_budget` before it found a plan or ruled one out."""
