"""Describe what a checked execution promises for each selected root."""

from collections.abc import Iterable
from enum import StrEnum


class Guarantee(StrEnum):
    """Forward agreement, optionally with a conditional bound on successful results."""

    EXACT = "exact"
    BOUND = "bound"


def describe(rows: Iterable[tuple[int, Guarantee, str, str]]) -> str:
    lines = ["Output | Guarantee | Assumptions | Trust"]
    for root, guarantee, assumptions, trust in rows:
        lines.append(f"{root} | {guarantee} | {assumptions} | Python SSA binding, {trust}")
    lines.append("Not covered: floating-point rounding inside the computation; derivatives")
    return "\n".join(lines)
