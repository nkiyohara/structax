"""Small numerical representatives of full Cartesian stress sweeps."""

import pytest

_PARAMETER_SET = type(pytest.param(None))


def representative_cases(*axes, count=1):
    """Choose a small cyclic sample; leave the full product to the slow test.

    An axis is (parameter names, values), just like pytest.mark.parametrize.
    Explicit slow values remain exclusive to the full sweep. Other marks, such as
    skips for unavailable integrations, follow their selected values.
    """
    names, choices = [], []
    for parameters, values in axes:
        parameters = parameters.split(",") if isinstance(parameters, str) else parameters
        parameters = [name.strip() for name in parameters]
        names.extend(parameters)
        rows = []
        for value in values:
            if isinstance(value, _PARAMETER_SET):
                if any(mark.name == "slow" for mark in value.marks):
                    continue
                rows.append((value.values, value.marks))
            else:
                rows.append(((value,) if len(parameters) == 1 else tuple(value), ()))
        if not rows:
            raise ValueError(f"No fast values for {parameters}")
        choices.append(rows)
    cases = []
    for index in range(max(map(len, choices)) if count is None else count):
        selected = [rows[index % len(rows)] for rows in choices]
        cases.append(
            pytest.param(
                *(value for values, _ in selected for value in values),
                marks=[mark for _, marks in selected for mark in marks],
            )
        )
    return names, cases


def all_axis_cases(*axes):
    """Retain every axis value in exhaustive backend support representatives."""
    return representative_cases(*axes, count=None)
