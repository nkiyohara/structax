"""Reduction field names must be known before the first trace."""

import pytest

import structax as stx
from structax.errors import RuleDefinitionError
from structax.operators import Dense
from structax.queries import Apply, Trace
from structax.rules import Rules, reduction


def test_misspelled_query_field():
    @reduction(Apply)
    def typo(a: Dense, vecotr):
        return a.matrix @ vecotr

    with pytest.raises(RuleDefinitionError, match="typo.*vecotr.*Apply.*vector"):
        Rules((typo,)).finalize()


def test_each_query_must_supply_the_field():
    @reduction((Apply, Trace), forms=lambda a: ())
    def mixed(a: Dense, stored, vector):
        return a.matrix @ vector

    with pytest.raises(RuleDefinitionError, match="mixed.*vector.*Trace"):
        Rules((mixed,)).finalize()


def test_query_methods_are_not_fields():
    @reduction(Apply)
    def invalid(a: Dense, *, output_spec=None):
        return output_spec

    with pytest.raises(RuleDefinitionError, match="invalid.*output_spec.*Apply"):
        Rules((invalid,)).finalize()


def test_choice_requires_a_choices_provider():
    @reduction(Apply)
    def missing(a: Dense, vector, *, choice):
        return a.matrix @ vector

    with pytest.raises(RuleDefinitionError, match="missing.*choice.*Apply"):
        Rules((missing,)).finalize()


def test_valid_reductions():
    @reduction(Apply, forms=lambda a: (), choices=lambda a: ())
    def valid(a: Dense, stored, vector, method, key, *, choice, requests):
        return a.matrix @ vector

    assert Rules((valid,)).finalize().rules == (valid,)
    assert stx.api.default_rules.finalize() is stx.api.default_rules
