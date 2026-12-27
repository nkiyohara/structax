"""Recovery pairs stored checks by key and preserves the candidate's containers."""

from collections import OrderedDict, UserDict, defaultdict
from dataclasses import dataclass
from types import MappingProxyType
from typing import NamedTuple

import numpy as np
import pytest

import structax as stx
from structax.fields import map_leaves, map_nodes
from structax.result import worst_status


@dataclass
class Carry:
    data: object


class State(NamedTuple):
    value: object
    status: object


def _carry(array, old, kind):
    offset = 10 if old else 0
    columns = stx.Result(
        array(np.arange(4).reshape(2, 2) + offset),
        array(np.array([[0, 0], [0, 0 if old else 1]], dtype=np.int32)),
        stx.Diagnostics(),
        status_axes=("batch", "column"),
    )
    state = State(array(np.arange(2) + offset), array(np.zeros(2, dtype=np.int16)))
    items = [(1, columns), ("a", state)]
    return kind(dict(reversed(items) if old else items))


@pytest.mark.parametrize("kind", [dict, OrderedDict, MappingProxyType, UserDict])
def test_reordered_mixed_keys_and_nested_records(backend, kind):
    candidate = _carry(backend.array, False, kind)
    fallback = _carry(backend.array, True, kind)
    assert worst_status(candidate) == worst_status(dict(reversed(list(candidate.items())))) == 1
    saved = stx.recover({"inner": Carry(candidate)}, {"inner": Carry(fallback)})["inner"].data
    assert type(saved) is kind
    assert list(saved) == [1, "a"]
    np.testing.assert_array_equal(saved[1].value, [[0, 1], [12, 13]])
    np.testing.assert_array_equal(saved["a"].value, [0, 11])
    assert worst_status(saved) == 0


@pytest.mark.parametrize("kind", [dict, OrderedDict])
def test_container_type_with_identical_status_layouts(kind):
    def state(x):
        return State(np.array(x), np.array(0))

    result = stx.recover(kind(b=state(1), a=state(2)), kind(a=state(3), b=state(4)))
    assert type(result) is kind
    assert list(result) == ["b", "a"]


@pytest.mark.parametrize(
    ("change", "error", "message"),
    [
        ("keys", TypeError, "matching trees"),
        ("axes", ValueError, "matching status axes"),
        ("shape", ValueError, "matching leaf shapes"),
        ("dtype", TypeError, "matching leaf dtypes"),
    ],
)
def test_reordered_fallback_still_requires_per_key_compatibility(backend, change, error, message):
    candidate = _carry(backend.array, False, dict)
    fallback = _carry(backend.array, True, dict)
    if change == "keys":
        fallback["b"] = fallback.pop("a")
    elif change == "axes":
        fallback[1] = stx.Result(
            fallback[1].value, fallback[1].status, stx.Diagnostics(), status_axes=("batch", "batch")
        )
    else:
        status = np.zeros(
            3 if change == "shape" else 2, dtype=np.int16 if change == "shape" else np.int32
        )
        fallback["a"] = fallback["a"]._replace(status=backend.array(status))
    with pytest.raises(error, match=message):
        stx.recover(candidate, fallback)


def test_mapping_traversals_keep_default_factory_and_order():
    tree = defaultdict(int, b=np.array(1), a=np.array(2))
    result = map_leaves(map_nodes(tree, lambda x: x), lambda _, x: x + 1)
    assert result.default_factory is int
    assert list(result.items()) == [("b", 2), ("a", 3)]
    assert tree["b"] == 1


def test_custom_mapping_constructor_contract():
    class Pairs(dict):
        def __init__(self, pairs):
            super().__init__((key, value) for key, value in pairs)

    class Tagged(dict):
        def __init__(self, values, tag):
            super().__init__(values)
            self.tag = tag

    state = State(np.array(1), np.array(0))
    pairs = Pairs([(1, state)])
    assert type(stx.recover(pairs, pairs)) is Pairs
    tagged = Tagged({1: state}, "v1")
    with pytest.raises(TypeError, match="Cannot reconstruct Tagged"):
        stx.recover(tagged, tagged)


@pytest.mark.parametrize("kind", [UserDict, OrderedDict, MappingProxyType])
def test_query_mappings_share_dict_layout_but_recovery_preserves_type(kind):
    with stx.use_backend("numpy"):
        operator = stx.diag(np.array([2.0, 3.0]))
        queries = kind({"product": operator @ np.ones(2), "trace": stx.trace(operator)})
        plan = stx.plan(queries)
        assert plan is stx.plan(dict(queries))
        for results in (stx.results(queries), plan.results(queries)):
            assert type(results) is dict
            saved = stx.recover(kind(results), kind(results))
            assert type(saved) is kind
            np.testing.assert_array_equal(saved["product"].unwrap(), [2, 3])
            assert saved["trace"].unwrap() == 5
