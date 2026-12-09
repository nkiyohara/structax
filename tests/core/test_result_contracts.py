"""Nested results preserve shared values and apply each enclosing failure."""

from dataclasses import dataclass

import numpy as np
import pytest

import structax as stx
from structax.fields import Structured, static


def result(value, status=stx.Status.OK):
    return stx.Result(value, np.asarray(status, dtype=np.int32), stx.Diagnostics())


def test_distinct_nested_results_preserve_each_value_and_container():
    answers = stx.values(tuple(result({"val": result(np.asarray(float(i)))}) for i in range(12)))
    np.testing.assert_array_equal([answer["val"] for answer in answers], np.arange(12))
    assert len({id(answer) for answer in answers}) == len(answers)


def test_repeated_references_share_the_projection_in_the_same_status_scope():
    child = result(np.array([1.0, 2.0]))
    shared = {"val": child}
    parent = result([shared, shared, {"val": child}])
    first, second = stx.values((parent, parent))
    assert first is second and first[0] is first[1]
    assert first[0]["val"] is first[2]["val"]
    np.testing.assert_array_equal(first[0]["val"], child.value)


@dataclass(frozen=True)
class Record(Structured):
    data: object
    metadata: object = static()


@dataclass(frozen=True)
class Opaque(Structured):
    _result_tree_leaf = True
    data: object


def test_parent_failure_masks_nested_results_and_only_dynamic_record_fields():
    data = np.array([2.0, 3.0])
    good = result(data)
    opaque = Opaque(data)
    record = Record((data, opaque), metadata=good)
    failed = result((good, record), stx.Status.VIOLATED)
    ((nested, projected), unaffected) = stx.values((failed, good))
    assert np.isnan(nested).all() and np.isnan(projected.data[0]).all()
    assert projected.metadata is good and projected.data[1] is opaque
    np.testing.assert_array_equal(unaffected, data)
    with pytest.raises(stx.NumericalError) as caught:
        stx.values(failed, errors="raise")
    assert caught.value.status == stx.Status.VIOLATED


@pytest.mark.parametrize("dtype", [np.int32, np.bool_])
def test_failed_parent_of_exact_leaf_raises(dtype):
    failed = result(result(np.asarray(1, dtype=dtype)), stx.Status.VIOLATED)
    with pytest.raises(stx.NumericalError) as caught:
        stx.values(failed)
    assert caught.value.status == stx.Status.VIOLATED
