"""Tests for the helper functions of the eager implementation."""

import array_api_strict
import jax.numpy as jnp
import narwhals as nw
import numpy as np
import polars as pl
import pytest

import polder as pld
from polder.eager.labels import Labels, labels_are_equal
from polder.eager.value_array import index_axis, namespace_of
from polder.utils.axis import normalize_axis

from ..utils import ValueArrayType, cast_value_array


def _frame(**columns):
    return nw.from_native(pl.DataFrame(columns))


def test_labels_are_equal_for_the_same_object_and_equal_rows():
    frame = _frame(a=[1, 2, 3])
    assert labels_are_equal(frame, frame)
    assert labels_are_equal(frame, _frame(a=[1, 2, 3]))


def test_labels_are_not_equal_for_other_rows_order_or_length():
    frame = _frame(a=[1, 2, 3])
    assert not labels_are_equal(frame, _frame(a=[1, 2, 4]))
    assert not labels_are_equal(frame, _frame(a=[3, 2, 1]))
    assert not labels_are_equal(frame, _frame(a=[1, 2]))


def test_labels_with_nulls_are_equal_when_the_nulls_are_in_the_same_place():
    first = _frame(a=[1, None, 3])
    assert labels_are_equal(first, _frame(a=[1, None, 3]))
    assert not labels_are_equal(first, _frame(a=[1, 2, 3]))
    assert not labels_are_equal(first, _frame(a=[1, None, None]))


def test_labels_with_other_column_order():
    first = _frame(a=[1, 2], b=["x", "y"])
    second = _frame(b=["x", "y"], a=[1, 2])
    assert not labels_are_equal(first, second)
    assert labels_are_equal(first, second, ignore_column_order=True)
    assert not labels_are_equal(
        first, _frame(b=["x", "z"], a=[1, 2]), ignore_column_order=True
    )
    assert not labels_are_equal(first, _frame(a=[1, 2], c=["x", "y"]))


def test_labels_with_columns_that_cannot_be_compared_are_not_equal():
    assert not labels_are_equal(_frame(a=[1, 2]), _frame(a=["1", "2"]))


def test_labels_container_equality():
    first = Labels([_frame(a=[1, 2]), None])
    assert first == Labels([_frame(a=[1, 2]), None])
    assert first != Labels([_frame(a=[1, 3]), None])
    assert first != Labels([_frame(a=[1, 2]), _frame(b=[1])])
    assert first != "text"
    assert hash(first) == hash(Labels([_frame(a=[1, 2]), None]))


@pytest.mark.parametrize("axis", [0, 1])
def test_index_axis_with_an_integer_array(value_array_type, axis):
    values = cast_value_array(np.arange(12.0).reshape(3, 4), value_array_type)
    xp = namespace_of(values)
    result = index_axis(xp, values, axis, np.array([2, 0]))
    expected = np.take(np.arange(12.0).reshape(3, 4), [2, 0], axis=axis)
    np.testing.assert_array_equal(np.asarray(result), expected)


def test_index_axis_with_other_indices(value_array_type):
    base = np.arange(12.0).reshape(3, 4)
    values = cast_value_array(base, value_array_type)
    xp = namespace_of(values)
    np.testing.assert_array_equal(
        np.asarray(index_axis(xp, values, 1, slice(1, 3))), base[:, 1:3]
    )
    np.testing.assert_array_equal(np.asarray(index_axis(xp, values, 0, 1)), base[1])
    assert index_axis(xp, values, 1, None).shape == (3, 1, 4)


def test_namespace_of_returns_the_namespace_of_the_array_library():
    assert namespace_of(np.zeros(1)) is not None
    assert namespace_of(array_api_strict.asarray(np.zeros(1))) is array_api_strict
    assert namespace_of(jnp.zeros(1)) is not None


@pytest.mark.parametrize(
    "axis,ndim,expected", [(0, 3, 0), (2, 3, 2), (-1, 3, 2), (-3, 3, 0)]
)
def test_normalize_axis(axis, ndim, expected):
    assert normalize_axis(axis, ndim) == expected


@pytest.mark.parametrize("axis,ndim", [(3, 3), (-4, 3), (0, 0)])
def test_normalize_axis_out_of_range(axis, ndim):
    with pytest.raises(IndexError):
        normalize_axis(axis, ndim)


@pytest.mark.parametrize("namespace", [np, jnp, array_api_strict])
def test_from_frame_with_an_eager_array(namespace):
    frame = nw.from_native(
        pl.DataFrame({
            "id": [0, 1, 2],
            "label": ["a", "b", "c"],
            "value": [1.0, 2.0, 3.0],
        })
    )
    array = pld.from_frame(frame, implementation=pld.EAGER, array_namespace=namespace)
    assert array.shape() == (3,)
    labels = array.labels(0)
    assert labels is not None and labels.columns == ["id", "label"]
    np.testing.assert_array_equal(np.asarray(array.values()), [1.0, 2.0, 3.0])
    assert namespace_of(array.values()) is namespace_of(namespace.asarray([1.0]))


def test_value_array_type_enum_has_the_strict_type():
    assert ValueArrayType.STRICT.value is type(array_api_strict.asarray(0))
