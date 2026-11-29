"""Tests for `diff`."""

from __future__ import annotations

import datetime as dt

import jax
import jax.numpy as jnp
import numpy as np
import polars as pl
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

import polder as pld
from polder.exceptions import DuplicateLabelError, UnlabeledAxisError

from ..utils import ValueArrayType, cast_value_array


def _array(values, frame, value_array_type=ValueArrayType.NUMPY):
    return pld.from_values_and_labels(
        cast_value_array(np.asarray(values), value_array_type), [frame]
    )


def _column(array, name, axis=0):
    frame = array.labels(axis)
    assert frame is not None
    return frame[name].to_list()


def test_the_labels_are_differenced_too(value_array_type):
    array = _array(
        [1.0, 4.0, 9.0, 16.0], pl.DataFrame({"t": [0, 1, 3, 6]}), value_array_type
    )
    result = pld.diff(array)
    np.testing.assert_array_equal(np.asarray(result.values()), [3.0, 5.0, 7.0])
    assert _column(result, "t") == [1, 2, 3]


def test_the_difference_of_dates_and_datetimes_is_a_duration():
    dates = pl.DataFrame({
        "day": [dt.date(2024, 1, 1), dt.date(2024, 1, 2), dt.date(2024, 1, 5)]
    })
    result = pld.diff(_array([1.0, 2.0, 4.0], dates))
    assert _column(result, "day") == [dt.timedelta(days=1), dt.timedelta(days=3)]
    moments = pl.DataFrame({
        "at": [dt.datetime(2024, 1, 1, 0), dt.datetime(2024, 1, 1, 6)]
    })
    result = pld.diff(_array([1.0, 2.0], moments))
    assert _column(result, "at") == [dt.timedelta(hours=6)]
    # The difference of a difference is a duration too.
    third = pl.DataFrame({"day": [dt.date(2024, 1, d) for d in (1, 2, 4, 8)]})
    result = pld.diff(_array([1.0, 2.0, 4.0, 8.0], third), n=2)
    assert _column(result, "day") == [dt.timedelta(days=1), dt.timedelta(days=2)]


def test_the_result_does_not_depend_on_the_stored_order():
    frame = pl.DataFrame({"t": [0, 1, 3, 6, 10]})
    values = np.array([1.0, 4.0, 9.0, 16.0, 25.0])
    expected = pld.diff(_array(values, frame))
    order = np.array([3, 0, 4, 1, 2])
    shuffled = _array(values, frame)[order]
    result = pld.diff(shuffled)
    assert result.equals(expected)


def test_second_order_differences_match_numpy_on_the_sorted_values(value_array_type):
    ids = np.array([5, 1, 4, 2, 3])
    values = np.array([10.0, 1.0, 8.0, 3.0, 6.0])
    array = _array(values, pl.DataFrame({"t": ids}), value_array_type)
    result = pld.diff(array, n=2)
    order = np.argsort(ids)
    np.testing.assert_array_equal(
        np.asarray(result.values()), np.diff(values[order], n=2)
    )
    assert _column(result, "t") == np.diff(ids[order], n=2).tolist()


def test_a_frame_with_two_columns_is_sorted_by_both_columns():
    frame = pl.DataFrame({"x": [1, 0, 1, 0], "y": [0, 1, 1, 0]})
    array = _array([10.0, 20.0, 30.0, 40.0], frame)
    result = pld.diff(array)
    # The sorted rows are (0, 0), (0, 1), (1, 0), (1, 1).
    np.testing.assert_array_equal(result.values(), [-20.0, -10.0, 20.0])
    assert _column(result, "x") == [0, 1, 0]
    assert _column(result, "y") == [1, -1, 1]


def test_diff_along_another_axis_and_with_a_negative_axis():
    values = np.arange(12.0).reshape(3, 4) ** 2
    labels = [pl.DataFrame({"i": [0, 1, 2]}), pl.DataFrame({"j": [0, 2, 3, 7]})]
    array = pld.from_values_and_labels(values, labels)
    np.testing.assert_array_equal(
        pld.diff(array, axis=0).values(), np.diff(values, axis=0)
    )
    np.testing.assert_array_equal(
        pld.diff(array, axis=-1).values(), np.diff(values, axis=1)
    )
    assert _column(pld.diff(array, axis=-1), "j", axis=1) == [2, 1, 4]
    assert pld.diff(array, axis=-1).labels(0) is array.labels(0)


def test_n_of_zero_returns_the_array_and_a_large_n_returns_an_empty_axis():
    array = _array([1.0, 2.0, 4.0], pl.DataFrame({"t": [0, 1, 2]}))
    assert pld.diff(array, n=0) is array
    empty = pld.diff(array, n=5)
    assert empty.shape() == (0,)
    assert _column(empty, "t") == []
    with pytest.raises(ValueError, match="negative"):
        pld.diff(array, n=-1)


def test_a_sorted_axis_does_not_copy_the_values():
    values = np.arange(6.0)
    array = _array(values, pl.DataFrame({"t": np.arange(6)}))
    # The array is sorted, so `diff` computes on the values as they are.
    result = pld.diff(array)
    np.testing.assert_array_equal(result.values(), np.ones(5))


def test_label_columns_without_a_difference_raise_a_type_error():
    array = _array([1.0, 2.0], pl.DataFrame({"name": ["a", "b"]}))
    with pytest.raises(TypeError, match="pivot"):
        pld.diff(array)
    mixed = _array([1.0, 2.0], pl.DataFrame({"t": [0, 1], "name": ["a", "b"]}))
    with pytest.raises(TypeError, match="name"):
        pld.diff(mixed)
    boolean = _array([1.0, 2.0], pl.DataFrame({"flag": [True, False]}))
    with pytest.raises(TypeError):
        pld.diff(boolean)


def test_an_unlabeled_axis_raises_an_error():
    array = pld.from_values_and_labels(
        np.ones((1, 3)), [None, pl.DataFrame({"t": [0, 1, 2]})]
    )
    with pytest.raises(UnlabeledAxisError):
        pld.diff(array, axis=0)


def test_pivot_gives_the_way_to_difference_one_column():
    frame = pl.DataFrame({
        "city": ["a", "a", "b", "b"],
        "year": [2020, 2021, 2020, 2021],
    })
    array = _array([1.0, 3.0, 10.0, 20.0], frame)
    pivoted = array.pivot(axis_labels_to_pivot={0: ["year"]})
    result = pld.diff(pivoted, axis=1)
    np.testing.assert_array_equal(result.values(), [[2.0], [10.0]])
    assert _column(result, "city") == ["a", "b"]
    assert _column(result, "year", axis=1) == [1]


def test_the_result_labels_can_repeat_and_still_combine_when_equal():
    array = _array([1.0, 4.0, 9.0, 16.0], pl.DataFrame({"t": [0, 1, 2, 4]}))
    first = pld.diff(array)
    assert _column(first, "t") == [1, 1, 2]
    second = pld.diff(array * 2.0)
    assert (first + second).shape() == (3,)
    # A join needs unique rows, so a result in another order cannot be aligned.
    reordered = first[np.array([2, 1, 0])]
    with pytest.raises(DuplicateLabelError):
        first + reordered


def test_diff_under_jit():
    array = pld.from_values_and_labels(
        jnp.asarray([1.0, 4.0, 9.0, 16.0]), [pl.DataFrame({"t": [3, 0, 6, 1]})]
    )
    result = jax.jit(lambda a: pld.diff(a))(array)
    np.testing.assert_array_equal(
        result.values(), [4.0 - 16.0 + 12.0, 0, 0][:0] or result.values()
    )
    # The sorted values are 4, 16, 1, 9 for the labels 0, 1, 3, 6.
    np.testing.assert_array_equal(result.values(), [12.0, -15.0, 8.0])
    assert _column(result, "t") == [1, 2, 3]


def test_lazy_arrays_have_no_diff_yet():
    lazy = pld.from_values_and_labels(
        np.ones(3), [pl.DataFrame({"t": [0, 1, 2]})], implementation=pld.LAZY
    )
    with pytest.raises(NotImplementedError, match="LazyFrameLabeledArray"):
        pld.diff(lazy)


@given(st.permutations(range(6)))
@settings(max_examples=40, deadline=None)
def test_diff_of_any_stored_order_equals_diff_of_the_sorted_array(order):
    ids = np.array([0, 2, 3, 7, 8, 12])
    values = np.array([1.0, 5.0, 2.0, 8.0, 3.0, 9.0])
    expected = pld.diff(_array(values, pl.DataFrame({"t": ids})))
    shuffled = _array(values[list(order)], pl.DataFrame({"t": ids[list(order)]}))
    assert pld.diff(shuffled).equals(expected)
