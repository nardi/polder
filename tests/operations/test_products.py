"""Tests for `matmul`, `tensordot` and `vecdot`."""

from __future__ import annotations

from typing import Any, cast

import numpy as np
import polars as pl
import pytest

import polder as pld
from polder.eager.labels import Labels
from polder.exceptions import LabelAlignmentError

from ..utils import ValueArrayType, cast_value_array


def _frame(name, size, offset=0):
    return pl.DataFrame({name: np.arange(size) + offset})


def _array(values, names, value_array_type=ValueArrayType.NUMPY, sizes=None):
    values = np.asarray(values)
    frames = [
        _frame(name, size) if name is not None else None
        for name, size in zip(names, values.shape, strict=True)
    ]
    return pld.from_values_and_labels(
        cast_value_array(values, value_array_type), frames
    )


def test_tensordot_with_shuffled_labels_on_the_contracted_axes(value_array_type):
    left_values = np.arange(24.0).reshape(2, 3, 4)
    right_values = np.arange(60.0).reshape(3, 4, 5)
    left = _array(left_values, "abc", value_array_type)
    right = _array(right_values, "bcd", value_array_type)
    expected = np.tensordot(left_values, right_values, axes=2)
    result = pld.tensordot(left, right, axes=2)
    np.testing.assert_array_equal(np.asarray(result.values()), expected)

    order = (np.arange(3)[::-1].copy(), np.array([2, 0, 3, 1]), np.arange(5))
    shuffled = right[order]
    result_shuffled = pld.tensordot(left, shuffled, axes=2)
    np.testing.assert_array_equal(np.asarray(result_shuffled.values()), expected)
    assert Labels(result_shuffled.labels()) == Labels(result.labels())
    assert [frame.columns for frame in result.labels()] == [["a"], ["d"]]


def test_tensordot_with_axis_pairs_and_negative_axes():
    left_values = np.arange(6.0).reshape(2, 3)
    right_values = np.arange(8.0).reshape(4, 2)
    left = _array(left_values, "ab")
    right = _array(right_values, "ca")
    result = pld.tensordot(left, right, axes=((-2,), (-1,)))
    np.testing.assert_array_equal(
        result.values(), np.tensordot(left_values, right_values, axes=((0,), (1,)))
    )
    assert [frame.columns for frame in result.labels()] == [["b"], ["c"]]


def test_tensordot_with_unlabeled_contracted_axes():
    left = pld.from_values_and_labels(np.ones((1, 2)), [None, _frame("b", 2)])
    right = pld.from_values_and_labels(np.ones((1, 3)), [None, _frame("c", 3)])
    result = pld.tensordot(left, right, axes=((0,), (0,)))
    assert result.shape() == (2, 3)
    assert [frame.columns for frame in result.labels() if frame is not None] == [
        ["b"],
        ["c"],
    ]


def test_tensordot_errors():
    left = _array(np.ones((2, 3)), "ab")
    right = _array(np.ones((3, 4)), "bc")
    with pytest.raises(ValueError, match="same length"):
        pld.tensordot(left, right, axes=((0, 1), (0,)))
    with pytest.raises(ValueError, match="Cannot contract"):
        pld.tensordot(left, right, axes=3)
    with pytest.raises(ValueError, match="repeat"):
        pld.tensordot(left, right, axes=((1, 1), (0, 0)))
    other_rows = pld.from_values_and_labels(
        np.ones((3, 4)), [pl.DataFrame({"b": [0, 1, 9]}), _frame("c", 4)]
    )
    with pytest.raises(LabelAlignmentError):
        pld.tensordot(left, other_rows, axes=1)
    other_columns = pld.from_values_and_labels(
        np.ones((3, 4)), [_frame("x", 3), _frame("c", 4)]
    )
    with pytest.raises(LabelAlignmentError, match="columns"):
        pld.tensordot(left, other_columns, axes=1)
    with pytest.raises(TypeError):
        pld.tensordot(left, cast(Any, 1.0), axes=1)


def test_vecdot_with_shuffled_labels(value_array_type):
    left_values = np.arange(24.0).reshape(2, 3, 4)
    right_values = left_values[::-1] + 1.0
    left = _array(left_values, "abc", value_array_type)
    right = _array(right_values, "abc", value_array_type)
    expected = np.vecdot(left_values, right_values)
    shuffled = right[(np.array([1, 0]), np.array([2, 0, 1]), np.array([3, 2, 1, 0]))]
    for other in (right, shuffled):
        result = pld.vecdot(left, other)
        np.testing.assert_array_equal(np.asarray(result.values()), expected)
        assert [frame.columns for frame in result.labels()] == [["a"], ["b"]]


def test_vecdot_conjugates_the_first_operand():
    left_values = np.array([1 + 1j, 2 - 1j])
    right_values = np.array([3 + 0j, 1 + 2j])
    left, right = _array(left_values, "a"), _array(right_values, "a")
    result = pld.vecdot(left, right)
    assert complex(result) == complex(np.vecdot(left_values, right_values))


def test_vecdot_errors():
    array = _array(np.ones((2, 3)), "ab")
    with pytest.raises(IndexError):
        pld.vecdot(array, array, axis=2)
    with pytest.raises(LabelAlignmentError, match="dimensionality"):
        pld.vecdot(array, array[0])
    with pytest.raises(TypeError):
        pld.vecdot(array, cast(Any, np.ones(3)))


def test_the_matmul_function_equals_the_operator(value_array_type):
    left = _array(np.arange(6.0).reshape(2, 3), "ab", value_array_type)
    right = _array(np.arange(12.0).reshape(3, 4), "bc", value_array_type)
    assert pld.matmul(left, right).equals(left @ right)


def test_matmul_with_shuffled_stack_and_contracted_labels(value_array_type):
    left_values = np.arange(24.0).reshape(2, 3, 4)
    right_values = np.arange(40.0).reshape(2, 4, 5)
    left = _array(left_values, ["s", "r", "k"], value_array_type)
    right = _array(right_values, ["s", "k", "c"], value_array_type)
    expected = np.matmul(left_values, right_values)
    shuffled = right[(np.array([1, 0]), np.array([3, 1, 0, 2]), np.arange(5))]
    result = pld.matmul(left, shuffled)
    aligned_result, aligned_left = pld.align(result, pld.matmul(left, right))
    np.testing.assert_array_equal(np.asarray(aligned_result.values()), expected)
    assert aligned_result.equals(aligned_left)


def test_matmul_of_unsupported_operands_raises_a_type_error():
    array = _array(np.ones((2, 2)), "ab")
    with pytest.raises(TypeError):
        pld.matmul(array, cast(Any, np.ones((2, 2))))
    with pytest.raises(TypeError):
        array @ np.ones((2, 2))


def test_lazy_arrays_have_no_products_yet():
    lazy = pld.from_values_and_labels(
        np.ones((2, 2)), [_frame("a", 2), _frame("b", 2)], implementation=pld.LAZY
    )
    for call in (
        lambda: pld.tensordot(lazy, lazy, axes=1),
        lambda: pld.vecdot(lazy, lazy),
        lambda: pld.matmul(lazy, lazy),
    ):
        with pytest.raises(NotImplementedError, match="LazyFrameLabeledArray"):
            call()
