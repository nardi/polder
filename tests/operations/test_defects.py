"""Regression tests for the defects D1 to D10 and D17 to D21 of the development plan.

The name of each test has the identifier of its defect."""

from __future__ import annotations

import operator
from typing import Any, cast

import jax
import jax.numpy as jnp
import narwhals as nw
import numpy as np
import polars as pl
import pytest

import polder as pld
import polder.eager.labels as labels_module
from polder.exceptions import (
    DuplicateLabelError,
    LabelAlignmentError,
    UnlabeledAxisError,
)

from ..utils import ValueArrayType, cast_value_array

LABELS = pl.DataFrame({"id": np.arange(4)})


def _array(values, value_array_type=ValueArrayType.NUMPY, labels=None):
    values = cast_value_array(values, value_array_type)
    return pld.from_values_and_labels(values, labels or [LABELS] * values.ndim)


@pytest.fixture
def join_count(monkeypatch):
    """Count the joins of eager Narwhals frames."""
    counts = {"joins": 0}
    original = nw.DataFrame.join

    def counting_join(self, *args, **kwargs):
        counts["joins"] += 1
        return original(self, *args, **kwargs)

    monkeypatch.setattr(nw.DataFrame, "join", counting_join)
    return counts


# D1: a Python scalar keeps the data type of the array.
@pytest.mark.parametrize("scalar_on_left", [False, True])
def test_d1_scalar_keeps_integer_dtype(value_array_type, scalar_on_left):
    array = _array(np.arange(4, dtype=np.int8), value_array_type)
    result = (1 + array) if scalar_on_left else (array + 1)
    assert result.values().dtype == array.values().dtype


# D2: an ellipsis and a boolean mask index an array.
def test_d2_ellipsis():
    values = np.arange(24.0).reshape(2, 3, 4)
    labels = [pl.DataFrame({name: np.arange(n)}) for name, n in zip("abc", (2, 3, 4))]
    array = pld.from_values_and_labels(values, labels)
    np.testing.assert_array_equal(array[..., 0].values(), values[..., 0])
    np.testing.assert_array_equal(array[0, ...].values(), values[0, ...])
    assert array[..., 0].shape() == (2, 3)
    with pytest.raises(IndexError):
        array[..., ...]


def test_d2_boolean_mask(value_array_type):
    array = _array(np.arange(4.0), value_array_type)
    mask = cast_value_array(np.array([True, False, True, True]), value_array_type)
    result = array[mask]
    np.testing.assert_array_equal(np.asarray(result.values()), [0.0, 2.0, 3.0])
    assert result.labels(0)["id"].to_list() == [0, 2, 3]


# D3: stacked matrices and the reflected operator.
def test_d3_stacked_matrix_product_and_reflected_operator():
    left_values = np.arange(24.0).reshape(2, 3, 4)
    right_values = np.arange(40.0).reshape(2, 4, 5)
    names = ("s", "r", "k", "c")
    sizes = {"s": 2, "r": 3, "k": 4, "c": 5}

    def labels(axes):
        return [pl.DataFrame({name: np.arange(sizes[name])}) for name in axes]

    left = pld.from_values_and_labels(left_values, labels(names[:3]))
    right = pld.from_values_and_labels(
        right_values, labels((names[0], names[2], names[3]))
    )
    expected = np.matmul(left_values, right_values)
    np.testing.assert_array_equal((left @ right).values(), expected)
    np.testing.assert_array_equal(right.__rmatmul__(left).values(), expected)


# D4: an unknown operand type returns NotImplemented.
def test_d4_unknown_operand_returns_not_implemented():
    array = _array(np.arange(4.0))
    assert array.__add__("text") is NotImplemented
    with pytest.raises(TypeError):
        array + "text"

    class Other:
        def __radd__(self, other):
            return "reflected"

    assert array + Other() == "reflected"


# D5: any array that follows the array API is accepted.
def test_d5_array_api_strict_array_is_accepted():
    array = _array(np.arange(4.0), ValueArrayType.STRICT)
    assert isinstance(array.values(), ValueArrayType.STRICT.value)


def test_d5_other_objects_are_rejected():
    with pytest.raises(TypeError):
        pld.from_values_and_labels(cast(Any, [0.0, 1.0]), [LABELS[:2]])


# D6: the index code uses only the array API.
def test_d6_array_api_strict_alignment_and_indexing():
    first = _array(np.arange(4.0), ValueArrayType.STRICT)
    second = first[np.array([3, 1, 2, 0])]
    result = first + second
    np.testing.assert_array_equal(np.asarray(result.values()), [0.0, 2.0, 4.0, 6.0])


# D7 and D8: alignment costs no join for equal labels.
def test_d7_same_label_objects_need_no_join(join_count):
    array = _array(np.arange(4.0))
    result = array + array
    assert join_count["joins"] == 0
    assert result._labels is array._labels


def test_d7_equal_label_rows_need_no_join_and_no_copy(join_count):
    first = _array(np.arange(4.0))
    second = _array(np.arange(4.0), labels=[pl.DataFrame({"id": np.arange(4)})])
    aligned_first, aligned_second = pld.align(first, second)
    assert join_count["joins"] == 0
    assert aligned_second._values is second._values
    assert aligned_first is first


def test_d7_labels_in_another_order_need_one_join(join_count):
    first = _array(np.arange(4.0))
    second = first[np.array([3, 1, 2, 0])]
    result = first + second
    assert join_count["joins"] == 1
    np.testing.assert_array_equal(result.values(), [0.0, 2.0, 4.0, 6.0])


def test_d8_checking_alignment_needs_no_join(join_count):
    first = _array(np.arange(4.0))
    second = _array(np.arange(4.0), labels=[pl.DataFrame({"id": np.arange(4)})])
    with pld.config.auto_align(False):
        result = first + second
    assert join_count["joins"] == 0
    np.testing.assert_array_equal(result.values(), np.arange(4.0) * 2)


def test_d8_misaligned_arrays_raise_when_auto_align_is_off():
    first = _array(np.arange(4.0))
    second = first[np.array([3, 1, 2, 0])]
    with pld.config.auto_align(False), pytest.raises(LabelAlignmentError):
        first + second


# D9: the errors have their own types.
def test_d9_error_types():
    first = _array(np.arange(4.0))
    other_columns = _array(np.arange(4.0), labels=[pl.DataFrame({"x": np.arange(4)})])
    with pytest.raises(LabelAlignmentError):
        first + other_columns

    other_rows = _array(np.arange(4.0), labels=[pl.DataFrame({"id": np.arange(4) + 1})])
    with pytest.raises(LabelAlignmentError):
        first + other_rows

    repeated = _array(np.arange(4.0), labels=[pl.DataFrame({"id": [0, 1, 1, 2]})])
    with pytest.raises(DuplicateLabelError):
        first + repeated

    unlabeled = pld.from_values_and_labels(np.arange(1.0), [None])
    with pytest.raises(UnlabeledAxisError):
        unlabeled[{"id": 0}]

    # The new errors are also ValueErrors.
    assert issubclass(LabelAlignmentError, ValueError)


# D10: align is exported.
def test_d10_align_is_exported():
    assert "align" in pld.__all__
    assert pld.align is not None


# D17: the result of the alignment does not depend on the row order of the join.
def test_d17_alignment_does_not_depend_on_the_join_row_order(monkeypatch):
    original = nw.DataFrame.join

    def reversed_join(self, *args, **kwargs):
        result = original(self, *args, **kwargs)
        return result.sort("__left_index", descending=True)

    monkeypatch.setattr(nw.DataFrame, "join", reversed_join)
    first = _array(np.arange(4.0))
    second = first[np.array([3, 1, 2, 0])]
    result = first + second
    np.testing.assert_array_equal(result.values(), [0.0, 2.0, 4.0, 6.0])
    assert result.labels(0)["id"].to_list() == [0, 1, 2, 3]


# D18: an index array that is a JAX array.
def test_d18_concrete_jax_index_array():
    array = _array(np.arange(4.0))
    result = array[jnp.asarray([2, 0])]
    np.testing.assert_array_equal(result.values(), [2.0, 0.0])
    assert result.labels(0)["id"].to_list() == [2, 0]


def test_d18_traced_index_array_raises():
    array = pld.from_values_and_labels(jnp.arange(4.0), [LABELS])
    with pytest.raises(TypeError, match="concrete"):
        jax.jit(lambda a, i: a[i])(array, jnp.asarray([2, 0]))


def test_d18_numpy_index_array_in_jit():
    array = pld.from_values_and_labels(jnp.arange(4.0), [LABELS])
    result = jax.jit(lambda a: a[np.array([2, 0])])(array)
    np.testing.assert_array_equal(result.values(), [2.0, 0.0])


# D19: a chain of jitted calls compares no label rows and runs no join.
def test_d19_chain_of_jitted_calls(join_count, monkeypatch):
    comparisons = {"rows": 0}
    original = labels_module.labels_are_equal

    def counting(left, right, **kwargs):
        if left is not right:
            comparisons["rows"] += 1
        return original(left, right, **kwargs)

    function = jax.jit(lambda a: pld.sin(a))
    array = pld.from_values_and_labels(jnp.arange(4.0), [LABELS])
    array = function(array)
    monkeypatch.setattr(labels_module, "labels_are_equal", counting)
    for _ in range(5):
        array = function(array)
    assert comparisons["rows"] == 0
    assert join_count["joins"] == 0


# D20: NumPy scalars of each type are scalar operands.
@pytest.mark.parametrize("scalar_type", [np.float32, np.float64, np.int8, np.int64])
@pytest.mark.parametrize("array_type", [ValueArrayType.NUMPY, ValueArrayType.JAX])
@pytest.mark.parametrize("scalar_on_left", [False, True])
def test_d20_numpy_scalar_operand(scalar_type, array_type, scalar_on_left):
    array = _array(np.arange(4, dtype=np.int8), array_type)
    scalar = scalar_type(2)
    result = (scalar * array) if scalar_on_left else (array * scalar)
    assert isinstance(result.values(), array_type.value)
    np.testing.assert_array_equal(
        np.asarray(result.values()), np.arange(4, dtype=np.int8) * 2
    )


# D21: NumPy functions do not give wrong results. A call either runs the polder function
# or raises an error.
def test_d21_numpy_functions_do_not_give_wrong_results():
    array = _array(np.arange(4.0))
    with pytest.raises(TypeError):
        np.ones(4) * array
    with pytest.raises(TypeError):
        array * np.ones(4)
    with pytest.raises(TypeError):
        np.asarray(array)
    with pytest.raises(TypeError):
        np.sort(array)
    assert np.sum(array).values() == 6.0
    np.testing.assert_allclose(np.sin(array).values(), np.sin(np.arange(4.0)))
    assert np.concatenate([array, array]).ndim == 1


def test_operator_functions_exist_for_each_operator():
    array = _array(np.arange(1.0, 5.0))
    for function in (operator.add, operator.sub, operator.mul, operator.truediv):
        assert function(array, array).shape() == (4,)
