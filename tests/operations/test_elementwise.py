"""Tests for the elementwise functions with more than one operand."""

from __future__ import annotations

from typing import Any, cast

import jax
import jax.numpy as jnp
import numpy as np
import polars as pl
import pytest

import polder as pld
from polder.exceptions import LabelAlignmentError
from polder.protocols.implementations import EAGER, LAZY

from ..utils import ValueArrayType, cast_value_array
from .cases import _BINARY_FUNCTIONS

LABELS = pl.DataFrame({"id": np.arange(4)})


def _array(values, value_array_type=ValueArrayType.NUMPY, labels=None, **kwargs):
    values = cast_value_array(values, value_array_type)
    return pld.from_values_and_labels(
        values, [labels or LABELS] * values.ndim, **kwargs
    )


# The functions that take integers or booleans, and the other functions that take floats.
_INTEGER_FUNCTIONS = {
    "bitwise_and",
    "bitwise_or",
    "bitwise_xor",
    "bitwise_left_shift",
    "bitwise_right_shift",
}
_BOOLEAN_FUNCTIONS = {"logical_and", "logical_or", "logical_xor"}
_FLOAT_ONLY_FUNCTIONS = {
    "atan2",
    "hypot",
    "copysign",
    "logaddexp",
    "nextafter",
    "divide",
}


@pytest.mark.parametrize("name", list(_BINARY_FUNCTIONS))
@pytest.mark.parametrize("scalar_on_left", [False, True])
def test_a_scalar_operand_keeps_the_data_type_of_the_array(
    name, scalar_on_left, value_array_type
):
    """The data type of the result is the data type that the array library gives to the
    operation on the bare values and the scalar."""
    if name in _BOOLEAN_FUNCTIONS:
        dtypes, scalar = [np.bool_], True
    elif name in _INTEGER_FUNCTIONS:
        dtypes, scalar = [np.int8, np.int16, np.int32, np.uint8], 1
    elif name in _FLOAT_ONLY_FUNCTIONS:
        dtypes, scalar = [np.float32, np.float64], 1.5
    else:
        dtypes, scalar = [np.int8, np.int32, np.float32, np.float64], 1
    function = getattr(pld, name)
    for dtype in dtypes:
        values = cast_value_array(np.arange(1, 5).astype(dtype), value_array_type)
        array = pld.from_values_and_labels(values, [LABELS])
        xp = array.array_namespace
        bare = getattr(xp, name)
        result = function(scalar, array) if scalar_on_left else function(array, scalar)
        expected = bare(scalar, values) if scalar_on_left else bare(values, scalar)
        assert result.values().dtype == expected.dtype, (name, dtype)


def test_an_operand_that_is_not_an_array_or_a_scalar_raises_a_type_error():
    array = _array(np.arange(4.0))
    with pytest.raises(TypeError, match="add"):
        pld.add(array, cast(Any, "text"))
    # Without an array, there is no implementation to dispatch to.
    with pytest.raises(NotImplementedError):
        pld.add(1.0, 2.0)
    with pytest.raises(NotImplementedError):
        pld.add(cast(Any, "a"), cast(Any, "b"))


def test_arrays_of_different_implementations_raise_a_type_error():
    eager = _array(np.arange(4.0))
    lazy = _array(np.arange(4.0), implementation=LAZY)
    with pytest.raises(TypeError):
        pld.add(eager, lazy)
    with pytest.raises(TypeError):
        pld.add(lazy, eager)


def test_functions_without_a_lazy_implementation_name_the_class():
    lazy = _array(np.arange(4.0), implementation=LAZY)
    with pytest.raises(NotImplementedError, match="nextafter.*LazyFrameLabeledArray"):
        pld.nextafter(lazy, lazy)
    with pytest.raises(
        NotImplementedError, match="map_elementwise.*LazyFrameLabeledArray"
    ):
        pld.map_elementwise(np.sin, lazy)


def test_where_with_scalar_branches_and_with_labels_in_other_orders():
    values = np.arange(4.0)
    array = _array(values)
    condition = array > 1.5
    assert condition.values().dtype == np.bool_
    scalar_result = pld.where(condition, 10.0, -1.0)
    np.testing.assert_array_equal(
        scalar_result.values(), np.where(values > 1.5, 10.0, -1.0)
    )

    order = np.array([3, 1, 0, 2])
    shuffled_condition = condition[order]
    shuffled_other = _array(values * 2)[np.roll(order, 1)]
    result = pld.where(shuffled_condition, array, shuffled_other)
    aligned, expected = pld.align(
        result, pld.where(condition, array, _array(values * 2))
    )
    np.testing.assert_array_equal(aligned.values(), expected.values())


def test_where_needs_an_array_operand():
    with pytest.raises(NotImplementedError):
        pld.where(cast(Any, True), 1.0, 2.0)


@pytest.mark.parametrize(
    "arguments, expected",
    [
        ({"min": 1.0}, np.array([1.0, 1.0, 2.0, 3.0])),
        ({"max": 2.0}, np.array([0.0, 1.0, 2.0, 2.0])),
        ({"min": 1.0, "max": 2.0}, np.array([1.0, 1.0, 2.0, 2.0])),
        ({}, np.array([0.0, 1.0, 2.0, 3.0])),
    ],
)
def test_clip_with_scalar_and_missing_limits(arguments, expected, value_array_type):
    array = _array(np.arange(4.0), value_array_type)
    result = pld.clip(array, **arguments)
    np.testing.assert_array_equal(np.asarray(result.values()), expected)
    assert result.labels(0)["id"].to_list() == [0, 1, 2, 3]


def test_misaligned_operands_raise_when_auto_align_is_off():
    array = _array(np.arange(4.0))
    shuffled = array[np.array([3, 1, 2, 0])]
    with pld.config.auto_align(False):
        with pytest.raises(LabelAlignmentError):
            pld.where(array > 1.0, array, shuffled)
        with pytest.raises(LabelAlignmentError):
            pld.clip(array, min=shuffled)


def test_the_result_of_a_function_has_the_label_objects_of_its_operands():
    array = _array(np.arange(4.0))
    assert pld.maximum(array, array)._labels is array._labels
    assert pld.where(array > 1.0, array, 0.0)._labels is array._labels
    assert pld.clip(array, min=1.0)._labels is array._labels


def test_map_elementwise_applies_the_function_one_time_to_the_values(value_array_type):
    calls = []

    def function(values):
        calls.append(values.shape)
        return values * 2

    array = _array(np.arange(4.0), value_array_type)
    result = pld.map_elementwise(function, array)
    assert calls == [(4,)]
    np.testing.assert_array_equal(np.asarray(result.values()), np.arange(4.0) * 2)
    assert result._labels is array._labels


def test_map_elementwise_aligns_the_arrays(value_array_type):
    array = _array(np.arange(4.0), value_array_type)
    shuffled = array[np.array([3, 1, 0, 2])]
    result = pld.map_elementwise(lambda a, b: a - b, array, shuffled)
    np.testing.assert_array_equal(np.asarray(result.values()), np.zeros(4))


def test_map_elementwise_rejects_a_function_that_changes_the_shape():
    array = _array(np.arange(4.0))
    with pytest.raises(ValueError, match="changed the shape"):
        pld.map_elementwise(lambda values: values[:2], array)
    with pytest.raises(ValueError, match="changed the shape"):
        pld.map_elementwise(lambda values: values.sum(keepdims=True), array)


def test_map_elementwise_check_finds_a_function_that_is_not_elementwise():
    array = _array(np.array([3.0, 1.0, 2.0, 0.0]))
    pld.map_elementwise(np.sin, array, check=True)
    pld.map_elementwise(np.negative, array, check=True)
    with pytest.raises(ValueError, match="not elementwise"):
        pld.map_elementwise(np.sort, array, check=True)
    with pytest.raises(ValueError, match="not elementwise"):
        pld.map_elementwise(np.cumsum, array, check=True)
    # Without the check, the function is applied and the labels are wrong.
    wrong = pld.map_elementwise(np.sort, array)
    assert wrong.labels(0)["id"].to_list() == [0, 1, 2, 3]


def test_map_elementwise_needs_eager_arrays():
    with pytest.raises(TypeError):
        pld.map_elementwise(np.sin, _array(np.arange(4.0)), cast(Any, 1.0))
    lazy = _array(np.arange(4.0), implementation=LAZY)
    with pytest.raises(NotImplementedError, match="LazyFrameLabeledArray"):
        pld.map_elementwise(np.sin, lazy)


def test_map_elementwise_under_jit_and_check_under_jit():
    array = _array(np.arange(4.0), ValueArrayType.JAX)
    result = jax.jit(lambda a: pld.map_elementwise(jnp.sin, a))(array)
    np.testing.assert_allclose(result.values(), np.sin(np.arange(4.0)), rtol=1e-6)
    with pytest.raises(TypeError):
        jax.jit(lambda a: pld.map_elementwise(jnp.sin, a, check=True))(array)


def test_the_operator_forms_and_the_function_forms_agree(value_array_type):
    first = _array(np.arange(1.0, 5.0), value_array_type)
    second = _array(np.arange(5.0, 9.0), value_array_type)
    pairs = [
        (first + second, pld.add(first, second)),
        (first - second, pld.subtract(first, second)),
        (first * second, pld.multiply(first, second)),
        (first / second, pld.divide(first, second)),
        (first // second, pld.floor_divide(first, second)),
        (first % second, pld.remainder(first, second)),
        (first**second, pld.pow(first, second)),
        (first < second, pld.less(first, second)),
        (first == second, pld.equal(first, second)),
    ]
    for operator_result, function_result in pairs:
        assert operator_result.equals(function_result)


def test_eager_is_the_default_implementation_of_the_functions():
    assert _array(np.arange(4.0)).__class__ is pld.EagerFrameLabeledArray
    assert EAGER != LAZY
