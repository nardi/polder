"""Checks of the types that the public functions return.

`ty` checks the `assert_type` calls in CI, and pytest runs the functions so that each
call is also valid at runtime."""

from typing import Any, assert_type

import jax
import narwhals as nw
import numpy as np
import polars as pl

import polder as pld
from polder.eager.array import EagerFrameLabeledArray
from polder.lazy.array import LazyFrameLabeledArray

type NumpyArray = np.ndarray[tuple[Any, ...], np.dtype[Any]]
type PolarsLabels = nw.DataFrame[pl.DataFrame]

LABELS = pl.DataFrame({"i": [0, 1]})
NUMPY_VALUES: np.ndarray = np.zeros(2)
JAX_VALUES: jax.Array = jax.numpy.zeros(2)


def test_eager_numpy_creation():
    array = pld.from_values_and_labels(NUMPY_VALUES, [LABELS])
    assert_type(array, EagerFrameLabeledArray[PolarsLabels, NumpyArray])


def test_eager_jax_creation():
    array = pld.from_values_and_labels(JAX_VALUES, [LABELS])
    assert_type(array, EagerFrameLabeledArray[PolarsLabels, jax.Array])


def test_lazy_creation():
    array = pld.from_values_and_labels(NUMPY_VALUES, [LABELS], implementation=pld.LAZY)
    assert_type(array, LazyFrameLabeledArray[PolarsLabels, nw.LazyFrame[pl.LazyFrame]])


def test_values_accessors():
    array = pld.from_values_and_labels(NUMPY_VALUES, [LABELS])
    assert_type(array.values(), NumpyArray)
    assert_type(array.values[0], NumpyArray)


def test_label_and_shape_accessors():
    array = pld.from_values_and_labels(NUMPY_VALUES, [LABELS])
    assert_type(array.labels(), tuple[PolarsLabels | None, ...])
    assert_type(array.labels(0), PolarsLabels | None)
    assert_type(array.shape(), tuple[int, ...])


def test_conversion():
    eager = pld.from_values_and_labels(NUMPY_VALUES, [LABELS])
    lazy = pld.convert(eager, implementation=pld.LAZY)
    assert_type(lazy, LazyFrameLabeledArray[PolarsLabels, nw.LazyFrame[pl.LazyFrame]])
    back = pld.convert(lazy, implementation=pld.EAGER)
    assert_type(back, EagerFrameLabeledArray[PolarsLabels, NumpyArray])
    same = pld.convert(eager, implementation=pld.EAGER)
    assert_type(same, EagerFrameLabeledArray[PolarsLabels, NumpyArray])


def test_pivot_keeps_the_array_type():
    array = pld.from_values_and_labels(NUMPY_VALUES, [LABELS])
    pivoted = array.pivot(axis_labels_to_pivot={0: ["i"]})
    assert_type(pivoted, EagerFrameLabeledArray[PolarsLabels, NumpyArray])


def test_operators_and_unary_functions_keep_the_array_type():
    array = pld.from_values_and_labels(NUMPY_VALUES, [LABELS])
    expected = EagerFrameLabeledArray[PolarsLabels, NumpyArray]
    assert_type(array + array, expected)
    assert_type(array + 1.0, expected)
    assert_type(1.0 + array, expected)
    assert_type(-array, expected)
    assert_type(array @ array, expected)
    assert_type(pld.sin(array), expected)
    assert_type(pld.abs(array), expected)
    assert_type(array.equals(array), bool)


def test_align_keeps_the_array_type():
    array = pld.from_values_and_labels(NUMPY_VALUES, [LABELS])
    first, second = pld.align(array, array)
    assert_type(first, EagerFrameLabeledArray[PolarsLabels, NumpyArray])
    assert_type(second, EagerFrameLabeledArray[PolarsLabels, NumpyArray])


def test_accessors_and_conversions():
    matrix_values: np.ndarray = np.zeros((2, 2))
    array = pld.from_values_and_labels(matrix_values, [LABELS, LABELS])
    expected = EagerFrameLabeledArray[PolarsLabels, NumpyArray]
    assert_type(array.ndim, int)
    assert_type(array.size(), int)
    assert_type(array.T, expected)
    assert_type(array.mT, expected)
    assert_type(pld.astype(array, np.float32), expected)
    assert_type(pld.zeros_like(array), expected)
    assert_type(pld.full_like(array, 1.0), expected)


def test_elementwise_functions_keep_the_array_type():
    array = pld.from_values_and_labels(NUMPY_VALUES, [LABELS])
    expected = EagerFrameLabeledArray[PolarsLabels, NumpyArray]
    assert_type(pld.add(array, array), expected)
    assert_type(pld.add(1.0, array), expected)
    assert_type(pld.atan2(array, 2), expected)
    assert_type(pld.pow(array, 2), expected)
    assert_type(pld.where(array > 1.0, array, 0.0), expected)
    assert_type(pld.clip(array, min=0.0), expected)
    assert_type(pld.map_elementwise(np.sin, array), expected)


def test_reductions_keep_the_array_type():
    array = pld.from_values_and_labels(NUMPY_VALUES, [LABELS])
    expected = EagerFrameLabeledArray[PolarsLabels, NumpyArray]
    assert_type(pld.sum(array), expected)
    assert_type(pld.mean(array, axis=0, keepdims=True), expected)
    assert_type(pld.max(array, over={0: ["i"]}), expected)
    assert_type(pld.argmax(array), expected)
    assert_type(pld.cumulative_sum(array, axis=0), expected)
    assert_type(pld.std(array, correction=1.0), expected)


def test_axis_and_combining_functions():
    matrix_values: np.ndarray = np.zeros((2, 2))
    array = pld.from_values_and_labels(matrix_values, [LABELS, LABELS])
    expected = EagerFrameLabeledArray[PolarsLabels, NumpyArray]
    assert_type(pld.permute_dims(array, (1, 0)), expected)
    assert_type(pld.moveaxis(array, 0, 1), expected)
    assert_type(pld.expand_dims(array, axis=0), expected)
    assert_type(pld.flip(array), expected)
    assert_type(pld.roll(array, 1, axis=0), expected)
    assert_type(pld.take(array, np.array([0]), axis=0), expected)
    assert_type(pld.sort_by_labels(array, 0, "i"), expected)
    assert_type(pld.concat([array, array]), expected)
    assert_type(pld.stack([array, array], labels=LABELS), expected)
    assert_type(pld.unstack(array), tuple[expected, ...])
    assert_type(pld.broadcast_arrays(array, array), tuple[expected, ...])


def test_diff_keeps_the_array_type():
    array = pld.from_values_and_labels(NUMPY_VALUES, [LABELS])
    assert_type(pld.diff(array, n=2), EagerFrameLabeledArray[PolarsLabels, NumpyArray])


def test_products_keep_the_array_type():
    matrix_values: np.ndarray = np.zeros((2, 2))
    array = pld.from_values_and_labels(matrix_values, [LABELS, LABELS])
    expected = EagerFrameLabeledArray[PolarsLabels, NumpyArray]
    assert_type(pld.matmul(array, array), expected)
    assert_type(pld.tensordot(array, array, axes=1), expected)
    assert_type(pld.vecdot(array, array), expected)
