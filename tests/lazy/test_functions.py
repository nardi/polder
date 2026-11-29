"""Tests for the functions of lazy arrays that need more than the case table."""

from __future__ import annotations

from typing import Any, cast

import numpy as np
import polars as pl
import pytest

import polder as pld
from polder.eager.labels import Labels
from polder.exceptions import UnlabeledAxisError
from polder.protocols.implementations import LAZY


def _frames(shape, names="abcd"):
    return [pl.DataFrame({name: np.arange(size)}) for name, size in zip(names, shape)]


def _pair(values, frames=None):
    """The same array in the eager and in the lazy implementation."""
    values = np.asarray(values)
    frames = frames or _frames(values.shape)
    return (
        pld.from_values_and_labels(values, frames),
        pld.from_values_and_labels(values, frames, implementation=LAZY),
    )


@pytest.fixture(params=[False, True], ids=["lazy-frames", "eager-frames"])
def evaluation(request):
    """Run a test with lazy frames and with the eager evaluation setting."""
    with pld.config.use_eager_evaluation_for_lazy_arrays(request.param):
        yield request.param


# Elementwise functions -----------------------------------------------------------


def test_maximum_and_minimum_propagate_a_nan(evaluation):
    values = np.array([1.0, np.nan, 3.0, 4.0])
    other = np.array([2.0, 2.0, np.nan, 1.0])
    eager, lazy = _pair(values)
    eager_other, lazy_other = _pair(other)
    for function in (pld.maximum, pld.minimum):
        np.testing.assert_array_equal(
            function(lazy, lazy_other).values(), function(eager, eager_other).values()
        )


def test_where_with_scalar_branches_and_an_unlabeled_axis(evaluation):
    values = np.arange(6.0).reshape(2, 3)
    frames = _frames(values.shape)
    condition = pld.from_values_and_labels(
        np.array([[True, False, True]]), [None, frames[1]], implementation=LAZY
    )
    lazy = pld.from_values_and_labels(values, frames, implementation=LAZY)
    result = pld.where(condition, lazy, -1.0)
    np.testing.assert_array_equal(
        result.values(), np.where([[True, False, True]], values, -1.0)
    )
    assert [f is None for f in result.labels()] == [False, False]


def test_clip_with_one_limit_and_array_limits(evaluation):
    values = np.array([-2.0, 0.5, 3.0, 9.0])
    eager, lazy = _pair(values)
    np.testing.assert_array_equal(
        pld.clip(lazy, min=0.0).values(), np.clip(values, 0, None)
    )
    np.testing.assert_array_equal(
        pld.clip(lazy, max=2.0).values(), np.clip(values, None, 2)
    )
    upper = pld.from_values_and_labels(
        np.array([1.0, 1.0, 5.0, 5.0]), _frames((4,)), implementation=LAZY
    )
    np.testing.assert_array_equal(
        pld.clip(lazy, min=0.0, max=upper).values(), [0.0, 0.5, 3.0, 5.0]
    )


def test_hypot_does_not_overflow():
    values = np.array([1e200, 3.0, np.inf])
    eager, lazy = _pair(values)
    other_eager, other_lazy = _pair(np.array([1e200, 4.0, np.nan]))
    np.testing.assert_allclose(
        pld.hypot(lazy, other_lazy).values(), pld.hypot(eager, other_eager).values()
    )


def test_atan2_uses_the_native_function_of_duckdb():
    pytest.importorskip("duckdb")
    values = np.array([1.0, -1.0, 0.0])
    frames = _frames(values.shape)
    lazy = pld.from_values_and_labels(
        values, frames, implementation=LAZY, lazy_backend="duckdb"
    )
    np.testing.assert_allclose(
        pld.atan2(lazy, 2.0).values(), np.arctan2(values, 2.0), rtol=1e-12
    )
    np.testing.assert_allclose(
        pld.atan2(2.0, lazy).values(), np.arctan2(2.0, values), rtol=1e-12
    )


# Data types ----------------------------------------------------------------------


def test_astype_and_the_like_functions(evaluation):
    eager, lazy = _pair(np.arange(4.0))
    assert pld.astype(lazy, np.int8).values().dtype == np.int8
    assert pld.astype(lazy, "float32").values().dtype == np.float32
    assert pld.astype(lazy, np.float64, copy=False) is lazy
    assert pld.full_like(lazy, 7, dtype=np.int16).values().dtype == np.int16
    np.testing.assert_array_equal(pld.ones_like(lazy).values(), np.ones(4))
    assert pld.zeros_like(lazy)._indexed_labels is lazy._indexed_labels


def test_a_lazy_array_has_only_the_cpu_device():
    _, lazy = _pair(np.arange(4.0))
    assert pld.to_device(lazy, "cpu") is lazy
    with pytest.raises(ValueError, match="cpu"):
        pld.to_device(lazy, "cuda")


# Reductions ----------------------------------------------------------------------


def test_sum_and_prod_with_a_data_type(evaluation):
    values = np.arange(1, 7, dtype=np.int8).reshape(2, 3)
    eager, lazy = _pair(values)
    for function in (pld.sum, pld.prod):
        result = function(lazy, axis=1, dtype=np.int16)
        assert result.values().dtype == np.int16
        np.testing.assert_array_equal(
            result.values(), function(eager, axis=1, dtype=np.int16).values()
        )


def test_std_and_var_with_a_correction(evaluation):
    values = np.arange(12.0).reshape(3, 4) ** 2
    eager, lazy = _pair(values)
    for function in (pld.std, pld.var):
        np.testing.assert_allclose(
            function(lazy, axis=0, correction=1.0).values(),
            function(eager, axis=0, correction=1.0).values(),
        )


def test_min_max_and_the_positions_propagate_a_nan(evaluation):
    values = np.array([[3.0, np.nan, 1.0], [2.0, 5.0, 1.0]])
    eager, lazy = _pair(values)
    for function in (pld.min, pld.max, pld.argmin, pld.argmax):
        np.testing.assert_array_equal(
            function(lazy, axis=1).values(), function(eager, axis=1).values()
        )


def test_the_position_of_equal_values_is_the_first_one(evaluation):
    values = np.array([2.0, 1.0, 1.0, 2.0])
    _, lazy = _pair(values)
    assert int(pld.argmin(lazy)) == 1
    assert int(pld.argmax(lazy)) == 0
    assert pld.argmin(lazy).values().dtype == np.argmin(values).dtype


def test_the_position_functions_need_an_axis_for_many_dimensions():
    _, lazy = _pair(np.ones((2, 2)))
    with pytest.raises(ValueError, match="axis"):
        pld.argmax(lazy)


@pytest.mark.parametrize(
    "function", [pld.sum, pld.mean, pld.min, pld.prod, pld.count_nonzero]
)
def test_reductions_over_label_columns_equal_the_eager_reductions(function, evaluation):
    values = np.arange(1.0, 13.0).reshape(6, 2)
    frames = [
        pl.DataFrame({
            "city": ["a", "a", "b", "b", "c", "c"],
            "year": [1, 2, 1, 2, 1, 2],
        }),
        pl.DataFrame({"x": [0, 1]}),
    ]
    eager, lazy = _pair(values, frames)
    expected = function(eager, over={0: ["year"]})
    result = function(lazy, over={0: ["year"]})
    np.testing.assert_allclose(result.values(), expected.values())
    assert Labels(result.labels()) == Labels(expected.labels())
    # Reducing all columns is a reduction of the axis.
    whole = function(lazy, over={0: ["city", "year"]})
    np.testing.assert_allclose(whole.values(), function(eager, axis=0).values())


def test_reductions_over_label_columns_with_nulls_raise_when_computed():
    frames = [pl.DataFrame({"a": [1, None], "b": [1, 2]})]
    lazy = pld.from_values_and_labels(np.ones(2), frames, implementation=LAZY)
    with pytest.raises(ValueError, match="null"):
        pld.sum(lazy, over={0: ["b"]}).values()


def test_reduction_errors_that_do_not_depend_on_data():
    _, lazy = _pair(np.ones((2, 3)))
    with pytest.raises(ValueError, match="exclude"):
        pld.sum(lazy, axis=0, over={0: ["a"]})
    with pytest.raises(ValueError, match="keepdims"):
        pld.sum(lazy, keepdims=True, over={0: ["a"]})
    with pytest.raises(ValueError, match="one axis"):
        pld.sum(lazy, over={0: ["a"], 1: ["b"]})
    with pytest.raises(ValueError, match="not in the labels"):
        pld.sum(lazy, over={0: ["zzz"]})
    with pytest.raises(IndexError):
        pld.sum(lazy, axis=5)
    with pytest.raises(ValueError, match="repeated"):
        pld.sum(lazy, axis=(0, 0))
    unlabeled = pld.from_values_and_labels(
        np.ones((1, 3)), [None, _frames((3,))[0]], implementation=LAZY
    )
    with pytest.raises(UnlabeledAxisError):
        pld.sum(unlabeled, over={0: ["a"]})
    with pytest.raises(TypeError, match="dtype"):
        cast(Any, pld.mean)(lazy, dtype=np.float32)
    with pytest.raises(TypeError, match="Unexpected"):
        cast(Any, pld.sum)(lazy, correction=1.0)


def test_a_reduction_over_all_axes_has_zero_dimensions(evaluation):
    _, lazy = _pair(np.arange(6.0).reshape(2, 3))
    result = pld.sum(lazy)
    assert result.shape() == ()
    assert float(result) == 15.0
    kept = pld.sum(lazy, keepdims=True)
    assert kept.shape() == (1, 1)
    assert kept.labels(0) is None


def test_prod_uses_the_native_aggregation_of_duckdb():
    pytest.importorskip("duckdb")
    values = np.arange(1.0, 7.0).reshape(2, 3)
    frames = _frames(values.shape)
    lazy = pld.from_values_and_labels(
        values, frames, implementation=LAZY, lazy_backend="duckdb"
    )
    np.testing.assert_allclose(pld.prod(lazy, axis=1).values(), np.prod(values, axis=1))
    np.testing.assert_allclose(pld.prod(lazy).values(), np.prod(values))


def test_prod_without_a_native_aggregation_raises_not_implemented():
    pandas = pytest.importorskip("pandas")

    # The overloads of `from_values_and_labels` overflow the stack of the type checker
    # (ty 0.0.109) for a pandas frame, so the frame has the type `Any`.
    frame: Any = pandas.DataFrame({"a": np.arange(3)})
    with pld.config.use_eager_evaluation_for_lazy_arrays(True):
        lazy = pld.from_values_and_labels(np.ones(3), [frame], implementation=LAZY)
        with pytest.raises(NotImplementedError, match="convert"):
            pld.prod(lazy)
        assert float(pld.sum(lazy)) == 3.0


# Cumulative functions ------------------------------------------------------------


def test_cumulative_functions_follow_the_stored_order(evaluation):
    values = np.array([1.0, 2.0, 3.0])
    frames = [pl.DataFrame({"a": [5, 1, 3]})]
    eager, lazy = _pair(values, frames)
    for function in (pld.cumulative_sum, pld.cumulative_prod):
        np.testing.assert_array_equal(function(lazy).values(), function(eager).values())


def test_cumulative_sum_with_a_data_type(evaluation):
    _, lazy = _pair(np.arange(4, dtype=np.int8))
    result = pld.cumulative_sum(lazy, dtype=np.float32)
    assert result.values().dtype == np.float32
    np.testing.assert_array_equal(result.values(), [0, 1, 3, 6])
