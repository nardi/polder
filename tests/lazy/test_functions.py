"""Tests for the functions of lazy arrays that need more than the case table."""

from __future__ import annotations

from typing import Any, cast

import narwhals as nw
import numpy as np
import polars as pl
import pytest

import polder as pld
from polder.eager.labels import Labels
from polder.exceptions import UnlabeledAxisError
from polder.lazy.native import _MODULES as native_modules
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


def test_prod_without_a_native_aggregation_raises_not_implemented(monkeypatch):
    pandas = pytest.importorskip("pandas")
    # Remove the native module of pandas, to get a backend without native expressions.
    monkeypatch.delitem(native_modules, nw.Implementation.PANDAS)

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


# Axis functions, joins and differences --------------------------------------------


def _labels(array, axis):
    """The labels of a labeled axis as a dictionary of lists."""
    frame = array.labels(axis)
    assert frame is not None
    return frame.to_dict(as_series=False)


def _same(eager, lazy):
    """Check that a lazy result has the labels, the values and the data type of the eager
    result."""
    assert lazy.shape() == eager.shape()
    assert lazy.values().dtype == eager.values().dtype
    np.testing.assert_array_equal(lazy.values(), eager.values())
    for axis in range(len(eager.shape())):
        eager_labels, lazy_labels = eager.labels(axis), lazy.labels(axis)
        if eager_labels is None:
            assert lazy_labels is None
        else:
            assert lazy_labels is not None
            assert lazy_labels.to_dict(as_series=False) == eager_labels.to_dict(
                as_series=False
            )


def test_roll_with_a_negative_shift_and_a_shift_larger_than_the_axis():
    eager, lazy = _pair(np.arange(5.0))
    for shift in (-1, -7, 3, 12):
        _same(pld.roll(eager, shift), pld.roll(lazy, shift))


def test_flip_and_roll_of_an_unlabeled_axis_of_size_one():
    eager = pld.expand_dims(_pair(np.arange(3.0))[0], axis=0)
    lazy = pld.expand_dims(_pair(np.arange(3.0))[1], axis=0)
    _same(pld.flip(eager, axis=0), pld.flip(lazy, axis=0))
    _same(pld.roll(eager, 2, axis=0), pld.roll(lazy, 2, axis=0))


def test_flip_of_an_unlabeled_axis_with_several_entries_raises_when_computed():
    lazy = pld.from_values_and_labels(np.ones(3), [None], implementation=LAZY)
    with pytest.raises(ValueError, match="more than one entry"):
        pld.flip(lazy).values()


def test_squeeze_of_an_axis_that_is_not_of_size_one_raises_when_computed():
    lazy = pld.from_values_and_labels(
        np.ones((2, 3)), [pl.DataFrame({"a": [0, 1]}), None], implementation=LAZY
    )
    with pytest.raises(ValueError, match="size is not 1"):
        pld.squeeze(lazy, axis=1).values()


def test_take_with_an_index_outside_of_the_axis_raises_when_computed():
    _, lazy = _pair(np.arange(3.0))
    with pytest.raises(IndexError):
        pld.take(lazy, np.array([0, 3])).values()
    with pytest.raises(IndexError):
        pld.take(lazy, np.array([-4])).values()


def test_take_rejects_a_boolean_index():
    _, lazy = _pair(np.arange(3.0))
    with pytest.raises(TypeError):
        pld.take(lazy, np.array([True, False, True]))


def test_sort_by_labels_keeps_the_order_of_equal_rows_in_both_directions():
    frame = pl.DataFrame({"k": [2, 1, 2, 1, 2], "i": [0, 1, 2, 3, 4]})
    eager, lazy = _pair(np.arange(5.0), [frame])
    for descending in (False, True):
        _same(
            pld.sort_by_labels(eager, 0, "k", descending=descending),
            pld.sort_by_labels(lazy, 0, "k", descending=descending),
        )
    _same(
        pld.sort_by_labels(eager, 0, ["k", "i"], descending=True),
        pld.sort_by_labels(lazy, 0, ["k", "i"], descending=True),
    )


def test_sort_by_labels_errors():
    _, lazy = _pair(np.arange(3.0))
    with pytest.raises(ValueError, match="not in the labels"):
        pld.sort_by_labels(lazy, 0, "missing")
    unlabeled = pld.expand_dims(lazy, axis=0)
    with pytest.raises(UnlabeledAxisError):
        pld.sort_by_labels(unlabeled, 0, "a")


def test_permute_dims_and_moveaxis_errors():
    _, lazy = _pair(np.ones((2, 3, 4)))
    with pytest.raises(ValueError, match="not a permutation"):
        pld.permute_dims(lazy, (0, 0, 1))
    with pytest.raises(ValueError, match="same number"):
        pld.moveaxis(lazy, (0, 1), 2)
    with pytest.raises(IndexError):
        pld.expand_dims(lazy, axis=4)


def test_concat_promotes_the_data_type_and_adds_the_sizes():
    first = pld.from_values_and_labels(
        np.arange(2, dtype=np.int8),
        [pl.DataFrame({"a": [0, 1]})],
        implementation=LAZY,
    )
    second = pld.from_values_and_labels(
        np.arange(3, dtype=np.float32),
        [pl.DataFrame({"a": [5, 6, 7]})],
        implementation=LAZY,
    )
    result = pld.concat([first, second])
    assert result.shape() == (5,)
    assert result.values().dtype == np.float32
    assert _labels(result, 0)["a"] == [0, 1, 5, 6, 7]


def test_concat_errors():
    _, lazy = _pair(np.ones((2, 2)))
    unlabeled = pld.expand_dims(lazy[0], axis=0)
    with pytest.raises(UnlabeledAxisError):
        pld.concat([unlabeled, unlabeled], axis=0)
    other_columns = pld.from_values_and_labels(
        np.ones((2, 2)),
        [pl.DataFrame({"x": [0, 1]}), pl.DataFrame({"b": [0, 1]})],
        implementation=LAZY,
    )
    with pytest.raises(pld.exceptions.LabelAlignmentError, match="different columns"):
        pld.concat([lazy, other_columns])
    other_types = pld.from_values_and_labels(
        np.ones((2, 2)),
        [pl.DataFrame({"a": ["x", "y"]}), pl.DataFrame({"b": [0, 1]})],
        implementation=LAZY,
    )
    with pytest.raises(pld.exceptions.LabelAlignmentError, match="data types"):
        pld.concat([lazy, other_types])


def test_concat_of_arrays_with_different_unlabeled_sizes_raises_when_computed():
    first = pld.from_values_and_labels(
        np.ones((1, 2)), [pl.DataFrame({"a": [0]}), None], implementation=LAZY
    )
    second = pld.from_values_and_labels(
        np.ones((1, 3)), [pl.DataFrame({"a": [1]}), None], implementation=LAZY
    )
    with pytest.raises(ValueError, match="different sizes"):
        pld.concat([first, second]).values()


def test_stack_checks_the_number_of_label_rows():
    _, lazy = _pair(np.ones(2))
    with pytest.raises(ValueError, match="one row for each array"):
        pld.stack([lazy, lazy], labels=pl.DataFrame({"k": [0]}))


def test_stack_and_unstack_round_trip():
    eager, lazy = _pair(np.arange(6.0).reshape(2, 3))
    labels = pl.DataFrame({"k": ["x", "y"]})
    stacked_eager = pld.stack([eager, eager * 2.0], labels=labels, axis=-1)
    stacked_lazy = pld.stack([lazy, lazy * 2.0], labels=labels, axis=-1)
    _same(stacked_eager, stacked_lazy)
    for part_eager, part_lazy in zip(
        pld.unstack(stacked_eager, axis=2), pld.unstack(stacked_lazy, axis=2)
    ):
        _same(part_eager, part_lazy)


def test_broadcast_arrays_keeps_the_data_type_of_each_array():
    first = pld.from_values_and_labels(
        np.ones((2, 1), dtype=np.int8),
        [pl.DataFrame({"a": [0, 1]}), None],
        implementation=LAZY,
    )
    second = pld.from_values_and_labels(
        np.ones((2, 3)),
        [pl.DataFrame({"a": [0, 1]}), pl.DataFrame({"b": [0, 1, 2]})],
        implementation=LAZY,
    )
    broadcast_first, broadcast_second = pld.broadcast_arrays(first, second)
    assert broadcast_first.shape() == (2, 3)
    assert broadcast_first.values().dtype == np.int8
    assert broadcast_second.values().dtype == np.float64
    assert _labels(broadcast_first, 1) == {"b": [0, 1, 2]}


def test_diff_with_dates_gives_durations():
    import datetime

    days = [
        datetime.date(2024, 1, 1),
        datetime.date(2024, 1, 4),
        datetime.date(2024, 1, 5),
    ]
    eager, lazy = _pair(np.array([1.0, 4.0, 9.0]), [pl.DataFrame({"day": days})])
    _same(pld.diff(eager), pld.diff(lazy))


def test_diff_errors():
    _, lazy = _pair(np.arange(3.0), [pl.DataFrame({"a": ["x", "y", "z"]})])
    with pytest.raises(TypeError, match="have no difference"):
        pld.diff(lazy)
    with pytest.raises(ValueError, match="negative"):
        pld.diff(lazy, n=-1)
    unlabeled = pld.expand_dims(lazy, axis=0)
    with pytest.raises(UnlabeledAxisError):
        pld.diff(unlabeled, axis=0)


def test_diff_of_more_entries_than_the_axis_has_is_empty():
    eager, lazy = _pair(np.arange(3.0))
    _same(pld.diff(eager, n=5), pld.diff(lazy, n=5))


def test_diff_along_an_axis_of_a_matrix_with_shuffled_labels():
    frame = pl.DataFrame({"t": [3, 0, 7, 1]})
    eager, lazy = _pair(
        np.arange(8.0).reshape(4, 2), [frame, pl.DataFrame({"b": [0, 1]})]
    )
    _same(pld.diff(eager, axis=0), pld.diff(lazy, axis=0))


def test_tensordot_and_vecdot_keep_the_data_types_of_numpy():
    eager, lazy = _pair(np.arange(6, dtype=np.int8).reshape(2, 3))
    _same(pld.vecdot(eager, eager), pld.vecdot(lazy, lazy))
    _same(
        pld.tensordot(eager, eager, axes=((0, 1), (0, 1))),
        pld.tensordot(lazy, lazy, axes=((0, 1), (0, 1))),
    )
    _same(
        pld.tensordot(eager, eager, axes=0),
        pld.tensordot(lazy, lazy, axes=0),
    )


def test_tensordot_of_arrays_with_different_labels_on_a_contracted_axis_raises():
    _, first = _pair(np.ones(2), [pl.DataFrame({"a": [0, 1]})])
    _, second = _pair(np.ones(2), [pl.DataFrame({"a": [5, 6]})])
    with pytest.raises(pld.exceptions.LabelAlignmentError):
        pld.tensordot(first, second, axes=1).values()


_DUCKDB_FUNCTIONS = {
    "diff": lambda a: pld.diff(a),
    "sort_descending": lambda a: pld.sort_by_labels(a, 0, "t", descending=True),
    "roll": lambda a: pld.roll(a, -3, axis=0),
    "flip": lambda a: pld.flip(a, axis=1),
    "concat": lambda a: pld.concat([a, a], axis=0),
    "tensordot": lambda a: pld.tensordot(a, a, axes=((0,), (0,))),
    "vecdot": lambda a: pld.vecdot(a, a),
    "stack": lambda a: pld.stack([a, a], labels=pl.DataFrame({"k": [1, 2]})),
}


@pytest.mark.parametrize("name", list(_DUCKDB_FUNCTIONS))
def test_axis_functions_give_the_same_result_in_duckdb(name):
    pytest.importorskip("duckdb")
    values = np.arange(8.0).reshape(4, 2)
    frames = [pl.DataFrame({"t": [3, 0, 7, 1]}), pl.DataFrame({"b": [0, 1]})]
    eager = pld.from_values_and_labels(values, frames)
    lazy = pld.from_values_and_labels(
        values, frames, implementation=LAZY, lazy_backend="duckdb"
    )
    function = _DUCKDB_FUNCTIONS[name]
    _same(function(eager), function(lazy))


# Backends -------------------------------------------------------------------------


def test_integer_operations_match_numpy_on_each_backend(frame_backend):
    values = np.array([[5, -3, 7], [2, 9, -4]], dtype=np.int32)
    other = np.array([[3, 3, 1], [6, 2, 5]], dtype=np.int32)
    frames = frame_backend.labels([
        pl.DataFrame({"a": [0, 1]}),
        pl.DataFrame({"b": [0, 1, 2]}),
    ])
    arguments = frame_backend.lazy_arguments()
    first = pld.from_values_and_labels(values, frames, implementation=LAZY, **arguments)
    second = pld.from_values_and_labels(other, frames, implementation=LAZY, **arguments)
    for result, expected in [
        (first & second, values & other),
        (first | second, values | other),
        (first ^ second, values ^ other),
        (~first, ~values),
        (first // second, values // other),
        (first & 6, values & 6),
        (first // 4, values // 4),
    ]:
        assert result.values().dtype == expected.dtype
        np.testing.assert_array_equal(result.values(), expected)


def test_floor_division_of_floats_rounds_down_on_each_backend(frame_backend):
    values = np.array([5.5, -7.0, 7.0])
    other = np.array([2.0, 3.0, -2.0])
    frames = frame_backend.labels([pl.DataFrame({"a": [0, 1, 2]})])
    arguments = frame_backend.lazy_arguments()
    first = pld.from_values_and_labels(values, frames, implementation=LAZY, **arguments)
    second = pld.from_values_and_labels(other, frames, implementation=LAZY, **arguments)
    np.testing.assert_array_equal((first // second).values(), values // other)


def test_nan_values_are_not_missing_entries_with_pandas_labels(frame_backend):
    frames = frame_backend.labels([pl.DataFrame({"a": [0, 1, 2]})])
    lazy = pld.from_values_and_labels(
        np.array([1.0, np.nan, 3.0]),
        frames,
        implementation=LAZY,
        **frame_backend.lazy_arguments(),
    )
    np.testing.assert_array_equal(np.isnan(lazy.values()), [False, True, False])
    assert np.isnan(pld.min(lazy).values())
    assert np.isnan(pld.max(lazy).values())


def test_a_window_function_with_partitions_is_not_supported_on_pyarrow():
    pytest.importorskip("pyarrow")
    frames = [
        pl.DataFrame({"a": [0, 1]}).to_arrow(),
        pl.DataFrame({"b": [0, 1]}).to_arrow(),
    ]
    lazy = pld.from_values_and_labels(np.ones((2, 2)), frames, implementation=LAZY)
    with pytest.raises(NotImplementedError, match="PyArrow"):
        pld.cumulative_sum(lazy, axis=0).values()
    # An array with one dimension has no partitions.
    vector = pld.from_values_and_labels(
        np.ones(3), [pl.DataFrame({"a": [0, 1, 2]}).to_arrow()], implementation=LAZY
    )
    np.testing.assert_array_equal(pld.cumulative_sum(vector).values(), [1.0, 2.0, 3.0])
