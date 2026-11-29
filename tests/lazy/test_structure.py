"""Tests for the internal structure of lazy arrays.

The tests cover the defects D11 to D16 of the development plan, the deferred checks, the
index selection of `values` and the number of collects and joins."""

from __future__ import annotations

import narwhals as nw
import numpy as np
import polars as pl
import pytest

import polder as pld
from polder.exceptions import DuplicateLabelError, LabelAlignmentError
from polder.protocols.implementations import LAZY


@pytest.fixture(params=[False, True], ids=["lazy-frames", "eager-frames"])
def evaluation(request):
    """Run a test with lazy frames and with the eager evaluation setting."""
    with pld.config.use_eager_evaluation_for_lazy_arrays(request.param):
        yield request.param


def _lazy(values, *frames, **kwargs):
    return pld.from_values_and_labels(
        np.asarray(values), list(frames), implementation=LAZY, **kwargs
    )


def _labels(name="a", rows=None):
    return pl.DataFrame({name: np.arange(4) if rows is None else rows})


# D11 -----------------------------------------------------------------------------


def test_d11_auto_align_off_checks_the_order_instead_of_reordering(evaluation):
    left = _lazy([1.0, 2.0, 3.0], _labels(rows=[0, 1, 2]))
    reversed_ = _lazy([30.0, 20.0, 10.0], _labels(rows=[2, 1, 0]))
    with pld.config.auto_align(False):
        result = left + reversed_
        with pytest.raises(LabelAlignmentError, match="different order"):
            result.values()
        same_order = left + _lazy([1.0, 1.0, 1.0], _labels(rows=[0, 1, 2]))
        np.testing.assert_array_equal(same_order.values(), [2.0, 3.0, 4.0])
    np.testing.assert_array_equal((left + reversed_).values(), [11.0, 22.0, 33.0])


# D12 -----------------------------------------------------------------------------


def test_d12_different_label_rows_raise_when_the_array_is_computed(evaluation):
    left = _lazy([1.0, 2.0, 3.0], _labels(rows=[0, 1, 2]))
    right = _lazy([1.0, 2.0, 3.0], _labels(rows=[0, 1, 9]))
    result = left + right
    for call in (result.values, result.labels, result.shape, result.collect):
        with pytest.raises(LabelAlignmentError, match="different rows"):
            call()


def test_d12_different_row_counts_raise(evaluation):
    left = _lazy([1.0, 2.0, 3.0], _labels(rows=[0, 1, 2]))
    right = _lazy([1.0, 2.0], _labels(rows=[0, 1]))
    with pytest.raises(LabelAlignmentError, match="different rows"):
        (left + right).values()


def test_d12_duplicate_reference_rows_raise_a_duplicate_error(evaluation):
    left = _lazy([1.0, 2.0, 3.0], _labels(rows=[0, 0, 1]))
    right = _lazy([1.0, 2.0, 3.0], _labels(rows=[0, 1, 0]))
    with pytest.raises(DuplicateLabelError, match="duplicate rows"):
        (left + right).values()


def test_the_checks_of_the_operands_stay_in_later_results(evaluation):
    left = _lazy([1.0, 2.0, 3.0], _labels(rows=[0, 1, 2]))
    right = _lazy([1.0, 2.0, 3.0], _labels(rows=[0, 1, 9]))
    later = -((left + right) * 2.0)
    with pytest.raises(LabelAlignmentError):
        later.values()


def test_collect_evaluates_the_checks_and_removes_them():
    left = _lazy([1.0, 2.0, 3.0], _labels(rows=[0, 1, 2]))
    right = _lazy([3.0, 2.0, 1.0], _labels(rows=[2, 1, 0]))
    collected = (left + right).collect()
    assert collected._checks == ()
    np.testing.assert_array_equal(collected.values(), [2.0, 4.0, 6.0])


# D13 -----------------------------------------------------------------------------


def test_d13_zero_dimensional_arrays(evaluation):
    array = pld.from_values_and_labels(np.array(2.5), [], implementation=LAZY)
    assert array.shape() == ()
    assert array.ndim == 0
    assert float(array) == 2.5
    np.testing.assert_array_equal((array + 1.0).values(), np.array(3.5))
    np.testing.assert_array_equal((array * array).values(), np.array(6.25))
    assert (array + 1.0).shape() == ()


# D14 -----------------------------------------------------------------------------


def test_d14_the_index_columns_have_one_data_type(evaluation):
    array = _lazy(np.ones((2, 3)), _labels("a", [0, 1]), _labels("b", [0, 1, 2]))
    result = array + array
    for frame in (array._values, result._values):
        schema = frame.collect_schema()
        assert schema["__index0"] == nw.Int64
        assert schema["__index1"] == nw.Int64
    assert result._shape.collect_schema()["axis"] == nw.Int64
    assert result._shape.collect_schema()["size"] == nw.Int64


def test_d14_pyarrow_label_frames_support_operations():
    pa = pytest.importorskip("pyarrow")
    values = np.arange(6.0).reshape(2, 3)
    frames = [
        pa.table({"a": np.arange(2), "x": [5, 6]}),
        pa.table({"b": np.arange(3)}),
    ]
    array = pld.from_values_and_labels(values, frames, implementation=LAZY)
    shuffled = array + array
    np.testing.assert_array_equal(shuffled.values(), values * 2)
    pivoted = array.pivot(axis_labels_to_pivot={0: ["x"]}, fill_value=0.0)
    assert pivoted.shape() == (2, 2, 3)
    merged = pivoted.unpivot(axes_to_merge=[(0, 1)])
    assert merged.shape() == (4, 3)
    assert (array + 1.0).shape() == (2, 3)


# D15 -----------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("dtype", "scalar"),
    [(np.int8, 1), (np.uint8, 1), (np.float32, 1.0), (np.int16, 2), (np.float32, 2)],
)
def test_d15_a_scalar_keeps_the_data_type_of_the_array(dtype, scalar, evaluation):
    values = np.arange(3).astype(dtype)
    eager = pld.from_values_and_labels(values, [_labels(rows=[0, 1, 2])])
    lazy = _lazy(values, _labels(rows=[0, 1, 2]))
    for operation in (
        lambda x: x + scalar,
        lambda x: scalar + x,
        lambda x: x * scalar,
        lambda x: x - scalar,
        lambda x: x < scalar,
    ):
        expected = operation(eager).values()
        result = operation(lazy).values()
        assert result.dtype == expected.dtype
        np.testing.assert_array_equal(result, expected)


def test_d15_boolean_arrays_stay_boolean(evaluation):
    values = np.array([True, False, True])
    lazy = _lazy(values, _labels(rows=[0, 1, 2]))
    for result in (lazy & lazy, lazy | lazy, lazy ^ lazy, ~lazy):
        assert result.values().dtype == np.bool_
        assert result.dtype() == np.bool_


def test_d15_the_data_types_of_unary_functions_follow_numpy(evaluation):
    values = np.array([1.0, 4.0, 9.0], dtype=np.float32)
    lazy = _lazy(values, _labels(rows=[0, 1, 2]))
    assert pld.sqrt(lazy).values().dtype == np.float32
    assert pld.isnan(lazy).values().dtype == np.bool_
    integers = _lazy(np.array([1, -2, 3], dtype=np.int8), _labels(rows=[0, 1, 2]))
    assert abs(integers).values().dtype == np.int8
    assert (-integers).values().dtype == np.int8


def test_d15_an_operation_of_two_arrays_has_the_numpy_data_type(evaluation):
    left = _lazy(np.arange(3, dtype=np.int8), _labels(rows=[0, 1, 2]))
    right = _lazy(np.arange(3, dtype=np.int16), _labels(rows=[0, 1, 2]))
    assert (left + right).values().dtype == np.int16
    assert (left / left).values().dtype == np.float64


# D16 -----------------------------------------------------------------------------


def test_d16_a_lazy_engine_can_be_selected():
    duckdb = pytest.importorskip("duckdb")
    values = np.arange(4.0)
    array = _lazy(values, _labels(), lazy_backend="duckdb")
    assert isinstance(array._values.to_native(), duckdb.DuckDBPyRelation)
    np.testing.assert_array_equal((array + array).values(), values * 2)
    np.testing.assert_array_equal((array + 1.0).values(), values + 1)
    assert array.labels(0).implementation.is_polars()
    assert array.shape() == (4,)


def test_d16_conversion_and_frame_creation_accept_the_lazy_engine():
    duckdb = pytest.importorskip("duckdb")
    eager = pld.from_values_and_labels(np.arange(4.0), [_labels()])
    converted = pld.convert(eager, implementation=LAZY, lazy_backend="duckdb")
    assert isinstance(converted._values.to_native(), duckdb.DuckDBPyRelation)
    frame = pl.DataFrame({"a": np.arange(4), "value": np.arange(4.0)})
    from_frame = pld.from_frame(
        nw.from_native(frame), implementation=LAZY, lazy_backend="duckdb"
    )
    assert isinstance(from_frame._values.to_native(), duckdb.DuckDBPyRelation)
    np.testing.assert_array_equal(from_frame.values(), np.arange(4.0))


# Index selection -----------------------------------------------------------------


@pytest.mark.parametrize(
    "index",
    [
        0,
        -1,
        (slice(None), slice(1, None)),
        (slice(None), [2, 0]),
        (None, 1),
        (Ellipsis, 1),
        (slice(None), np.array([True, False, True])),
        (slice(None), slice(None, None, -1)),
        (slice(None), 1, slice(None, 3)),
        Ellipsis,
    ],
    ids=str,
)
def test_values_with_an_index_equal_the_values_of_numpy(index, evaluation):
    values = np.arange(24.0).reshape(2, 3, 4)
    array = _lazy(
        values,
        _labels("a", [0, 1]),
        _labels("b", [0, 1, 2]),
        _labels("c", [0, 1, 2, 3]),
    )
    np.testing.assert_array_equal(array.values[index], values[index])


def test_values_with_an_index_collect_only_the_selected_rows(monkeypatch):
    values = np.arange(24.0).reshape(2, 3, 4)
    array = _lazy(
        values,
        _labels("a", [0, 1]),
        _labels("b", [0, 1, 2]),
        _labels("c", [0, 1, 2, 3]),
    )
    sizes = []
    original = nw.LazyFrame.collect

    def collect(self, *args, **kwargs):
        result = original(self, *args, **kwargs)
        sizes.append(len(result))
        return result

    monkeypatch.setattr(nw.LazyFrame, "collect", collect)
    array.shape()
    sizes.clear()
    array.values[1]
    assert max(sizes) == 12


def test_values_with_an_index_outside_the_array_raise_an_error():
    array = _lazy(np.arange(3.0), _labels(rows=[0, 1, 2]))
    with pytest.raises(IndexError):
        array.values[5]


# Collects and joins --------------------------------------------------------------


@pytest.fixture
def operation_counts(monkeypatch):
    """Count the collects and the joins of lazy frames."""
    counts = {"collect_all": 0, "collect": 0, "join": 0}
    original_collect_all = pl.collect_all
    original_collect = nw.LazyFrame.collect
    original_join = nw.LazyFrame.join

    def collect_all(*args, **kwargs):
        counts["collect_all"] += 1
        return original_collect_all(*args, **kwargs)

    def collect(self, *args, **kwargs):
        counts["collect"] += 1
        return original_collect(self, *args, **kwargs)

    def join(self, *args, **kwargs):
        counts["join"] += 1
        return original_join(self, *args, **kwargs)

    monkeypatch.setattr(pl, "collect_all", collect_all)
    monkeypatch.setattr(nw.LazyFrame, "collect", collect)
    monkeypatch.setattr(nw.LazyFrame, "join", join)
    return counts


def test_values_collect_the_values_and_the_shape_together(operation_counts):
    array = _lazy(
        np.arange(6.0).reshape(2, 3), _labels("a", [0, 1]), _labels("b", [0, 1, 2])
    )
    array.values()
    assert operation_counts["collect_all"] == 1
    assert operation_counts["collect"] == 0


def test_the_values_of_an_array_with_checks_collect_the_checks_once(operation_counts):
    left = _lazy([1.0, 2.0, 3.0], _labels(rows=[0, 1, 2]))
    right = _lazy([3.0, 2.0, 1.0], _labels(rows=[2, 1, 0]))
    result = left + right
    result.values()
    assert operation_counts["collect"] == 1
    assert operation_counts["collect_all"] == 1


def test_the_same_label_objects_add_no_join_for_the_labels(operation_counts):
    array = _lazy(
        np.arange(6.0).reshape(2, 3), _labels("a", [0, 1]), _labels("b", [0, 1, 2])
    )
    operation_counts["join"] = 0
    result = array + array
    # One join for the values and one for the shape.
    assert operation_counts["join"] == 2
    operation_counts["join"] = 0
    (result + array) * array
    assert operation_counts["join"] == 4
    assert result._checks == ()


def test_equal_labels_in_different_objects_need_joins(operation_counts):
    left = _lazy(np.arange(3.0), _labels(rows=[0, 1, 2]))
    right = _lazy(np.arange(3.0), _labels(rows=[0, 1, 2]))
    operation_counts["join"] = 0
    result = left + right
    assert operation_counts["join"] > 2
    assert len(result._checks) > 0


def test_a_scalar_operand_adds_no_join(operation_counts):
    array = _lazy(np.arange(3.0), _labels(rows=[0, 1, 2]))
    operation_counts["join"] = 0
    array + 1.0
    1.0 - array
    assert operation_counts["join"] == 0


@pytest.mark.parametrize("shape", [(2, 1), (1, 2), (2, 2), (3, 1, 1)])
def test_arrays_with_as_many_entries_as_axes_keep_their_index_columns(shape):
    values = np.arange(np.prod(shape), dtype=float).reshape(shape)
    lazy = pld.from_values_and_labels(values, [None] * len(shape), implementation=LAZY)
    np.testing.assert_array_equal(lazy.values(), values)
    assert tuple(lazy.shape()) == shape
