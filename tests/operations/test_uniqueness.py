"""Tests for the check that the rows of a label frame are unique, and for the state that
stores its result."""

from __future__ import annotations

import narwhals as nw
import numpy as np
import polars as pl
import pytest

import polder as pld
from polder.eager.labels import Labels, ensure_unique
from polder.exceptions import DuplicateLabelError


@pytest.fixture
def check_count(monkeypatch):
    """Count the checks for repeated rows."""
    counts = {"checks": 0}
    original = nw.DataFrame.is_duplicated

    def counting(self, *args, **kwargs):
        counts["checks"] += 1
        return original(self, *args, **kwargs)

    monkeypatch.setattr(nw.DataFrame, "is_duplicated", counting)
    return counts


def _array(ids, values=None):
    ids = list(ids)
    values = np.arange(len(ids), dtype=float) if values is None else values
    return pld.from_values_and_labels(values, [pl.DataFrame({"id": ids})])


def test_ensure_unique_stores_its_result(check_count):
    labels = Labels([nw.from_native(pl.DataFrame({"id": [0, 1, 2]}))])
    assert not labels.known_unique(0)
    ensure_unique(labels, 0)
    ensure_unique(labels, 0)
    assert labels.known_unique(0)
    assert check_count["checks"] == 1


def test_ensure_unique_raises_for_a_repeated_row(check_count):
    labels = Labels([nw.from_native(pl.DataFrame({"id": [0, 1, 1]}))])
    with pytest.raises(DuplicateLabelError):
        ensure_unique(labels, 0)
    assert not labels.known_unique(0)


def test_creation_and_equal_labels_run_no_check(check_count):
    first = _array([0, 1, 2])
    second = _array([0, 1, 2])
    first + first
    first + second
    assert check_count["checks"] == 0


def test_a_join_checks_each_frame_one_time(check_count):
    first = _array([0, 1, 2])
    second = _array([2, 0, 1])
    first + second
    assert check_count["checks"] == 2
    first + second
    assert check_count["checks"] == 2


def test_a_join_with_a_repeated_row_raises():
    first = _array([0, 1, 1])
    second = _array([1, 0, 1])
    with pytest.raises(DuplicateLabelError):
        first + second
    # The array with the repeated row combines with itself without a join.
    assert (first + first).shape() == (3,)


def test_alignment_stores_the_state_in_the_new_arrays(check_count):
    first = _array([0, 1, 2])
    second = _array([2, 0, 1])
    aligned_first, aligned_second = pld.align(first, second)
    assert aligned_first._labels.known_unique(0)
    assert aligned_second._labels.known_unique(0)
    pld.align(aligned_first, _array([1, 2, 0]))
    # Only the new frame needs a check.
    assert check_count["checks"] == 3


def test_operations_that_keep_the_rows_unique_pass_the_state_on(check_count):
    array = _array([0, 1, 2, 3])
    ensure_unique(array._labels, 0)
    assert check_count["checks"] == 1
    keeping = {
        "elementwise": array + 1.0,
        "unary": pld.sin(array),
        "flip": pld.flip(array),
        "roll": pld.roll(array, 1),
        "take": pld.take(array, np.array([3, 1])),
        "slice": array[1:],
        "mask": array[np.array([True, False, True, True])],
        "expression": array[nw.col("id") > 1],
        "sort": pld.sort_by_labels(array, 0, "id", descending=True),
        "expand_dims": pld.expand_dims(array, axis=0)[0],
    }
    for name, result in keeping.items():
        assert result._labels.known_unique(0), name
    assert check_count["checks"] == 1


def test_operations_that_can_repeat_a_row_do_not_pass_the_state_on():
    array = _array([0, 1, 2, 3])
    ensure_unique(array._labels, 0)
    assert not pld.take(array, np.array([1, 1]))._labels.known_unique(0)
    assert not array[np.array([0, 0, 1])]._labels.known_unique(0)
    assert not pld.concat([array, array])._labels.known_unique(0)


def test_axes_that_stay_after_a_reduction_keep_their_state():
    values = np.arange(6.0).reshape(2, 3)
    array = pld.from_values_and_labels(
        values, [pl.DataFrame({"a": [0, 1]}), pl.DataFrame({"b": [0, 1, 2]})]
    )
    ensure_unique(array._labels, 0)
    result = pld.sum(array, axis=1)
    assert result._labels.known_unique(0)
    transposed = array.T
    assert transposed._labels.known_unique(1)
    assert not transposed._labels.known_unique(0)


def test_reducing_over_label_columns_gives_unique_groups():
    labels = pl.DataFrame({"g": ["a", "a", "b"], "m": [0, 1, 0]})
    array = pld.from_values_and_labels(np.arange(3.0), [labels])
    assert pld.sum(array, over={0: ["m"]})._labels.known_unique(0)


def test_pivot_checks_for_a_repeated_row_without_a_join_of_the_unique_rows():
    labels = pl.DataFrame({"x": [0, 0, 1, 1, 1], "t": [0, 1, 0, 1, 1]})
    array = pld.from_values_and_labels(np.arange(5.0), [labels])
    with pytest.raises(DuplicateLabelError, match="repeated row"):
        array.pivot(axis_labels_to_pivot={0: ["t"]})


def test_pivot_and_unpivot_results_are_known_to_be_unique(check_count):
    labels = pl.DataFrame({"x": [0, 0, 1, 1], "t": [0, 1, 0, 1]})
    array = pld.from_values_and_labels(np.arange(4.0), [labels])
    pivoted = array.pivot(axis_labels_to_pivot={0: ["t"]})
    assert pivoted._labels.known_unique(0)
    assert pivoted._labels.known_unique(1)
    merged = pivoted.unpivot(axes_to_merge=[(0, 1)])
    assert merged._labels.known_unique(0)
    assert check_count["checks"] == 0


def test_unpivot_of_axes_that_share_a_column_name_raises():
    array = pld.from_values_and_labels(
        np.ones((2, 2)),
        [pl.DataFrame({"id": [0, 1]}), pl.DataFrame({"id": [0, 1]})],
    )
    with pytest.raises(ValueError, match="share the column names"):
        array.unpivot(axes_to_merge=[(0, 1)])


def test_the_state_is_not_part_of_the_equality_of_labels():
    frame = nw.from_native(pl.DataFrame({"id": [0, 1]}))
    known = Labels([frame], unique_axes=[0])
    unknown = Labels([frame])
    assert known == unknown
    assert hash(known) == hash(unknown)
