"""Tests for the functions that change the axes of an array, and for the functions that
join and split arrays."""

from __future__ import annotations

from typing import Any, cast

import jax
import jax.numpy as jnp
import numpy as np
import polars as pl
import pytest

import polder as pld
from polder.exceptions import LabelAlignmentError, UnlabeledAxisError

from ..utils import ValueArrayType, cast_value_array

VALUES = np.arange(24.0).reshape(2, 3, 4)
FRAMES = [
    pl.DataFrame({"a": [0, 1]}),
    pl.DataFrame({"b": [0, 1, 2]}),
    pl.DataFrame({"c": [0, 1, 2, 3]}),
]


def _array(value_array_type=ValueArrayType.NUMPY, values=VALUES, frames=FRAMES):
    return pld.from_values_and_labels(
        cast_value_array(values, value_array_type), frames
    )


def _column(array, axis, name):
    frame = array.labels(axis)
    assert frame is not None
    return frame[name].to_list()


def test_permute_dims_errors():
    array = _array()
    with pytest.raises(ValueError, match="permutation"):
        pld.permute_dims(array, (0, 0, 1))
    with pytest.raises(ValueError, match="permutation"):
        pld.permute_dims(array, (0, 1))
    with pytest.raises(IndexError):
        pld.permute_dims(array, (0, 1, 3))


def test_permute_dims_accepts_negative_axes():
    result = pld.permute_dims(_array(), (-1, 0, 1))
    assert result.shape() == (4, 2, 3)
    assert _column(result, 0, "c") == [0, 1, 2, 3]


def test_moveaxis_with_tuples_and_errors():
    array = _array()
    result = pld.moveaxis(array, (0, 1), (2, 0))
    np.testing.assert_array_equal(result.values(), np.moveaxis(VALUES, (0, 1), (2, 0)))
    assert [frame.columns for frame in result.labels()] == [["b"], ["c"], ["a"]]
    with pytest.raises(ValueError, match="same number"):
        pld.moveaxis(array, (0, 1), 2)
    with pytest.raises(ValueError, match="repeat"):
        pld.moveaxis(array, (0, 0), (1, 2))


def test_matrix_transpose_is_the_transpose_of_the_last_two_axes():
    array = _array()
    assert pld.matrix_transpose(array).equals(array.mT)


def test_expand_dims_with_negative_axes_and_errors():
    array = _array()
    assert pld.expand_dims(array, axis=-1).shape() == (2, 3, 4, 1)
    assert pld.expand_dims(array, axis=3).shape() == (2, 3, 4, 1)
    assert pld.expand_dims(array, axis=0).labels(0) is None
    with pytest.raises(IndexError):
        pld.expand_dims(array, axis=4)
    # An index with `None` has the same result.
    assert pld.expand_dims(array, axis=1).equals(array[:, None])


def test_squeeze_rejects_a_labeled_axis_even_when_its_size_is_one():
    single = pld.from_values_and_labels(
        np.ones((1, 2)), [pl.DataFrame({"x": [7]}), pl.DataFrame({"y": [0, 1]})]
    )
    with pytest.raises(ValueError, match="labeled axis 0"):
        pld.squeeze(single, axis=0)
    # The user removes the axis with an integer index, which keeps no label row.
    assert single[0].shape() == (2,)


def test_squeeze_rejects_a_labeled_axis_in_a_tuple_of_axes():
    array = pld.expand_dims(_array(), axis=0)
    with pytest.raises(ValueError, match="labeled axis 1"):
        pld.squeeze(array, axis=(0, 1))


def test_squeeze_of_several_axes():
    array = pld.expand_dims(pld.expand_dims(_array(), axis=0), axis=0)
    assert pld.squeeze(array, axis=(0, 1)).shape() == (2, 3, 4)


def test_flip_all_axes_and_the_labels_move_with_the_entries(value_array_type):
    array = _array(value_array_type)
    result = pld.flip(array)
    np.testing.assert_array_equal(np.asarray(result.values()), np.flip(VALUES))
    assert _column(result, 2, "c") == [3, 2, 1, 0]
    aligned_result, aligned_array = pld.align(result, array)
    assert aligned_result.equals(aligned_array)


def test_flip_and_roll_only_change_the_stored_order():
    array = _array()
    for result in (pld.flip(array, axis=1), pld.roll(array, 2, axis=2)):
        # Each label row moves with its entry, so a difference is zero after alignment.
        assert float(pld.sum(abs(array - result))) == 0.0


def test_roll_errors_and_the_default_axis():
    array = _array()
    with pytest.raises(ValueError, match="axis"):
        pld.roll(array, 1)
    with pytest.raises(ValueError, match="same number"):
        pld.roll(array, (1, 2), axis=0)
    vector = pld.from_values_and_labels(np.arange(4.0), [FRAMES[2]])
    assert _column(pld.roll(vector, 1), 0, "c") == [3, 0, 1, 2]


def test_take_with_negative_and_repeated_indices():
    array = _array()
    result = pld.take(array, np.array([-1, 0, 0]), axis=2)
    np.testing.assert_array_equal(result.values(), np.take(VALUES, [-1, 0, 0], axis=2))
    assert _column(result, 2, "c") == [3, 0, 0]


def test_take_errors():
    array = _array()
    with pytest.raises(IndexError):
        pld.take(array, np.array([4]), axis=2)
    with pytest.raises(ValueError, match="axis"):
        pld.take(array, np.array([0]))
    with pytest.raises(TypeError):
        pld.take(array, np.array([True, False, True, False]), axis=2)


def test_take_with_a_jax_index():
    array = _array()
    result = pld.take(array, jnp.asarray([2, 1]), axis=1)
    assert _column(result, 1, "b") == [2, 1]
    jax_array = _array(ValueArrayType.JAX)
    with pytest.raises(TypeError, match="concrete"):
        jax.jit(lambda a, i: pld.take(a, i, axis=1))(jax_array, jnp.asarray([2, 1]))


def test_take_from_an_unlabeled_axis():
    array = pld.from_values_and_labels(np.ones((1, 2)), [None, FRAMES[0]])
    assert pld.take(array, np.array([0]), axis=0).shape() == (1, 2)
    with pytest.raises(UnlabeledAxisError):
        pld.take(array, np.array([0, 0]), axis=0)


def test_sort_by_labels_with_ties_keeps_the_stored_order():
    frame = pl.DataFrame({"group": ["b", "a", "b", "a"], "id": [0, 1, 2, 3]})
    array = pld.from_values_and_labels(np.arange(4.0), [frame])
    result = pld.sort_by_labels(array, 0, "group")
    assert _column(result, 0, "id") == [1, 3, 0, 2]
    np.testing.assert_array_equal(result.values(), [1.0, 3.0, 0.0, 2.0])
    descending = pld.sort_by_labels(array, 0, "group", descending=True)
    assert _column(descending, 0, "id") == [0, 2, 1, 3]


def test_sort_by_labels_with_several_columns():
    frame = pl.DataFrame({"x": [1, 0, 1, 0], "y": [3, 2, 1, 0]})
    array = pld.from_values_and_labels(np.arange(4.0), [frame])
    result = pld.sort_by_labels(array, 0, ["x", "y"])
    assert _column(result, 0, "y") == [0, 2, 1, 3]


def test_sort_by_labels_result_is_equal_to_the_input_after_alignment():
    frame = pl.DataFrame({"id": [3, 1, 2, 0]})
    array = pld.from_values_and_labels(np.arange(4.0), [frame])
    result = pld.sort_by_labels(array, 0, "id")
    aligned_result, aligned_array = pld.align(result, array)
    assert aligned_result.equals(aligned_array)


def test_sort_by_labels_returns_the_array_when_it_is_sorted():
    array = _array()
    assert pld.sort_by_labels(array, 1, "b") is array


def test_sort_by_labels_errors():
    array = _array()
    with pytest.raises(ValueError, match="unknown"):
        pld.sort_by_labels(array, 1, "unknown")
    unlabeled = pld.expand_dims(array, axis=0)
    with pytest.raises(UnlabeledAxisError):
        pld.sort_by_labels(unlabeled, 0, "a")


def test_sort_by_labels_under_jit():
    array = pld.from_values_and_labels(
        jnp.arange(4.0), [pl.DataFrame({"id": [3, 1, 2, 0]})]
    )
    result = jax.jit(lambda a: pld.sort_by_labels(a, 0, "id"))(array)
    assert _column(result, 0, "id") == [0, 1, 2, 3]
    np.testing.assert_array_equal(result.values(), [3.0, 1.0, 2.0, 0.0])


def test_concat_aligns_the_other_axes():
    first = _array(frames=[FRAMES[0], FRAMES[1], FRAMES[2]])
    second_frames = [FRAMES[0], FRAMES[1], pl.DataFrame({"c": [4, 5]})]
    second = pld.from_values_and_labels(np.ones((2, 3, 2)), second_frames)
    shuffled = second[np.array([1, 0]), np.array([2, 0, 1])]
    result = pld.concat([first, shuffled], axis=2)
    assert result.shape() == (2, 3, 6)
    assert _column(result, 2, "c") == [0, 1, 2, 3, 4, 5]
    assert _column(result, 0, "a") == [0, 1]
    np.testing.assert_array_equal(result.values()[..., :4], VALUES)
    np.testing.assert_array_equal(result.values()[..., 4:], np.ones((2, 3, 2)))


def test_concat_errors():
    array = _array()
    other_columns = pld.from_values_and_labels(
        np.ones((2, 3, 1)), [FRAMES[0], FRAMES[1], pl.DataFrame({"z": [9]})]
    )
    with pytest.raises(LabelAlignmentError, match="columns"):
        pld.concat([array, other_columns], axis=2)
    other_type = pld.from_values_and_labels(
        np.ones((2, 3, 1)), [FRAMES[0], FRAMES[1], pl.DataFrame({"c": ["x"]})]
    )
    with pytest.raises(LabelAlignmentError, match="data types"):
        pld.concat([array, other_type], axis=2)
    other_rows = pld.from_values_and_labels(
        np.ones((2, 3, 1)),
        [FRAMES[0], pl.DataFrame({"b": [0, 1, 7]}), pl.DataFrame({"c": [9]})],
    )
    with pytest.raises(LabelAlignmentError):
        pld.concat([array, other_rows], axis=2)
    with pytest.raises(ValueError, match="at least one"):
        pld.concat([], axis=0)
    with pytest.raises(LabelAlignmentError, match="dimensions"):
        pld.concat([array, array[0]], axis=0)
    unlabeled = pld.expand_dims(array, axis=0)
    with pytest.raises(UnlabeledAxisError):
        pld.concat([unlabeled, unlabeled], axis=0)
    with pytest.raises(TypeError):
        pld.concat([array, cast(Any, 1.0)], axis=0)


def test_concat_of_one_array_and_with_negative_axis():
    array = _array()
    assert pld.concat([array], axis=-1).equals(array)


def test_concat_under_jit():
    first = pld.from_values_and_labels(
        jnp.ones((2, 1)), [FRAMES[0], pl.DataFrame({"c": [0]})]
    )
    second = pld.from_values_and_labels(
        jnp.zeros((2, 1)), [FRAMES[0], pl.DataFrame({"c": [1]})]
    )
    result = jax.jit(lambda a, b: pld.concat([a, b], axis=1))(first, second)
    np.testing.assert_array_equal(result.values(), [[1.0, 0.0], [1.0, 0.0]])
    assert _column(result, 1, "c") == [0, 1]


def test_stack_and_unstack_round_trip(value_array_type):
    first = _array(value_array_type)
    second = _array(value_array_type, values=VALUES * 2)[np.array([1, 0])]
    labels = pl.DataFrame({"kind": ["x", "y"]})
    stacked = pld.stack([first, second], labels=labels, axis=1)
    assert stacked.shape() == (2, 2, 3, 4)
    assert _column(stacked, 1, "kind") == ["x", "y"]
    np.testing.assert_array_equal(np.asarray(stacked.values())[:, 1], VALUES * 2)
    parts = pld.unstack(stacked, axis=1)
    assert len(parts) == 2
    assert parts[0].equals(first)
    aligned_second, aligned_part = pld.align(second, parts[1])
    assert aligned_second.equals(aligned_part)


def test_stack_errors():
    array = _array()
    with pytest.raises(ValueError, match="one row for each array"):
        pld.stack([array, array], labels=pl.DataFrame({"kind": ["x"]}))
    with pytest.raises(IndexError):
        pld.stack([array], labels=pl.DataFrame({"kind": ["x"]}), axis=5)
    with pytest.raises(LabelAlignmentError):
        pld.stack([array, array[0]], labels=pl.DataFrame({"kind": ["x", "y"]}))


def test_stack_under_jit():
    array = pld.from_values_and_labels(jnp.arange(2.0), [FRAMES[0]])
    labels = pl.DataFrame({"kind": ["x", "y"]})
    result = jax.jit(lambda a: pld.stack([a, a * 2.0], labels=labels))(array)
    assert result.shape() == (2, 2)


def test_unstack_of_an_unlabeled_axis():
    array = pld.expand_dims(_array(), axis=0)
    (part,) = pld.unstack(array, axis=0)
    assert part.equals(_array())


def test_broadcast_arrays_gives_the_broadcast_axis_the_labels_of_the_other_array():
    array = _array()
    reduced = pld.sum(array, axis=1, keepdims=True)
    broadcast_reduced, broadcast_array = pld.broadcast_arrays(reduced, array)
    assert broadcast_reduced.shape() == broadcast_array.shape() == (2, 3, 4)
    assert _column(broadcast_reduced, 1, "b") == [0, 1, 2]
    assert broadcast_reduced.labels() == broadcast_array.labels()
    np.testing.assert_array_equal(
        broadcast_reduced.values(),
        np.broadcast_to(VALUES.sum(axis=1, keepdims=True), (2, 3, 4)),
    )


def test_broadcast_arrays_aligns_the_arrays():
    array = _array()
    shuffled = array[np.array([1, 0]), np.array([2, 1, 0])]
    first, second = pld.broadcast_arrays(array, shuffled)
    assert first.labels() == second.labels()
    np.testing.assert_array_equal(first.values(), second.values())
    with pytest.raises(ValueError, match="at least one"):
        pld.broadcast_arrays()


def test_lazy_arrays_have_no_axis_functions_yet():
    lazy = pld.from_values_and_labels(
        np.ones((2, 2)), [FRAMES[0], FRAMES[0]], implementation=pld.LAZY
    )
    for call in (
        lambda: pld.permute_dims(lazy, (1, 0)),
        lambda: pld.flip(lazy),
        lambda: pld.concat([lazy, lazy]),
        lambda: pld.sort_by_labels(lazy, 0, "a"),
    ):
        with pytest.raises(NotImplementedError, match="LazyFrameLabeledArray"):
            call()
