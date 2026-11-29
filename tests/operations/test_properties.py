"""Property tests with generated labels and values."""

from __future__ import annotations

import numpy as np
import polars as pl
from hypothesis import given, settings
from hypothesis import strategies as st
from hypothesis.extra import numpy as hypothesis_numpy

import polder as pld
from polder.eager.labels import Labels


@st.composite
def labeled_arrays(draw, min_dims: int = 1, max_dims: int = 3):
    """Draw a frame-labeled array with unique integer and string labels on each axis."""
    shape = tuple(
        draw(st.integers(1, 4)) for _ in range(draw(st.integers(min_dims, max_dims)))
    )
    values = draw(
        hypothesis_numpy.arrays(
            np.float64, shape, elements=st.floats(-10, 10, allow_nan=False)
        )
    )
    labels = []
    for axis, size in enumerate(shape):
        ids = draw(st.permutations(range(size)))
        labels.append(
            pl.DataFrame({f"id{axis}": ids, f"name{axis}": [f"n{i}" for i in ids]})
        )
    return pld.from_values_and_labels(values, labels)


@given(
    array=labeled_arrays(),
    name=st.sampled_from(["sum", "mean", "min", "max", "prod"]),
    data=st.data(),
)
@settings(max_examples=40, deadline=None)
def test_a_reduction_with_keepdims_broadcasts_in_a_binary_operation(array, name, data):
    axis = data.draw(st.integers(0, array.ndim - 1))
    reduced = getattr(pld, name)(array, axis=axis, keepdims=True)
    result = array - reduced
    expected = array.values() - getattr(np, name)(
        array.values(), axis=axis, keepdims=True
    )
    np.testing.assert_allclose(result.values(), expected, rtol=1e-9, atol=1e-9)
    assert Labels(result.labels()) == Labels(array.labels())


@given(array=labeled_arrays(), data=st.data())
@settings(max_examples=40, deadline=None)
def test_an_elementwise_function_does_not_depend_on_the_label_order(array, data):
    """The result is the same labeled array when the labels of an operand are shuffled."""
    order = tuple(
        np.array(data.draw(st.permutations(range(size)))) for size in array.shape()
    )
    shuffled = array[order]
    expected = array + array * 2.0
    result = array + shuffled * 2.0
    aligned_result, aligned_expected = pld.align(result, expected)
    np.testing.assert_allclose(aligned_result.values(), aligned_expected.values())


@given(array=labeled_arrays(), data=st.data())
@settings(max_examples=40, deadline=None)
def test_a_reduction_does_not_depend_on_the_label_order(array, data):
    axis = data.draw(st.integers(0, array.ndim - 1))
    order = tuple(
        np.array(data.draw(st.permutations(range(size)))) for size in array.shape()
    )
    shuffled = array[order]
    expected = pld.sum(array, axis=axis)
    result = pld.sum(shuffled, axis=axis)
    aligned_result, aligned_expected = pld.align(result, expected)
    np.testing.assert_allclose(
        aligned_result.values(), aligned_expected.values(), rtol=1e-9, atol=1e-9
    )


@given(array=labeled_arrays(min_dims=2), data=st.data())
@settings(max_examples=40, deadline=None)
def test_permute_dims_followed_by_the_inverse_permutation_is_the_identity(array, data):
    axes = tuple(data.draw(st.permutations(range(array.ndim))))
    inverse = tuple(int(i) for i in np.argsort(axes))
    result = pld.permute_dims(pld.permute_dims(array, axes), inverse)
    assert result.equals(array)


@given(array=labeled_arrays(), data=st.data())
@settings(max_examples=40, deadline=None)
def test_concat_followed_by_slices_at_the_input_sizes_returns_the_inputs(array, data):
    axis = data.draw(st.integers(0, array.ndim - 1))
    size = array.shape()[axis]
    cut = data.draw(st.integers(1, size)) if size > 1 else 1
    if size < 2:
        return
    prefix = (slice(None),) * axis
    first, second = (
        array[prefix + (slice(0, cut),)],
        array[prefix + (slice(cut, None),)],
    )
    joined = pld.concat([first, second], axis=axis)
    assert joined.equals(array)
    assert array[prefix + (slice(0, cut),)].equals(first)


@given(
    n_x=st.integers(1, 4),
    n_t=st.integers(1, 4),
    values=st.data(),
)
@settings(max_examples=30, deadline=None)
def test_unpivot_after_pivot_returns_the_input(n_x, n_t, values):
    x, t = np.meshgrid(np.arange(n_x), np.arange(n_t), indexing="ij")
    order = values.draw(st.permutations(range(n_x * n_t)))
    labels = pl.DataFrame({"x": x.reshape(-1)[order], "t": t.reshape(-1)[order]})
    data = np.arange(n_x * n_t, dtype=float)[order]
    array = pld.from_values_and_labels(data, [labels])
    result = array.pivot(axis_labels_to_pivot={0: ["t"]}).unpivot(
        axes_to_merge=[(0, 1)]
    )
    # The pivot keeps the order of the first appearance, so the round trip can reorder rows.
    aligned_result, aligned_array = pld.align(result, array)
    assert aligned_result.equals(aligned_array)
