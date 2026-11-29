from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING, Any

import numpy as np

import polder.operations.axes as operation_module
import polder.operations.dispatch as dispatch
from polder.eager.align import align, combined_labels
from polder.eager.indexing import contiguous_slice, take_positions
from polder.eager.labels import Labels
from polder.eager.value_array import index_axis
from polder.exceptions import UnlabeledAxisError
from polder.utils.axis import AxisArgument, normalize_axes, normalize_axis

if TYPE_CHECKING:
    from polder.eager.array import AnyEagerFrameLabeledArray


def select_along_axis[ArrayT: AnyEagerFrameLabeledArray](
    array: ArrayT, axis: int, positions: np.ndarray, values: Any = None
) -> ArrayT:
    """Select or reorder the entries of one axis by their positions.

    The label frame is indexed with the positions, and so are the values, unless the caller
    passes the new values. The rows stay unique when they were unique and no position is
    repeated.

    Raises:
        UnlabeledAxisError: If the axis has no labels and the result would have more than
            one entry.
    """
    frame = array._labels[axis]
    labels = list(array._labels)
    unique = [array._labels.known_unique(i) for i in range(len(labels))]
    if frame is None:
        if len(positions) != 1:
            raise UnlabeledAxisError(
                f"Cannot select {len(positions)} entries from the unlabeled axis {axis}."
            )
    else:
        labels[axis] = frame[positions, :]
        unique[axis] = unique[axis] and len(np.unique(positions)) == len(positions)
    if values is None:
        selection = contiguous_slice(positions, increasing=False)
        values = index_axis(
            array.array_namespace,
            array._values,
            axis,
            selection if selection is not None else positions,
        )
    new_labels = Labels.derive(
        labels,
        array._labels,
        unique_axes=[i for i, is_unique in enumerate(unique) if is_unique],
    )
    return type(array)(new_labels, values)


def permute_dims[ArrayT: AnyEagerFrameLabeledArray](
    array: ArrayT, /, axes: tuple[int, ...]
) -> ArrayT:
    ndim = len(array._labels)
    permutation = tuple(normalize_axis(axis, ndim) for axis in axes)
    if sorted(permutation) != list(range(ndim)):
        raise ValueError(
            f"The axes {axes} are not a permutation of the {ndim} axes of the array."
        )
    values = array.array_namespace.permute_dims(array._values, permutation)
    labels = Labels.derive(
        tuple(array._labels[axis] for axis in permutation), array._labels
    )
    return type(array)(labels, values)


def moveaxis[ArrayT: AnyEagerFrameLabeledArray](
    array: ArrayT, source: int | tuple[int, ...], destination: int | tuple[int, ...], /
) -> ArrayT:
    ndim = len(array._labels)
    sources = [
        normalize_axis(a, ndim)
        for a in ((source,) if isinstance(source, int) else source)
    ]
    destinations = [
        normalize_axis(a, ndim)
        for a in ((destination,) if isinstance(destination, int) else destination)
    ]
    if len(sources) != len(destinations):
        raise ValueError(
            "`source` and `destination` must have the same number of axes."
        )
    if len(set(sources)) != len(sources) or len(set(destinations)) != len(destinations):
        raise ValueError("`source` and `destination` must not repeat an axis.")
    # The axes that stay keep their order. Each moved axis is inserted at its destination.
    permutation = [axis for axis in range(ndim) if axis not in sources]
    for destination_axis, source_axis in sorted(zip(destinations, sources)):
        permutation.insert(destination_axis, source_axis)
    return permute_dims(array, tuple(permutation))


def matrix_transpose[ArrayT: AnyEagerFrameLabeledArray](array: ArrayT, /) -> ArrayT:
    return array.mT


def expand_dims[ArrayT: AnyEagerFrameLabeledArray](
    array: ArrayT, /, *, axis: int = 0
) -> ArrayT:
    ndim = len(array._labels)
    if not -ndim - 1 <= axis <= ndim:
        raise IndexError(
            f"Axis {axis} is out of range for an array with {ndim} dimensions."
        )
    position = axis % (ndim + 1)
    values = array.array_namespace.expand_dims(array._values, axis=position)
    labels = [*array._labels[:position], None, *array._labels[position:]]
    return type(array)(Labels.derive(labels, array._labels), values)


def squeeze[ArrayT: AnyEagerFrameLabeledArray](
    array: ArrayT, /, axis: int | tuple[int, ...]
) -> ArrayT:
    ndim = len(array._labels)
    axes = normalize_axes(axis, ndim)
    for position in axes:
        if array._labels[position] is not None:
            raise ValueError(
                f"Cannot squeeze the labeled axis {position}, because its label row would "
                "be lost. Remove the axis with an integer index."
            )
        if array._values.shape[position] != 1:
            raise ValueError(
                f"Cannot squeeze the axis {position}, because its size is "
                f"{array._values.shape[position]} and not 1."
            )
    values = array.array_namespace.squeeze(array._values, axis=axes)
    labels = [frame for i, frame in enumerate(array._labels) if i not in axes]
    return type(array)(Labels.derive(labels, array._labels), values)


def flip[ArrayT: AnyEagerFrameLabeledArray](
    array: ArrayT, /, *, axis: AxisArgument = None
) -> ArrayT:
    axes = normalize_axes(axis, len(array._labels))
    result = array
    for position in axes:
        size = array._values.shape[position]
        result = select_along_axis(result, position, np.arange(size)[::-1], values=None)
    return result


def roll[ArrayT: AnyEagerFrameLabeledArray](
    array: ArrayT,
    /,
    shift: int | tuple[int, ...],
    *,
    axis: int | tuple[int, ...] | None = None,
) -> ArrayT:
    ndim = len(array._labels)
    if axis is None:
        if ndim != 1:
            raise ValueError(
                "The argument `axis` is required for an array that does not have 1 "
                f"dimension, but this array has {ndim}."
            )
        axis = 0
    shifts = (shift,) if isinstance(shift, int) else tuple(shift)
    axes = (axis,) if isinstance(axis, int) else tuple(axis)
    if len(shifts) != len(axes):
        raise ValueError("`shift` and `axis` must have the same number of entries.")
    result = array
    for position, amount in zip(axes, shifts, strict=True):
        position = normalize_axis(position, ndim)
        size = array._values.shape[position]
        result = select_along_axis(
            result, position, np.roll(np.arange(size), amount), values=None
        )
    return result


def take[ArrayT: AnyEagerFrameLabeledArray](
    array: ArrayT, indices: Any, /, *, axis: int | None = None
) -> ArrayT:
    ndim = len(array._labels)
    if axis is None:
        if ndim != 1:
            raise ValueError(
                "The argument `axis` is required for an array that does not have 1 "
                f"dimension, but this array has {ndim}."
            )
        axis = 0
    axis = normalize_axis(axis, ndim)
    positions = take_positions(indices, array._values.shape[axis])
    return select_along_axis(array, axis, positions)


def sort_by_labels[ArrayT: AnyEagerFrameLabeledArray](
    array: ArrayT, axis: int, by: str | Sequence[str], descending: bool = False
) -> ArrayT:
    axis = normalize_axis(axis, len(array._labels))
    frame = array._labels[axis]
    if frame is None:
        raise UnlabeledAxisError(f"Cannot sort the unlabeled axis {axis} by labels.")
    columns = [by] if isinstance(by, str) else list(by)
    unknown = [column for column in columns if column not in frame.columns]
    if unknown:
        raise ValueError(
            f"The label columns {unknown} are not in the labels of axis {axis}, which "
            f"has the columns {frame.columns}."
        )
    # The stored position is the last sort key, so that equal rows keep their order.
    order = frame.with_row_index("__position").sort(
        [*columns, "__position"], descending=[descending] * len(columns) + [False]
    )
    positions = order["__position"].to_numpy().astype(np.int64)
    if np.array_equal(positions, np.arange(len(positions))):
        # The axis is sorted already, so the array keeps its labels and values.
        return array
    return select_along_axis(array, axis, positions)


def broadcast_arrays[ArrayT: AnyEagerFrameLabeledArray](
    *arrays: ArrayT,
) -> tuple[ArrayT, ...]:
    aligned = align(*arrays)
    if not aligned:
        return ()
    xp = aligned[0].array_namespace
    values = xp.broadcast_arrays(*(array._values for array in aligned))
    labels = combined_labels(*aligned)
    return tuple(
        type(array)(labels, value) for array, value in zip(aligned, values, strict=True)
    )


def register_operations(array_class: type) -> None:
    """Register the functions for the eager array class."""
    for name in operation_module.__all__:
        dispatch.register(getattr(operation_module, name), array_class, globals()[name])
