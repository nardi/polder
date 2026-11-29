from __future__ import annotations

from typing import TYPE_CHECKING

import narwhals as nw
import numpy as np

import polder.operations.difference as operation_module
import polder.operations.dispatch as dispatch
from polder.eager.indexing import contiguous_slice
from polder.eager.labels import Labels
from polder.eager.value_array import index_axis
from polder.exceptions import UnlabeledAxisError
from polder.utils.axis import normalize_axis

if TYPE_CHECKING:
    from polder.eager.array import AnyEagerFrameLabeledArray


def diff[ArrayT: AnyEagerFrameLabeledArray](
    array: ArrayT, /, *, axis: int = -1, n: int = 1
) -> ArrayT:
    axis = normalize_axis(axis, len(array._labels))
    if n < 0:
        raise ValueError(
            f"The number of differences must not be negative, but it is {n}."
        )
    if n == 0:
        return array
    frame = array._labels[axis]
    if frame is None:
        raise UnlabeledAxisError(
            f"Cannot difference along the unlabeled axis {axis}, because the labels define "
            "the order of the entries."
        )
    schema = frame.schema
    not_numeric = [
        column
        for column in frame.columns
        if not (schema[column].is_numeric() or schema[column].is_temporal())
    ]
    if not_numeric:
        raise TypeError(
            f"Cannot difference the label columns {not_numeric}, because their types "
            f"{[str(schema[column]) for column in not_numeric]} have no difference. All "
            "label columns of the axis are differenced. Move other columns to another axis "
            "with `pivot` first."
        )

    # The stored position is the last sort key, so that equal rows keep their order.
    order = frame.with_row_index("__position").sort([*frame.columns, "__position"])
    positions = order["__position"].to_numpy().astype(np.int64)
    sorted_frame = frame[positions, :]
    if np.array_equal(positions, np.arange(len(positions))):
        sorted_values = array._values
    else:
        selection = contiguous_slice(positions, increasing=False)
        sorted_values = index_axis(
            array.array_namespace,
            array._values,
            axis,
            selection if selection is not None else positions,
        )

    # The difference is applied n times to the sorted labels, without a new sort. Each
    # application leaves a null in the first row, so the first n rows are removed.
    differences = sorted_frame
    for _ in range(n):
        differences = differences.select(nw.all().diff())
    labels = list(array._labels)
    labels[axis] = differences[n:, :]
    values = array.array_namespace.diff(sorted_values, axis=axis, n=n)
    return type(array)(Labels.derive(labels, array._labels), values)


def register_operations(array_class: type) -> None:
    """Register the function for the eager array class."""
    dispatch.register(operation_module.diff, array_class, diff)
