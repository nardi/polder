from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING, Any

import narwhals as nw

import polder.operations.combine as operation_module
import polder.operations.dispatch as dispatch
from polder.eager.align import align, combined_labels
from polder.eager.labels import Labels
from polder.exceptions import LabelAlignmentError, UnlabeledAxisError
from polder.utils.axis import normalize_axis

if TYPE_CHECKING:
    from polder.eager.array import AnyEagerFrameLabeledArray


def _check_arrays(arrays: Sequence[Any], name: str) -> list[Any]:
    """Return the arrays as a list, after a check that they are eager arrays."""
    # The array module imports this module, so the import cannot be at the top.
    from polder.eager.array import EagerFrameLabeledArray

    arrays = list(arrays)
    if not arrays:
        raise ValueError(f"`{name}` needs at least one array.")
    if not all(isinstance(array, EagerFrameLabeledArray) for array in arrays):
        raise TypeError(f"`{name}` needs eager arrays only.")
    ndims = {len(array._labels) for array in arrays}
    if len(ndims) != 1:
        raise LabelAlignmentError(
            f"Cannot combine arrays with different numbers of dimensions: {sorted(ndims)}."
        )
    return arrays


def concat[ArrayT: AnyEagerFrameLabeledArray](
    arrays: Sequence[ArrayT], /, *, axis: int = 0
) -> ArrayT:
    arrays = _check_arrays(arrays, "concat")
    ndim = len(arrays[0]._labels)
    axis = normalize_axis(axis, ndim)

    # All axes except the one that is joined must align.
    other_axes = tuple((i,) * len(arrays) for i in range(ndim) if i != axis)
    aligned = align(*arrays, axes=other_axes)

    frames = [array._labels[axis] for array in aligned]
    if any(frame is None for frame in frames):
        raise UnlabeledAxisError(
            f"Cannot join arrays along the axis {axis}, because it has no labels."
        )
    columns = list(frames[0].columns)
    if any(set(frame.columns) != set(columns) for frame in frames):
        raise LabelAlignmentError(
            "Cannot join arrays whose labels on the axis have different columns: "
            f"{[frame.columns for frame in frames]}."
        )
    try:
        joined = nw.concat([frame.select(columns) for frame in frames], how="vertical")
    except Exception as error:
        # The error type depends on the backend of the frames.
        raise LabelAlignmentError(
            "Cannot join arrays whose labels on the axis have different data types."
        ) from error

    values = aligned[0].array_namespace.concat(
        [array._values for array in aligned], axis=axis
    )
    labels = list(combined_labels(*aligned))
    labels[axis] = joined
    return type(aligned[0])(
        Labels.derive(labels, *(array._labels for array in aligned), unique_axes=[]),
        values,
    )


def stack[ArrayT: AnyEagerFrameLabeledArray](
    arrays: Sequence[ArrayT], /, *, labels: Any, axis: int = 0
) -> ArrayT:
    arrays = _check_arrays(arrays, "stack")
    frame = nw.from_native(labels, eager_only=True)
    if len(frame) != len(arrays):
        raise ValueError(
            f"The labels have {len(frame)} rows, but there are {len(arrays)} arrays. The "
            "labels need one row for each array."
        )
    ndim = len(arrays[0]._labels)
    if not -ndim - 1 <= axis <= ndim:
        raise IndexError(
            f"Axis {axis} is out of range for an array with {ndim} dimensions."
        )
    position = axis % (ndim + 1)

    aligned = align(*arrays)
    values = aligned[0].array_namespace.stack(
        [array._values for array in aligned], axis=position
    )
    result_labels = list(combined_labels(*aligned))
    result_labels.insert(position, frame)
    new_labels = Labels.derive(result_labels, *(array._labels for array in aligned))
    return type(aligned[0])(new_labels, values)


def unstack[ArrayT: AnyEagerFrameLabeledArray](
    array: ArrayT, /, *, axis: int = 0
) -> tuple[ArrayT, ...]:
    axis = normalize_axis(axis, len(array._labels))
    prefix = (slice(None),) * axis
    return tuple(array[prefix + (i,)] for i in range(array._values.shape[axis]))


def register_operations(array_class: type) -> None:
    """Register the functions for the eager array class."""
    for name in operation_module.__all__:
        dispatch.register(getattr(operation_module, name), array_class, globals()[name])
