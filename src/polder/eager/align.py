from __future__ import annotations

from collections.abc import Iterable, Sequence
from typing import TYPE_CHECKING, Any, NamedTuple

import numpy as np

from polder.config import auto_align
from polder.eager.labels import Labels, ensure_unique, labels_are_equal
from polder.eager.value_array import index_axis
from polder.exceptions import DuplicateLabelError, LabelAlignmentError
from polder.protocols.array import AnyDataFrame
from polder.protocols.value_array import Scalar
from polder.utils.axis import normalize_axis

if TYPE_CHECKING:
    from polder.eager.array import AnyEagerFrameLabeledArray


class AlignmentResults(NamedTuple):
    labels: AnyDataFrame | None
    """The label frame that all arrays have after alignment."""
    value_indices: tuple[slice | np.ndarray, ...]
    """The index along the axis for the values of each array. A full slice means that the
    values keep their order."""
    unique: bool = False
    """Whether the rows of the label frame are known to be unique."""


def _shared_columns(label_frames: Sequence[AnyDataFrame]) -> list[str]:
    """Return the columns of the first frame, after a check that all frames have the
    same columns, in any order."""
    column_sets = {frozenset(frame.columns) for frame in label_frames}
    if len(column_sets) > 1:
        raise LabelAlignmentError(
            f"Cannot align labels, because they have different columns: {column_sets}"
        )
    return list(label_frames[0].columns)


def _join_positions(
    reference: AnyDataFrame, frame: AnyDataFrame, columns: list[str]
) -> np.ndarray:
    """Return the positions in `frame` of the rows of `reference`.

    The join adds a row index to both frames, and the positions are placed with a scatter
    on these indices. The result then does not depend on the row order of the join, which
    only some backends and engines keep."""
    if len(reference) != len(frame):
        raise LabelAlignmentError(
            "Cannot align arrays with label frames that have a different number of "
            f"rows: {len(reference)} and {len(frame)}."
        )

    left = reference.select(columns).with_row_index("__left_index")
    right = frame.select(columns).with_row_index("__right_index")
    joined = left.join(right, on=columns, how="left")

    if len(joined) != len(reference):
        raise DuplicateLabelError(
            "Cannot align arrays, because a label frame has a repeated row."
        )
    right_index = joined["__right_index"]
    if right_index.is_null().any():
        raise LabelAlignmentError("Cannot align arrays with differing labels.")

    positions = np.empty(len(reference), dtype=np.int64)
    positions[joined["__left_index"].to_numpy()] = right_index.to_numpy()
    return positions


def _align_labels(
    label_frames: Sequence[AnyDataFrame], holders: Sequence[tuple[Labels[Any], int]]
) -> AlignmentResults:
    """Align the label frames of one axis.

    Each frame has a holder, which is the labels that contain it and the position of its
    axis. A frame that needs a join must have unique rows, and the holder stores the result
    of this check."""
    reference_holder = holders[0]
    # If there is only one frame, nothing to do.
    if len(label_frames) == 1:
        return AlignmentResults(
            label_frames[0],
            (slice(None),),
            reference_holder[0].known_unique(reference_holder[1]),
        )

    columns = _shared_columns(label_frames)
    reference = label_frames[0]

    if not columns:
        # No columns, so no need to do any alignment.
        return AlignmentResults(reference, (slice(None),) * len(label_frames))

    # A frame that is the same object or has the same rows needs no join and no
    # reordering of the values. Only the other frames are joined onto the first one.
    value_indices: list[slice | np.ndarray] = [slice(None)]
    for frame, holder in zip(label_frames[1:], holders[1:], strict=True):
        if labels_are_equal(reference, frame, ignore_column_order=True):
            value_indices.append(slice(None))
        else:
            # The join needs unique rows in both frames.
            ensure_unique(*reference_holder)
            ensure_unique(*holder)
            value_indices.append(_join_positions(reference, frame, columns))

    return AlignmentResults(
        reference,
        tuple(value_indices),
        reference_holder[0].known_unique(reference_holder[1]),
    )


def _check_label_alignment(label_frames: Sequence[AnyDataFrame]) -> None:
    """Checks if label frames are already aligned."""
    # If there is only one frame, nothing to do.
    if len(label_frames) == 1:
        return

    _shared_columns(label_frames)

    reference = label_frames[0]
    unaligned_frames = [
        frame
        for frame in label_frames[1:]
        if not labels_are_equal(reference, frame, ignore_column_order=True)
    ]
    if unaligned_frames:
        raise LabelAlignmentError(
            "Cannot combine arrays with unaligned labels:\n"
            + "\n".join(str(frame) for frame in [reference, *unaligned_frames])
        )


type AxisNumbers = tuple[int, ...]
"""A set of axes to align over the provided arrays."""


def align[ArrayT: AnyEagerFrameLabeledArray](
    *arrays: ArrayT,
    axes: Iterable[AxisNumbers] | None = None,
    check_only: bool = False,
) -> tuple[ArrayT, ...]:
    if not arrays:
        return ()

    # The array module imports this module, so the import cannot be at the top.
    from polder.eager.array import EagerFrameLabeledArray

    if not all(isinstance(arr, EagerFrameLabeledArray) for arr in arrays):
        raise TypeError(
            "Cannot align arrays with different implementations. Convert them to the "
            "same implementation with `convert`."
        )

    # Extract labels and values for all arrays.
    all_labels: list[list[AnyDataFrame | None]] = [list(arr._labels) for arr in arrays]
    all_values: list[Any] = [arr._values for arr in arrays]
    changed = [False] * len(arrays)
    # Whether the frame of each axis of each array is known to have unique rows.
    all_unique = [
        [arr._labels.known_unique(i) for i in range(arr.ndim)] for arr in arrays
    ]

    # If no axes are provided, align on all axes.
    if axes is None:
        n_axes_per_array = set(len(values.shape) for values in all_values)

        if len(n_axes_per_array) != 1:
            raise LabelAlignmentError(
                "Cannot determine axes to align arrays on, as no axes "
                "were specified and arrays have different dimensionality."
            )

        (n_axes,) = n_axes_per_array
        n_arrays = len(arrays)
        axes = tuple(((i,) * n_arrays) for i in range(n_axes))

    axes = tuple(
        tuple(
            normalize_axis(axis_idx, len(values.shape))
            for axis_idx, values in zip(axis, all_values, strict=True)
        )
        for axis in axes
    )

    # Align every set of axes one-by-one.
    for axis in axes:
        axis_lengths = set(
            values.shape[i] for i, values in zip(axis, all_values, strict=True)
        )

        # Check that the axis lengths are all the same, with single-valued
        # (broadcastable) axes as an exception.
        if len(axis_lengths | {1}) not in (1, 2):
            raise LabelAlignmentError(
                f"Cannot align arrays on axes with incompatible lengths: {axis_lengths}."
            )

        # Collect alignable (multi-row) label frames, and their associated axis
        # positions.
        alignable_label_frames: list[AnyDataFrame] = []
        # Contains (array_idx, axis_idx) for each multi-row label frame.
        alignable_label_frame_positions: list[tuple[int, int]] = []
        holders: list[tuple[Labels[Any], int]] = []

        for array_idx, (axis_idx, arr_labels) in enumerate(
            zip(axis, all_labels, strict=True)
        ):
            label_frame = arr_labels[axis_idx]
            if label_frame is None:
                continue

            alignable_label_frames.append(label_frame)
            alignable_label_frame_positions.append((array_idx, axis_idx))
            holders.append((arrays[array_idx]._labels, axis_idx))

        if not alignable_label_frames:
            continue

        if check_only:
            # Check that the label frames are aligned.
            _check_label_alignment(tuple(alignable_label_frames))
            continue

        # Align the label frames and get reindexing information.
        aligned_labels_for_axis, value_indices, unique = _align_labels(
            tuple(alignable_label_frames), holders
        )

        # Replace the original labels with the aligned ones and reindex the arrays.
        for (array_idx, axis_idx), value_idx in zip(
            alignable_label_frame_positions, value_indices, strict=True
        ):
            if all_labels[array_idx][axis_idx] is not aligned_labels_for_axis:
                all_labels[array_idx][axis_idx] = aligned_labels_for_axis
                all_unique[array_idx][axis_idx] = unique
                changed[array_idx] = True

            if isinstance(value_idx, np.ndarray):
                all_values[array_idx] = index_axis(
                    arrays[array_idx].array_namespace,
                    all_values[array_idx],
                    axis_idx,
                    value_idx,
                )
                changed[array_idx] = True

    # An array that was not changed is returned as it is, so that its label frames and
    # the container of its label frames stay the same objects.
    return tuple(
        type(original_array)(
            Labels(
                array_labels,
                unique_axes=[axis for axis, is_unique in enumerate(flags) if is_unique],
            ),
            array_values,
        )
        if was_changed
        else original_array
        for original_array, array_labels, array_values, flags, was_changed in zip(
            arrays, all_labels, all_values, all_unique, changed, strict=True
        )
    )


class AlignedOperands[ArrayT: AnyEagerFrameLabeledArray](NamedTuple):
    """The operands of an elementwise operation after alignment."""

    values: list[Any]
    """The value array of each array operand, and each scalar operand as it was."""
    labels: Labels[Any]
    """The labels of the result."""
    array: ArrayT
    """The first array operand. Its class and its array namespace create the result."""


def combined_labels(*arrays: AnyEagerFrameLabeledArray) -> Labels[Any]:
    """Return the labels of the result of an operation on aligned arrays.

    An unlabeled axis takes the labels of another operand. The container of the labels of
    an operand is returned when it already has the right frames, so that the frame
    objects and the container stay the same objects."""
    frames = tuple(
        next((frame for frame in axis_frames if frame is not None), None)
        for axis_frames in zip(*(array._labels for array in arrays), strict=True)
    )
    for array in arrays:
        if all(a is b for a, b in zip(frames, array._labels, strict=True)):
            return array._labels
    return Labels.derive(frames, *(array._labels for array in arrays))


def align_operands[ArrayT: AnyEagerFrameLabeledArray](
    *operands: ArrayT | Scalar,
) -> AlignedOperands[ArrayT]:
    """Align the array operands of an elementwise operation and pass scalars through.

    The `auto_align` setting decides whether the arrays are aligned or only checked. At
    least one operand must be an array, and a `None` operand is left out by the caller.

    Raises:
        LabelAlignmentError: If the labels of the arrays do not align.
    """
    # The array module imports this module, so the import cannot be at the top.
    from polder.eager.array import EagerFrameLabeledArray

    arrays = [
        operand for operand in operands if isinstance(operand, EagerFrameLabeledArray)
    ]
    aligned_arrays = align(*arrays, check_only=not auto_align())
    aligned = iter(aligned_arrays)
    values = [
        next(aligned)._values
        if isinstance(operand, EagerFrameLabeledArray)
        else operand
        for operand in operands
    ]
    return AlignedOperands(values, combined_labels(*aligned_arrays), aligned_arrays[0])
