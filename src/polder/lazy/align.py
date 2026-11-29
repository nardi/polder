from __future__ import annotations

from collections.abc import Iterable, Sequence
from typing import TYPE_CHECKING, Any, NamedTuple

import narwhals as nw

from polder.exceptions import LabelAlignmentError
from polder.lazy.checks import deferred_check, merge_checks
from polder.lazy.frames import as_lazy
from polder.utils.orderedset import orderedset

if TYPE_CHECKING:
    from polder.lazy.array import LazyFrameLabeledArray


type AxisNumbers = tuple[int, ...]
"""A set of axes to align over the provided arrays."""


class AlignmentResults[FrameT: (nw.DataFrame[Any], nw.LazyFrame[Any])](NamedTuple):
    labels: tuple[FrameT, ...]
    """Contains the labels for each axis after alignment."""
    value_index_mappings: tuple[FrameT | None, ...]
    """Contains a two-column frame (`__old_index` and `__index`) that shows how
    the values should be reordered for each axis. `None` means no reordering is
    necessary."""
    checks: tuple[nw.LazyFrame[Any], ...]
    """The conditions that must hold for the labels to align. See `polder.lazy.checks`."""


def _align_labels[FrameT: (nw.DataFrame[Any], nw.LazyFrame[Any])](
    label_frames: Sequence[FrameT], axis: int, *, check_only: bool
) -> AlignmentResults[FrameT]:
    """Align the label frames of one axis.

    The first frame is the reference. A frame that is the same object as the reference
    needs no join and no check. With `check_only`, no frame is reordered and a check
    states that each frame has the order of the reference."""
    # If there is only one frame, nothing to do.
    if len(label_frames) == 1:
        return AlignmentResults(tuple(label_frames[:1]), (None,), ())

    # Determine label columns per label frame.
    all_label_columns = frozenset(
        orderedset(col for col in frame.collect_schema().names() if col != "__index")
        for frame in label_frames
    )

    if len(all_label_columns) > 1:
        raise LabelAlignmentError(
            f"Cannot align labels, because they have different columns: {all_label_columns}"
        )

    (label_columns,) = all_label_columns
    label_columns = list(label_columns)

    if not label_columns:
        # No columns, so no need to do any alignment.
        return AlignmentResults(tuple(label_frames), (None,) * len(label_frames), ())

    # The first frame gives the aligned labels. When the check passes, each frame has the rows of the reference with the index of
    # the reference. The result then uses the reference object for each array, so that
    # a later operation on the result sees the same label objects.
    reference_labels = label_frames[0]
    labels: list[FrameT] = [reference_labels]
    value_index_mappings: list[FrameT | None] = [None]
    checks: list[nw.LazyFrame[Any]] = []
    reference_checked = False
    for other_label_frame in label_frames[1:]:
        labels.append(reference_labels)
        if other_label_frame is reference_labels:
            value_index_mappings.append(None)
            continue

        renamed = other_label_frame.rename({"__index": "__old_index"})
        joined = renamed.join(reference_labels, on=label_columns, how="left")
        if check_only:
            value_index_mappings.append(None)
            checks.append(
                deferred_check(
                    joined.filter(
                        nw.col("__index").is_null()
                        | (nw.col("__index") != nw.col("__old_index"))
                    ),
                    nw.len() == 0,
                    f"Cannot combine arrays with unaligned labels on axis {axis}, because "
                    "the rows are in a different order or are different.",
                )
            )
            continue

        value_index_mappings.append(joined.select("__old_index", "__index"))
        different_rows = (
            f"Cannot align labels on axis {axis}, because they have different rows."
        )
        # Each row of the other frame must exist in the reference, and the other way
        # around. Together with equal row counts and unique reference rows, the frames
        # then contain the same rows.
        checks.append(
            deferred_check(
                renamed.join(reference_labels, on=label_columns, how="anti"),
                nw.len() == 0,
                different_rows,
            )
        )
        checks.append(
            deferred_check(
                reference_labels.join(other_label_frame, on=label_columns, how="anti"),
                nw.len() == 0,
                different_rows,
            )
        )
        checks.append(_row_count_check(reference_labels, other_label_frame, axis))
        if not reference_checked:
            reference_checked = True
            checks.append(
                deferred_check(
                    as_lazy(reference_labels)
                    .group_by(*label_columns)
                    .agg(nw.len().alias("__count"))
                    .filter(nw.col("__count") > 1),
                    nw.len() == 0,
                    f"Cannot align labels on axis {axis}, because they have duplicate rows.",
                    kind="duplicate",
                )
            )

    return AlignmentResults(tuple(labels), tuple(value_index_mappings), tuple(checks))


def _row_count_check(
    first: nw.DataFrame[Any] | nw.LazyFrame[Any],
    second: nw.DataFrame[Any] | nw.LazyFrame[Any],
    axis: int,
) -> nw.LazyFrame[Any]:
    """Create a check that two label frames have the same number of rows."""
    counts = (
        as_lazy(first)
        .select(nw.len().alias("first"))
        .join(as_lazy(second).select(nw.len().alias("second")), how="cross")
    )
    return deferred_check(
        counts,
        (nw.col("first") == nw.col("second")).all(),
        f"Cannot align labels on axis {axis}, because they have different row counts.",
    )


def align[
    ExternalFrameT: nw.DataFrame[Any],
    InternalFrameT: (nw.LazyFrame[Any], nw.DataFrame[Any]),
](
    *arrays: LazyFrameLabeledArray[ExternalFrameT, InternalFrameT],
    axes: Iterable[AxisNumbers] | None = None,
    check_only: bool = False,
) -> tuple[LazyFrameLabeledArray[ExternalFrameT, InternalFrameT], ...]:
    """Alignment for lazy arrays.

    A mismatch of the label rows depends on data, so it cannot raise here. The result
    has a check instead, and the methods that compute the array raise its error. See
    `polder.lazy.checks`. With `check_only`, the arrays are not reordered, and a check
    states that the label rows are in the same order."""
    if not arrays:
        return ()

    # The array module imports this module, so the import cannot be at the top.
    from polder.lazy.array import LazyFrameLabeledArray

    if not all(isinstance(arr, LazyFrameLabeledArray) for arr in arrays):
        raise TypeError(
            "Cannot align arrays with different implementations. Convert them to the "
            "same implementation with `convert`."
        )

    # Extract labels and values for all arrays.
    all_labels = [list(arr._indexed_labels) for arr in arrays]
    all_values = [arr._values for arr in arrays]
    all_shapes = [arr._shape for arr in arrays]
    new_checks: list[nw.LazyFrame[Any]] = []

    # If no axes are provided, align on all axes.
    if axes is None:
        n_axes_per_array = set(arr._n_dims for arr in arrays)

        if len(n_axes_per_array) != 1:
            raise LabelAlignmentError(
                "Cannot determine axes to align arrays on, as no axes were provided and arrays "
                "are not identically shaped."
            )

        (n_axes,) = n_axes_per_array
        n_arrays = len(arrays)
        axes = tuple(((i,) * n_arrays) for i in range(n_axes))

    axes = tuple(axes)

    # Align every set of axes one-by-one.
    for axis in axes:
        # Collect alignable label frames.
        alignable_label_frames: list[InternalFrameT] = []
        # Contains (array_idx, axis_idx) for each alignable label frame.
        alignable_label_frame_positions: list[tuple[int, int]] = []

        for array_idx, (axis_idx, arr_labels) in enumerate(
            zip(axis, all_labels, strict=True)
        ):
            label_frame = arr_labels[axis_idx]
            if label_frame is None:
                continue
            else:
                alignable_label_frames.append(label_frame)
                alignable_label_frame_positions.append((array_idx, axis_idx))

        if alignable_label_frames:
            # Align the label frames and get reindexing information.
            axis_label = alignable_label_frame_positions[0][1]
            aligned_labels, value_index_mappings, axis_checks = _align_labels(
                tuple(alignable_label_frames), axis_label, check_only=check_only
            )
            new_checks.extend(axis_checks)

            # Replace the original labels with the aligned ones and reindex
            # the values.
            for aligned_labels_for_axis, (
                array_idx,
                axis_idx,
            ), value_idx_mapping in zip(
                aligned_labels,
                alignable_label_frame_positions,
                value_index_mappings,
                strict=True,
            ):
                all_labels[array_idx][axis_idx] = aligned_labels_for_axis

                if value_idx_mapping is not None:
                    values = all_values[array_idx]
                    value_idx_col = f"__index{axis_idx}"
                    all_values[array_idx] = (
                        values
                        .rename({value_idx_col: "__old_index"})
                        .join(
                            value_idx_mapping.rename({"__index": value_idx_col}),
                            on="__old_index",
                            how="left",
                        )
                        .drop("__old_index")
                    )

            # Unify the shapes of the aligned axes. These should all be
            # identical. We use the shape of the first array as reference, and
            # check the rest against it.
            (first_array_idx, first_axis_idx), *_ = alignable_label_frame_positions
            reference_shape = all_shapes[first_array_idx].filter(axis=first_axis_idx)
            reference_shape_schema = reference_shape.collect_schema()
            for array_idx, axis_idx in alignable_label_frame_positions[1:]:
                all_shapes[array_idx] = nw.concat(
                    [
                        all_shapes[array_idx],
                        reference_shape.with_columns(
                            axis=nw.lit(axis_idx, reference_shape_schema["axis"])
                        ),
                    ],
                ).unique()

    # The new checks are in each result, because the arrays are valid together.
    return tuple(
        original_array._replace(
            _indexed_labels=tuple(array_labels),
            _values=array_values,
            _shape=array_shape,
            _checks=merge_checks(original_array._checks, new_checks),
        )
        for original_array, array_labels, array_values, array_shape in zip(
            arrays, all_labels, all_values, all_shapes, strict=True
        )
    )
