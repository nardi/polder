from __future__ import annotations

import itertools
import math
from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING, Any, cast

import narwhals as nw
import numpy as np

from polder.eager.labels import Labels
from polder.exceptions import DuplicateLabelError
from polder.protocols.array import (
    AnyDataFrame,
    AxesSlice,
    AxisLabelsToPivot,
)
from polder.protocols.value_array import ValueArray, ValueNamespace

if TYPE_CHECKING:
    from polder.eager.array import AnyEagerFrameLabeledArray

_NO_FILL = object()

type AxisFrames = Sequence[AnyDataFrame | None]


def pivot[ArrayT: AnyEagerFrameLabeledArray](
    arr: ArrayT,
    /,
    *,
    axis_labels_to_pivot: Mapping[int, AxisLabelsToPivot],
    fill_value: Any = _NO_FILL,
) -> ArrayT:
    """Pivots one or more label columns into a new axis.

    The `pivot` function can be used to split an axis into multiple orthogonal axes. Suppose an axis
    `i` is labeled by three columns, `x`, `y`, and `t`. If we know that we have a value for each
    unique combination of `(x, y)` and `t`, we might want to make this structure explicit in the
    array by splitting `i` into two axes `j` and `k`, where `j` is labeled by `x` and `y`, and `k`
    is labeled by `t`. To do so, we can use `pivot`:

    ```python
    arr2 = arr.pivot(axis_labels_to_pivot={i: ["t"]})
    ```

    This will create a new axis in `arr2` at location `i + 1`, which is labeled by `t`. If you want
    to separate an axis into more than two axes, this is also supported:

    ```python
    arr2 = arr.pivot(axis_labels_to_pivot={i: [["y"], ["t"]]})
    ```

    You can also split multiple label columns into a new axis together. Any label columns not
    mentioned, will be kept in the first axis.

    For a pivot operation to work, the array needs to contain a value for each combination in the
    product of the split labels (in this case, `(x, y)` and `t`). If this is not the case, you can
    use `fill_value` to fill unknown values. Because the labels in the input array are unique, no
    information will be lost in any case.
    """
    values = arr.values()
    labels = arr.labels()
    xp = arr.array_namespace

    unique_frames: list[Any] = []

    # Pivot each axis one at a time, processing in descending order so earlier pivots do not affect
    # axis indices of later pivots.
    for axis in sorted(axis_labels_to_pivot.keys(), reverse=True):
        pivot_spec = axis_labels_to_pivot[axis]
        values, labels = _pivot_single_axis(
            xp, values, labels, axis, pivot_spec, fill_value, unique_frames
        )

    new_labels = Labels.derive(labels, arr._labels)
    new_labels = Labels.derive(
        new_labels,
        new_labels,
        unique_axes=[
            axis
            for axis, frame in enumerate(new_labels)
            if any(frame is unique for unique in unique_frames)
        ],
    )
    return type(arr)(new_labels, values)


def _pivot_single_axis[ValueArrayT: ValueArray](
    xp: ValueNamespace[ValueArrayT],
    values: ValueArrayT,
    labels: AxisFrames,
    axis: int,
    pivot_spec: AxisLabelsToPivot,
    fill_value: Any,
    unique_frames: list[Any],
) -> tuple[ValueArrayT, AxisFrames]:
    """Pivot a single axis, potentially creating one or more new axes."""
    # Normalize pivot_spec to a list of pivot groups, each specifying columns to pivot together.
    pivot_groups = _normalize_pivot_spec(pivot_spec)

    # Handle each pivot group in reverse order (so that unspecified columns are implicitly first in
    # the axis order).
    for pivot_cols in reversed(pivot_groups):
        values, labels = _pivot_single_group(
            xp, values, labels, axis, pivot_cols, fill_value, unique_frames
        )

    return values, labels


def _normalize_pivot_spec(spec: AxisLabelsToPivot) -> list[list[str]]:
    """Normalize pivot specification to a list of lists of column names."""
    # If spec is a sequence of strings, it's a single group.
    if all(isinstance(s, str) for s in spec):
        spec = cast(list[str], list(spec))
        return [spec]
    # Otherwise, it's a sequence of groups.
    return [list(group) for group in spec]


def _pivot_single_group[ValueArrayT: ValueArray](
    xp: ValueNamespace[ValueArrayT],
    values: ValueArrayT,
    labels: AxisFrames,
    axis: int,
    pivot_cols: list[str],
    fill_value: Any,
    unique_frames: list[Any],
) -> tuple[ValueArrayT, AxisFrames]:
    """Pivot a single group of columns into a new axis. The new label frames are added
    to `unique_frames`."""

    labels_df = labels[axis]
    if labels_df is None:
        raise ValueError(f"Cannot pivot unlabeled axis {axis}")

    # Determine which columns to keep vs which to pivot.
    keep_cols = [col for col in labels_df.columns if col not in pivot_cols]

    # If there are no columns to keep, that means we are already done.
    if not keep_cols:
        return values, labels

    # The unique combinations of the kept columns become the labels of the first new axis,
    # and the unique combinations of the pivot columns become the labels of the second new
    # axis. Each gets a row index, which is its code.
    keep_labels = (
        labels_df.select(keep_cols).unique(maintain_order=True).with_row_index("__keep")
    )
    pivot_labels = (
        labels_df
        .select(pivot_cols)
        .unique(maintain_order=True)
        .with_row_index("__pivot")
    )

    # Two joins give each row of the labels its codes. The codes are placed with a scatter
    # on a row index, so they do not depend on the row order of the joins.
    coded = (
        labels_df
        .with_row_index("__row")
        .join(keep_labels, on=keep_cols, how="left")
        .join(pivot_labels, on=pivot_cols, how="left")
    )
    if coded["__keep"].is_null().any() or coded["__pivot"].is_null().any():
        raise ValueError("Cannot pivot label columns that have null values.")
    n_keep, n_pivot = len(keep_labels), len(pivot_labels)
    flat_codes = coded["__keep"].to_numpy().astype(np.int64) * n_pivot + coded[
        "__pivot"
    ].to_numpy().astype(np.int64)

    # A count above 1 is a repeated label row, and a count of 0 is a missing entry. This
    # is also the check for unique rows of the pivoted labels.
    counts = np.bincount(flat_codes, minlength=n_keep * n_pivot)
    if counts.max(initial=0) > 1:
        raise DuplicateLabelError(
            f"Cannot pivot axis {axis}, because its labels have a repeated row."
        )
    has_missing = bool((counts == 0).any())
    if has_missing and fill_value is _NO_FILL:
        raise ValueError("Missing pivot combinations and no `fill_value` provided.")

    # The position of each (keep, pivot) combination in the values, or -1 when missing.
    positions = np.full(n_keep * n_pivot, -1, dtype=np.int64)
    positions[flat_codes] = coded["__row"].to_numpy()
    value_idx = positions.reshape(n_keep, n_pivot)

    missing_mask = value_idx < 0 if has_missing else None
    # Replace missing indices with 0 temporarily for indexing (these will later be filled
    # with `fill_value`).
    value_idx_valid = np.where(value_idx < 0, 0, value_idx)

    # The array API defines `take` for a one-dimensional index only, so the index is
    # flattened and the new axes are restored by a reshape.
    taken = xp.take(values, xp.asarray(value_idx_valid.reshape(-1)), axis=axis)
    new_shape = (
        *values.shape[:axis],
        *value_idx_valid.shape,
        *values.shape[axis + 1 :],
    )
    new_values = xp.reshape(taken, cast(tuple[int, ...], new_shape))

    if missing_mask is not None:
        # Fill missing indices with `fill_value`. The mask has the new axes in the place
        # of the pivoted axis, and size 1 for all other axes, so that it broadcasts.
        mask_shape = (
            *(1,) * axis,
            *missing_mask.shape,
            *(1,) * (values.ndim - axis - 1),
        )
        mask = xp.asarray(missing_mask.reshape(mask_shape))
        new_values = xp.where(mask, fill_value, new_values)

    # Insert labels in the correct place. The new frames have unique rows.
    keep_frame = keep_labels.drop("__keep")
    pivot_frame = pivot_labels.drop("__pivot")
    unique_frames.extend([keep_frame, pivot_frame])
    new_labels = [*labels[:axis], keep_frame, pivot_frame, *labels[axis + 1 :]]

    return new_values, new_labels


def unpivot[ArrayT: AnyEagerFrameLabeledArray](
    arr: ArrayT,
    /,
    *,
    axes_to_merge: Sequence[AxesSlice],
) -> ArrayT:
    """Merge multiple consecutive axes into one.

    The reverse of the `pivot` operation, as that splits a single axis into
    multiple by separating them along the label columns. `unpivot` can recombine
    these axes into a single one, taking the product of all labels.

    Axes are specified as inclusive "psuedo-slices" in `axes_to_merge`. For
    example the following will merge axes 1, 2, and 3 into a single axis, as
    well as 5 and 6:

    ```python
    arr2 = arr.unpivot(axes_to_merge=[(1, 3), (5, 6)])
    ```

    The slices must have no overlap, i.e. `(1, 3)` and `(2, 4)` are not allowed
    together. Also, to avoid mistakes they must be provided in order.
    """
    # Validate `axes_to_merge`.
    flat_axes_to_merge = itertools.chain(*axes_to_merge)
    if not all(a1 < a2 for a1, a2 in itertools.pairwise(flat_axes_to_merge)):
        raise ValueError(
            f"Axis slices are invalid, either unordered, single-valued, or not disjoint: {axes_to_merge}"
        )

    # Extract shape and labels.
    shape = arr.shape()
    labels = arr.labels()
    # Whether the rows of the frame of each axis are known to be unique. A merged axis has
    # the product of the rows of its axes, which is unique when each of them is unique.
    unique = [arr._labels.known_unique(axis) for axis in range(len(labels))]

    for first_axis, last_axis in reversed(axes_to_merge):
        axes_labels = labels[first_axis : last_axis + 1]
        unlabeled_count = sum(1 for axis_labels in axes_labels if axis_labels is None)
        if unlabeled_count:
            if unlabeled_count != len(axes_labels):
                raise ValueError("Cannot merge unlabeled axes with labeled ones.")

            # All axes are unlabeled, so we can simply merge them together into
            # one unlabeled axis.
            merged_axis_labels = None
            merged_unique = False
        else:
            axes_labels = cast(list[AnyDataFrame], axes_labels)
            all_columns = [column for frame in axes_labels for column in frame.columns]
            repeated = sorted({c for c in all_columns if all_columns.count(c) > 1})
            if repeated:
                raise ValueError(
                    f"Cannot merge axes whose labels share the column names {repeated}."
                )

            # The merged labels are the product of the axes in row-major order. The rows of
            # each frame are repeated and tiled to the size of the product, and the frames
            # are put next to each other.
            sizes = [len(frame) for frame in axes_labels]
            merged_axis_labels = nw.concat(
                [
                    frame[
                        np.tile(
                            np.repeat(np.arange(size), math.prod(sizes[i + 1 :])),
                            math.prod(sizes[:i]),
                        ),
                        :,
                    ]
                    for i, (frame, size) in enumerate(zip(axes_labels, sizes))
                ],
                how="horizontal",
            )
            merged_unique = all(unique[first_axis : last_axis + 1])

        # Replace the existing labels by the merged ones.
        labels = (*labels[:first_axis], merged_axis_labels, *labels[last_axis + 1 :])
        unique = [*unique[:first_axis], merged_unique, *unique[last_axis + 1 :]]
        # Replace the corresponding shape entries by their product.
        shape = (
            *shape[:first_axis],
            math.prod(shape[first_axis : last_axis + 1]),
            *shape[last_axis + 1 :],
        )

    # Extract and reshape the values.
    values = arr.array_namespace.reshape(arr.values(), shape)

    new_labels = Labels(
        labels, unique_axes=[axis for axis, is_unique in enumerate(unique) if is_unique]
    )
    return type(arr)(new_labels, values)
