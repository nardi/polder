from __future__ import annotations

from typing import NamedTuple

import numpy as np

from polder.protocols.array import AnyDataFrame


class GroupLabels(NamedTuple):
    """The groups of the rows of a label frame."""

    codes: np.ndarray
    """The group of each row, as an integer from 0 to `n_groups - 1`."""
    n_groups: int
    """The number of groups."""
    labels: AnyDataFrame | None
    """The label frame of the groups, with one row for each group. It is `None` when all
    columns were removed, and the whole axis is one group."""


def group_labels(frame: AnyDataFrame, over_columns: list[str]) -> GroupLabels:
    """Group the rows of a label frame by the columns that are not in `over_columns`.

    The groups have the order of the first appearance of their rows. The group codes come
    from a join of the frame with its unique rows. The codes are placed with a scatter on
    a row index, so they do not depend on the row order of the join.

    Raises:
        ValueError: If a column in `over_columns` is not in the frame, or the remaining
            columns have null values.
    """
    unknown = [column for column in over_columns if column not in frame.columns]
    if unknown:
        raise ValueError(
            f"The label columns {unknown} are not in the labels of the axis, which has "
            f"the columns {frame.columns}."
        )
    remaining = [column for column in frame.columns if column not in over_columns]
    if not remaining:
        return GroupLabels(np.zeros(len(frame), dtype=np.int64), 1, None)

    groups = (
        frame.select(remaining).unique(maintain_order=True).with_row_index("__group")
    )
    joined = (
        frame
        .select(remaining)
        .with_row_index("__row")
        .join(groups, on=remaining, how="left")
    )
    group_column = joined["__group"]
    if group_column.is_null().any():
        raise ValueError("Cannot group on label columns that have null values.")

    codes = np.empty(len(frame), dtype=np.int64)
    codes[joined["__row"].to_numpy()] = group_column.to_numpy()
    return GroupLabels(codes, len(groups), groups.drop("__group"))
