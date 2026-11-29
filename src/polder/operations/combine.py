"""Operations that combine arrays along an axis, or split an array along an axis."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from polder.operations.dispatch import dispatched
from polder.protocols.array import AnyFrameLabeledArray

__all__ = ["concat", "stack", "unstack"]


@dispatched
def concat[ArrayT: AnyFrameLabeledArray](
    arrays: Sequence[ArrayT], /, *, axis: int = 0
) -> ArrayT:
    """Join arrays along an existing axis.

    The label frames of the axis are concatenated, so they must have the same columns. All
    other axes are aligned. The rows of the concatenated labels are not checked for
    repeats.

    Args:
        arrays: The arrays to join.
        axis: The axis to join along. It must have labels in each array.

    Raises:
        LabelAlignmentError: If the label frames have different columns or the other axes
            do not align.
        UnlabeledAxisError: If the axis has no labels.
    """
    raise NotImplementedError


@dispatched
def stack[ArrayT: AnyFrameLabeledArray](
    arrays: Sequence[ArrayT], /, *, labels: Any, axis: int = 0
) -> ArrayT:
    """Join arrays along a new axis.

    The arrays are aligned along all axes. The new axis gets the label frame `labels`, which
    has one row for each array.

    Args:
        arrays: The arrays to join.
        labels: A DataFrame with one row for each array, in the order of the arrays.
        axis: The position of the new axis in the result.

    Raises:
        ValueError: If `labels` does not have one row for each array.
    """
    raise NotImplementedError


@dispatched
def unstack[ArrayT: AnyFrameLabeledArray](
    array: ArrayT, /, *, axis: int = 0
) -> tuple[ArrayT, ...]:
    """Split an array along an axis into arrays without that axis.

    The label rows of the axis are not part of the results. Read them with
    `array.labels(axis)`.

    Args:
        array: The array to split.
        axis: The axis to split along.
    """
    raise NotImplementedError
