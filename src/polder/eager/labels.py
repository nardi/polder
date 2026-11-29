from __future__ import annotations

from collections.abc import Iterable
from typing import Any

from polder.exceptions import DuplicateLabelError
from polder.protocols.array import AnyDataFrame


def labels_are_equal(
    left: AnyDataFrame, right: AnyDataFrame, *, ignore_column_order: bool = False
) -> bool:
    """Compare two label frames per column, with a null equal to a null.

    The function returns `True` when both frames are the same object, without a
    comparison of the rows. A value that is not equal to itself, such as a NaN, makes
    the frames not equal. The result `False` therefore only means that the frames are
    not known to be equal, and a join can still match their rows.

    Args:
        left: The first frame.
        right: The second frame.
        ignore_column_order: Whether frames with the same columns in another order are
            equal. The columns of `right` are then compared in the order of `left`.
    """
    if left is right:
        return True
    if type(left) is not type(right) or len(left) != len(right):
        return False
    if left.columns != right.columns:
        same_columns = len(set(left.columns)) == len(left.columns) and set(
            left.columns
        ) == set(right.columns)
        if not (ignore_column_order and same_columns):
            return False
    for column in left.columns:
        x, y = left[column], right[column]
        try:
            # A comparison with a null returns a null, so a null counts as not equal
            # unless both sides are null.
            same = ((x == y) | (x.is_null() & y.is_null())).fill_null(False)
            if not same.all():
                return False
        except Exception:
            # Columns with types that cannot be compared are not equal. The error type
            # depends on the backend of the frame, so each error counts. A join raises its
            # own error for such columns.
            return False
    return True


class Labels[LabelFrameT: AnyDataFrame](tuple[LabelFrameT | None, ...]):
    """The label frames of an array, with one frame or `None` for each axis.

    Two `Labels` objects are equal when their frames have the same columns in the same
    order and the same rows. A frame that is the same object in both is equal without a
    comparison of the rows. This keeps the equality cheap when `jax.jit` compares the
    labels of a call with the labels of the cache.

    The object also stores which frames are known to have unique rows, see
    `ensure_unique`. This state is not part of the equality or the hash, so it does not
    change the cache of `jax.jit`. A frame is immutable, so the state cannot become
    stale."""

    _unique_frame_ids: set[int]

    def __new__(
        cls,
        frames: Iterable[LabelFrameT | None] = (),
        *,
        unique_axes: Iterable[int] = (),
    ) -> Labels[LabelFrameT]:
        """Create the labels from one frame or `None` for each axis. The axes in
        `unique_axes` are known to have unique rows."""
        self = super().__new__(cls, frames)
        self._unique_frame_ids = {
            id(self[axis]) for axis in unique_axes if self[axis] is not None
        }
        return self

    @classmethod
    def derive(
        cls,
        frames: Iterable[LabelFrameT | None],
        *sources: Labels[Any],
        unique_axes: Iterable[int] = (),
    ) -> Labels[LabelFrameT]:
        """Create labels from frames of other labels.

        A frame that is the same object as a frame that a source knows to be unique is
        unique here too. The axes in `unique_axes` are also unique, for frames that
        an operation derived from unique frames, such as a selection of their rows."""
        labels = cls(frames, unique_axes=unique_axes)
        for source in sources:
            labels._unique_frame_ids |= {
                id(frame)
                for frame in labels
                if frame is not None and id(frame) in source._unique_frame_ids
            }
        return labels

    def known_unique(self, axis: int) -> bool:
        """Whether the rows of the frame of an axis are known to be unique."""
        frame = self[axis]
        return frame is not None and id(frame) in self._unique_frame_ids

    def unique_axes(self) -> list[int]:
        """The axes with a frame that is known to have unique rows."""
        return [axis for axis in range(len(self)) if self.known_unique(axis)]

    def mark_unique(self, axis: int) -> None:
        """Record that the rows of the frame of an axis are unique."""
        frame = self[axis]
        if frame is not None:
            self._unique_frame_ids.add(id(frame))

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, Labels):
            return False
        if self is other:
            return True

        for l1, l2 in zip(self, other, strict=True):
            if l1 is None and l2 is None:
                continue

            if l1 is None or l2 is None:
                return False

            if not labels_are_equal(l1, l2):
                return False

        return True

    def __ne__(self, other: object) -> bool:
        # A tuple has its own `__ne__`, which compares the frames with `==`.
        return not self == other

    def __hash__(self) -> int:
        # No good hash function yet, for now we use a very simple hash one
        # with a lot of collisions.
        def hash_labels(axis_labels: LabelFrameT | None):
            if axis_labels is None:
                return None

            return (tuple(axis_labels.columns), len(axis_labels))

        hash_proxy = tuple(hash_labels(axis_labels) for axis_labels in self)

        return hash(hash_proxy)


def ensure_unique(labels: Labels[Any], axis: int) -> None:
    """Check that the rows of the frame of an axis are unique, unless the labels already
    know this.

    A check that passes is stored in `labels`, so it runs one time for each frame. The
    check costs about as much as a join, so it runs only where an operation needs unique
    rows, such as an alignment that joins and `pivot`.

    Raises:
        DuplicateLabelError: If a row is repeated.
    """
    frame = labels[axis]
    if frame is None or labels.known_unique(axis) or not frame.columns:
        return
    if frame.is_duplicated().any():
        raise DuplicateLabelError(
            f"The labels of axis {axis} have a repeated row, but the rows must be unique."
        )
    labels.mark_unique(axis)
