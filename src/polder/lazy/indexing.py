"""Indexing of lazy arrays with `__getitem__`.

Each index handles one axis. An index that selects entries creates a frame `chosen` with
the columns `__old` and `__new`. These give the old and the new position of each selected
entry. The frame joins with the label frame and the value frame of the axis, so the
selection stays a lazy plan. See `polder.lazy.checks` for the conditions that are checked
when the array is computed."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import narwhals as nw
import numpy as np

from polder.eager.indexing import concrete_positions, expand_ellipsis
from polder.exceptions import UnlabeledAxisError
from polder.lazy.checks import deferred_check, merge_checks
from polder.lazy.frames import INDEX_DTYPE, with_index

if TYPE_CHECKING:
    from polder.lazy.array import AnyLazyFrameLabeledArray


@dataclass
class _Working:
    """The frames of an array while the indices are applied."""

    array: AnyLazyFrameLabeledArray
    labels: list[Any]
    values: Any
    shape: Any
    n_dims: int
    checks: list[Any]

    def size_frame(self, axis: int) -> Any:
        """A frame with one row that has the size of an axis in the column `__n`."""
        return self.shape.filter(nw.col("axis") == axis).select(
            nw.col("size").alias("__n")
        )

    def remove_axis_from_shape(self, axis: int) -> None:
        """Remove the row of an axis from the shape frame, and renumber the later axes."""
        self.shape = self.shape.filter(nw.col("axis") != axis).with_columns(
            nw
            .when(nw.col("axis") > axis)
            .then(nw.col("axis") - 1)
            .otherwise(nw.col("axis"))
            .alias("axis")
        )

    def set_size(self, axis: int, chosen: Any) -> None:
        """Set the size of an axis to the number of rows of `chosen`."""
        row = chosen.select(
            nw.lit(axis, INDEX_DTYPE).alias("axis"),
            nw.len().cast(INDEX_DTYPE).alias("size"),
        )
        self.shape = nw.concat([self.shape.filter(nw.col("axis") != axis), row])

    def shift_index_columns(self, start: int, delta: int) -> None:
        """Rename the index columns from `start` on, by adding `delta` to their numbers."""
        renames = {
            f"__index{i}": f"__index{i + delta}" for i in range(start, self.n_dims)
        }
        if renames:
            self.values = self.values.rename(renames)


def getitem[ArrayT: AnyLazyFrameLabeledArray](array: ArrayT, indices: Any) -> ArrayT:
    """Index a lazy array. The indices have the same meaning as for the eager array."""
    if not isinstance(indices, tuple):
        indices = (indices,)
    indices = expand_ellipsis(indices, array._n_dims)
    if sum(index is not None for index in indices) > array._n_dims:
        raise IndexError(
            f"Too many indices for an array with {array._n_dims} dimensions."
        )

    work = _Working(
        array,
        list(array._indexed_labels),
        array._values,
        array._shape,
        array._n_dims,
        [],
    )
    axis = 0
    for index in indices:
        if index is None:
            _insert_axis(work, axis)
            axis += 1
        elif isinstance(index, Mapping):
            axis += _index_mapping(work, axis, index)
        elif isinstance(index, nw.Expr):
            _index_expression(work, axis, index)
            axis += 1
        elif isinstance(index, (int, np.integer)):
            _remove_axis_at_position(work, axis, int(index))
        elif isinstance(index, slice):
            _index_slice(work, axis, index)
            axis += 1
        else:
            _index_positions(work, axis, index)
            axis += 1

    return array._replace(
        _indexed_labels=tuple(work.labels),
        _values=work.values,
        _shape=work.shape,
        _n_dims=work.n_dims,
        _checks=merge_checks(array._checks, work.checks),
    )


def select_positions[ArrayT: AnyLazyFrameLabeledArray](
    array: ArrayT, axis: int, chosen: Any
) -> ArrayT:
    """Select or reorder the entries of one axis with the frame `chosen`.

    The frame has the columns `__old` and `__new`. The entry at the old position moves to
    the new position, and an old position without a row is removed. The new positions
    must be the numbers from 0 up to the number of rows."""
    work = _Working(
        array,
        list(array._indexed_labels),
        array._values,
        array._shape,
        array._n_dims,
        [],
    )
    _apply_chosen(work, axis, chosen, work.labels[axis])
    return array._replace(
        _indexed_labels=tuple(work.labels),
        _values=work.values,
        _shape=work.shape,
        _checks=merge_checks(array._checks, work.checks),
    )


def _labels_of(work: _Working, axis: int, what: str) -> Any:
    """The label frame of an axis, which must be labeled."""
    frame = work.labels[axis]
    if frame is None:
        raise UnlabeledAxisError(f"Cannot index an unlabeled axis with {what}.")
    return frame


def _insert_axis(work: _Working, axis: int) -> None:
    """Insert an unlabeled axis of size 1."""
    if work.n_dims == 0:
        work.values = work.values.drop("__placeholder")
    work.shift_index_columns(axis, 1)
    work.values = work.values.with_columns(
        nw.lit(0, INDEX_DTYPE).alias(f"__index{axis}")
    )
    work.n_dims += 1
    work.labels.insert(axis, None)
    work.shape = work.shape.with_columns(
        nw
        .when(nw.col("axis") >= axis)
        .then(nw.col("axis") + 1)
        .otherwise(nw.col("axis"))
        .alias("axis")
    )
    row = work.array._lazy(
        nw.from_dict(
            {"axis": np.array([axis], dtype=np.int64), "size": np.array([1], np.int64)},
            backend=work.array._frame_ns,
        )
    )
    work.shape = nw.concat([work.shape, row])


def _drop_index_column(work: _Working, axis: int) -> None:
    """Remove the column of an axis from the value frame, and the axis from the labels
    and the shape."""
    work.values = work.values.drop(f"__index{axis}")
    work.shift_index_columns(axis + 1, -1)
    work.n_dims -= 1
    work.labels.pop(axis)
    work.remove_axis_from_shape(axis)
    if work.n_dims == 0:
        work.values = work.values.with_columns(
            nw.lit(0, INDEX_DTYPE).alias("__placeholder")
        )


def _remove_axis_at_position(work: _Working, axis: int, position: int) -> None:
    """Index an axis with an integer, which removes the axis."""
    column = f"__index{axis}"
    sizes = work.size_frame(axis)
    # A position p is inside an axis of size n when n > p, or n >= -p for a negative p.
    minimum_size = position + 1 if position >= 0 else -position
    work.checks.append(
        deferred_check(
            sizes,
            (nw.col("__n") >= minimum_size).all(),
            f"The index {position} is outside of axis {axis}.",
            kind="index",
        )
    )
    if position >= 0:
        work.values = work.values.filter(nw.col(column) == position)
    else:
        chosen = sizes.select((nw.col("__n") + position).alias(column))
        work.values = work.values.join(chosen, on=column, how="inner")
    _drop_index_column(work, axis)


def _apply_chosen(work: _Working, axis: int, chosen: Any, labels: Any) -> None:
    """Select the entries of an axis with the frame `chosen`.

    The labels, the values and the size of the axis are replaced."""
    column = f"__index{axis}"
    if labels is not None:
        work.labels[axis] = (
            labels
            .rename({"__index": "__old"})
            .join(chosen, on="__old", how="inner")
            .drop("__old")
            .rename({"__new": "__index"})
        )
    work.values = (
        work.values
        .rename({column: "__old"})
        .join(chosen, on="__old", how="inner")
        .drop("__old")
        .rename({"__new": column})
    )
    work.set_size(axis, chosen)


def _renumber(filtered: Any) -> Any:
    """Create `chosen` from a filtered label frame. The new positions follow the old
    positions."""
    return with_index(
        filtered.select(nw.col("__index").alias("__old")), "__new", order_by="__old"
    )


def _index_expression(work: _Working, axis: int, expression: nw.Expr) -> None:
    labels = _labels_of(work, axis, "an expression")
    filtered = labels.filter(expression)
    _apply_chosen(work, axis, _renumber(filtered), labels)


def _index_mapping(work: _Working, axis: int, mapping: Mapping[str, Any]) -> int:
    """Index an axis with a mapping of label columns to values.

    Returns the number of axes that the index advances, which is 0 when the axis is
    removed."""
    labels = _labels_of(work, axis, "a mapping")
    filtered = labels.filter(**mapping)
    remaining = [
        column
        for column in labels.collect_schema().names()
        if column not in mapping and column != "__index"
    ]
    if remaining:
        kept = filtered.select("__index", *remaining)
        _apply_chosen(work, axis, _renumber(kept), kept)
        return 1

    # The mapping uses all label columns, so it must match exactly one row.
    work.checks.append(
        deferred_check(
            filtered,
            nw.len() == 1,
            f"The mapping {dict(mapping)} does not match exactly one row of axis "
            f"{axis}.",
            kind="value",
        )
    )
    column = f"__index{axis}"
    work.values = work.values.join(
        filtered.select(nw.col("__index").alias(column)), on=column, how="inner"
    )
    _drop_index_column(work, axis)
    return 0


def _bound(value: int | None, default: Any, size: Any, low: Any, high: Any) -> Any:
    """The bound of a slice as an expression, with the rules of Python for a negative
    bound and for a bound outside of the axis."""
    if value is None:
        return default
    bound = size + value if value < 0 else nw.lit(value)
    return nw.min_horizontal(nw.max_horizontal(bound, low), high)


def _index_slice(work: _Working, axis: int, index: slice) -> None:
    """Index an axis with a slice."""
    step = 1 if index.step is None else index.step
    if step == 0:
        raise ValueError("The step of a slice cannot be zero.")
    if index == slice(None):
        return
    labels = _labels_of(work, axis, "a slice")
    old = nw.col("__old")
    base = labels.select(nw.col("__index").alias("__old"))
    nonnegative = all(
        bound is None or bound >= 0 for bound in (index.start, index.stop)
    )

    if step > 0 and nonnegative:
        # Without a negative bound, the positions that exist limit the bounds already.
        start = 0 if index.start is None else index.start
        selected = base.filter(old >= start)
        if index.stop is not None:
            selected = selected.filter(old < index.stop)
        if step > 1:
            selected = selected.filter((old - start) % step == 0)
        chosen = selected.with_columns(((old - start) // step).alias("__new"))
    else:
        # A negative bound or step needs the size of the axis.
        sized = base.with_columns(old.count().alias("__n"))
        size = nw.col("__n")
        if step > 0:
            start = _bound(index.start, nw.lit(0), size, nw.lit(0), size)
            stop = _bound(index.stop, size, size, nw.lit(0), size)
            keep = (old >= start) & (old < stop) & ((old - start) % step == 0)
            new = (old - start) // step
        else:
            start = _bound(index.start, size - 1, size, nw.lit(-1), size - 1)
            stop = _bound(index.stop, nw.lit(-1), size, nw.lit(-1), size - 1)
            keep = (old <= start) & (old > stop) & ((start - old) % (-step) == 0)
            new = (start - old) // (-step)
        chosen = (
            sized.filter(keep).with_columns(new.alias("__new")).select("__old", "__new")
        )
    chosen = chosen.with_columns(nw.col("__new").cast(INDEX_DTYPE))
    _apply_chosen(work, axis, chosen, labels)


def _index_positions(work: _Working, axis: int, index: Any) -> None:
    """Index an axis with an array of integers or booleans."""
    positions = concrete_positions(index)
    labels = _labels_of(work, axis, "an array")
    is_mask = np.asarray(index).dtype == np.bool_
    sizes = work.size_frame(axis)
    if is_mask:
        work.checks.append(
            deferred_check(
                sizes,
                (nw.col("__n") == len(np.asarray(index))).all(),
                f"The boolean index must have as many entries as axis {axis}.",
                kind="index",
            )
        )
    frame = work.array._lazy(
        nw.from_dict(
            {
                "__old": positions.astype(np.int64),
                "__new": np.arange(len(positions), dtype=np.int64),
            },
            backend=work.array._frame_ns,
        )
    )
    if len(positions) and positions.min() < 0:
        frame = (
            frame
            .join(sizes, how="cross")
            .with_columns(
                nw
                .when(nw.col("__old") < 0)
                .then(nw.col("__old") + nw.col("__n"))
                .otherwise(nw.col("__old"))
                .alias("__old")
            )
            .drop("__n")
        )
    chosen = frame.join(
        labels.select(nw.col("__index").alias("__old")), on="__old", how="inner"
    )
    # A position outside of the axis has no label row, so the join drops it.
    work.checks.append(
        deferred_check(
            chosen,
            nw.len() == len(positions),
            f"An index of axis {axis} is outside of the axis.",
            kind="index",
        )
    )
    _apply_chosen(work, axis, chosen, labels)
