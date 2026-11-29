"""Indexing of deferred arrays with `__getitem__`.

An expression, a slice with a positive step and an array of integers or booleans change
the frame of one axis without a computation. All other indices compute the array and use
the eager implementation. See `polder.eager.array` for the meaning of the indices.

The rows of an axis frame have the order of the column `__order`, which can have gaps
after a filter. A slice and an array of positions refer to the order without gaps, so
they first number the rows again."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import narwhals as nw
import numpy as np

from polder.eager.indexing import concrete_positions, expand_ellipsis
from polder.lazy.checks import deferred_check, merge_checks
from polder.lazy.frames import INDEX_DTYPE, with_index

if TYPE_CHECKING:
    from polder.deferred.array import Axis, DeferredFrameLabeledArray

_COUNT = "__count"
_OLD = "__old"
_NEW = "__new"


def _renumbered(frame: Any, order: str) -> Any:
    """Number the rows of a frame again from 0, in the order of the column `order`."""
    return (
        with_index(frame, "__dense", order_by=order)
        .drop(order)
        .rename({"__dense": order})
    )


def _with_count(frame: Any) -> Any:
    """Add the column `__count`, which has the number of rows of the frame."""
    return frame.join(
        frame.select(nw.len().cast(INDEX_DTYPE).alias(_COUNT)), how="cross"
    )


def _bound(value: int | None, default: int) -> nw.Expr:
    """The expression of a slice bound, with the negative bounds relative to the end."""
    if value is None:
        return nw.lit(default, INDEX_DTYPE)
    if value >= 0:
        return nw.lit(value, INDEX_DTYPE)
    return nw.max_horizontal(
        nw.lit(0, INDEX_DTYPE), nw.col(_COUNT) + nw.lit(value, INDEX_DTYPE)
    )


def _slice_frame(frame: Any, index: slice, order: str) -> Any:
    """Select the rows that a slice with a positive step selects."""
    start, stop, step = index.start, index.stop, index.step or 1
    frame = _with_count(_renumbered(frame, order))
    low = _bound(start, 0)
    position = nw.col(order)
    keep = position >= low
    if stop is not None:
        keep = keep & (position < _bound(stop, 0))
    if step != 1:
        keep = keep & ((position - low) % step == 0)
    selected = frame.filter(keep)
    new_order = ((position - low) // step) if step != 1 else position - low
    return selected.with_columns(new_order.alias(order)).drop(_COUNT)


def _positions_frame(
    axis: Axis,
    positions: np.ndarray,
    boolean_length: int | None,
    number: int,
    namespace: Any,
    lazy_backend: Any,
    order: str,
) -> tuple[Any, Any]:
    """Select and reorder the rows of an axis frame with an array of positions.

    Returns the new frame and the check of the positions."""
    frame = _with_count(_renumbered(axis.frame, order))
    chosen = nw.from_dict(
        {
            _OLD: positions.astype(np.int64),
            _NEW: np.arange(len(positions), dtype=np.int64),
        },
        backend=namespace,
    )
    chosen = (
        chosen.lazy() if lazy_backend is None else chosen.lazy(backend=lazy_backend)
    )
    counted = chosen.join(
        frame.select(nw.col(_COUNT)).unique(), how="cross"
    ).with_columns(
        nw
        .when(nw.col(_OLD) < 0)
        .then(nw.col(_OLD) + nw.col(_COUNT))
        .otherwise(nw.col(_OLD))
        .alias(_OLD)
    )
    in_range = (nw.col(_OLD) >= 0) & (nw.col(_OLD) < nw.col(_COUNT))
    check_expression = in_range.all()
    message = f"The indices are outside of axis {number}."
    if boolean_length is not None:
        check_expression = check_expression & (nw.col(_COUNT) == boolean_length).all()
        message = (
            f"The boolean index for axis {number} has {boolean_length} entries, "
            "which is not the size of the axis."
        )
    check = deferred_check(counted, check_expression, message, "index")
    selected = counted.select(_OLD, _NEW).join(
        frame.drop(_COUNT).rename({order: _OLD}), on=_OLD, how="inner"
    )
    return selected.drop(_OLD).rename({_NEW: order}), check


def getitem[ArrayT: DeferredFrameLabeledArray](array: ArrayT, indices: Any) -> ArrayT:
    """Index a deferred array. The indices have the same meaning as for the eager array."""
    from polder.deferred.array import ORDER, Axis

    if not isinstance(indices, tuple):
        indices = (indices,)
    indices = expand_ellipsis(indices, array.ndim)

    def eager() -> ArrayT:
        return array.from_eager(array.compute()[indices], array._lazy_backend)

    if len(indices) > array.ndim:
        return eager()

    axes = list(array._axes)
    checks: list[Any] = []
    for number, index in enumerate(indices):
        axis = axes[number]
        if isinstance(index, slice) and index == slice(None):
            continue
        if axis.frame is None:
            return eager()
        if isinstance(index, nw.Expr):
            axes[number] = Axis(
                axis.frame.filter(index), axis.columns, axis.positions, axis.unique
            )
        elif isinstance(index, slice) and (index.step is None or index.step > 0):
            axes[number] = Axis(
                _slice_frame(axis.frame, index, ORDER),
                axis.columns,
                axis.positions,
                axis.unique,
            )
        elif (
            hasattr(index, "dtype")
            and hasattr(index, "shape")
            and not isinstance(index, (nw.Expr, nw.Series))
        ):
            positions = concrete_positions(index)
            raw = np.asarray(index)
            boolean_length = len(raw) if raw.dtype == np.bool_ else None
            frame, check = _positions_frame(
                axis,
                positions,
                boolean_length,
                number,
                array._frame_namespace,
                array._lazy_backend,
                ORDER,
            )
            checks.append(check)
            axes[number] = Axis(frame, axis.columns, axis.positions, False)
        else:
            return eager()
    return array.derive(_axes=tuple(axes), _checks=merge_checks(array._checks, checks))
