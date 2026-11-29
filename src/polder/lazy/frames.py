"""Helpers that connect polder to the typing and the engines of Narwhals frames."""

from __future__ import annotations

import importlib
from collections.abc import Sequence
from typing import Any, cast

import narwhals as nw

INDEX_DTYPE = nw.Int64
"""The data type of each index column, of the `axis` column and of the `size` column.
Some backends cannot join columns of different integer types. A signed type is necessary,
because some plans subtract from an index."""


def as_lazy(frame: nw.DataFrame[Any] | nw.LazyFrame[Any]) -> nw.LazyFrame[Any]:
    """Return a lazy frame for a frame that is eager or lazy.

    A frame of a constrained type variable can be either kind, so the type checker
    cannot tell which type `frame.lazy()` returns. The signature of this function
    states that the result is lazy in both cases."""
    return frame.lazy()


def with_index[FrameT: (nw.DataFrame[Any], nw.LazyFrame[Any])](
    frame: FrameT, name: str, *, order_by: str | Sequence[str] | None = None
) -> FrameT:
    """Add a row index column of the type `INDEX_DTYPE`.

    A lazy frame has no row order, so it needs `order_by`."""
    # The types of Narwhals have two signatures, one for each kind of frame, and the type
    # checker cannot choose between them for a constrained type variable.
    indexed = cast(Any, frame).with_row_index(name, order_by=order_by)
    return indexed.with_columns(nw.col(name).cast(INDEX_DTYPE))


def collect_frames(
    frames: Sequence[nw.DataFrame[Any] | nw.LazyFrame[Any]],
) -> list[nw.DataFrame[Any]]:
    """Collect frames, in one call when the backend has a function that collects several
    lazy frames together.

    Polars shares the common parts of the plans in `collect_all`. Narwhals has no function
    for this, so the native function is used. Polars is imported when it is needed, because
    the package does not depend on it. Frames of other backends are collected one at a
    time."""
    if frames and all(
        isinstance(frame, nw.LazyFrame) and frame.implementation.is_polars()
        for frame in frames
    ):
        polars = importlib.import_module("polars")
        collected = polars.collect_all([frame.to_native() for frame in frames])
        return [nw.from_native(frame) for frame in collected]
    return [as_lazy(frame).collect() for frame in frames]
