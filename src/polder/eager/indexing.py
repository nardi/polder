"""Helpers for the positions along an axis that an operation selects or reorders."""

from __future__ import annotations

from typing import Any

import numpy as np


def concrete_positions(index: Any, *, allow_boolean: bool = True) -> np.ndarray:
    """Convert an index array to a NumPy array of integer positions.

    The labels of the result depend on the positions, so the index must have concrete
    values. A boolean array selects the positions of its `True` entries. The labels of a
    traced array are not known during tracing, so such an index raises an error."""
    try:
        array = np.asarray(index)
    except TypeError as error:
        raise TypeError(
            "An index array must have concrete values, because the labels of the "
            "result depend on it. An array that is traced by `jax.jit` is not "
            "concrete."
        ) from error
    if array.ndim != 1:
        raise IndexError(
            "An index array must have one dimension, but it has "
            f"{array.ndim} dimensions."
        )
    if array.dtype == np.bool_:
        if not allow_boolean:
            raise TypeError("The indices must be integers, and not booleans.")
        return np.flatnonzero(array)
    if not np.issubdtype(array.dtype, np.integer):
        raise TypeError(
            f"An index array must have integers or booleans, not {array.dtype}."
        )
    return array


def contiguous_slice(positions: np.ndarray, *, increasing: bool) -> slice | None:
    """Return the slice that selects the same entries as `positions`, or `None` when no
    such slice exists.

    A slice of a NumPy array is a view and does not copy the values. The positions of a
    filter increase, so one comparison of the first and the last position is enough for
    them. Other positions need a check of each step."""
    count = len(positions)
    if count == 0:
        return slice(0, 0)
    first, last = int(positions[0]), int(positions[-1])
    if last - first + 1 != count:
        return None
    if not increasing and not np.all(np.diff(positions) == 1):
        return None
    return slice(first, last + 1)


def take_positions(positions: Any, size: int) -> np.ndarray:
    """Convert the `indices` argument of `take` to a NumPy array of non-negative positions
    along an axis with `size` entries.

    Raises:
        IndexError: If a position is outside of the axis.
        TypeError: If the indices are not concrete, as in a function traced by `jax.jit`.
    """
    array = concrete_positions(positions, allow_boolean=False)
    if len(array) and (array.min() < -size or array.max() >= size):
        raise IndexError(
            f"The indices of `take` are outside of an axis with {size} entries."
        )
    return np.where(array < 0, array + size, array)


def expand_ellipsis(indices: tuple[Any, ...], n_axes: int) -> tuple[Any, ...]:
    """Replace an `...` in an index tuple by the `slice(None)` entries that fill the
    remaining axes."""
    positions = [i for i, index in enumerate(indices) if index is Ellipsis]
    if not positions:
        return indices
    if len(positions) > 1:
        raise IndexError("An index can have only one ellipsis.")
    n_consumed = sum(
        1 for index in indices if index is not None and index is not Ellipsis
    )
    fill = (slice(None),) * max(n_axes - n_consumed, 0)
    (position,) = positions
    return indices[:position] + fill + indices[position + 1 :]
