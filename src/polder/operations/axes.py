"""Operations that change the order, the number or the selection of the axes of an array.

Each operation applies the same action to the labels as to the values, so a label row stays
with its entries."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from polder.operations.dispatch import dispatched
from polder.protocols.array import AnyFrameLabeledArray
from polder.utils.axis import AxisArgument

__all__ = [
    "permute_dims",
    "moveaxis",
    "matrix_transpose",
    "expand_dims",
    "squeeze",
    "flip",
    "roll",
    "take",
    "sort_by_labels",
    "broadcast_arrays",
]


@dispatched
def permute_dims[ArrayT: AnyFrameLabeledArray](
    array: ArrayT, /, axes: tuple[int, ...]
) -> ArrayT:
    """Permute the axes of an array. The label frames move with their axes.

    Args:
        array: The array.
        axes: The new order of the axes. It has one entry for each axis of the array.
    """
    raise NotImplementedError


@dispatched
def moveaxis[ArrayT: AnyFrameLabeledArray](
    array: ArrayT, source: int | tuple[int, ...], destination: int | tuple[int, ...], /
) -> ArrayT:
    """Move axes of an array to new positions. The label frames move with their axes.

    Args:
        array: The array.
        source: The positions of the axes to move.
        destination: The new positions of these axes.
    """
    raise NotImplementedError


@dispatched
def matrix_transpose[ArrayT: AnyFrameLabeledArray](array: ArrayT, /) -> ArrayT:
    """Swap the last two axes of an array. It is the same as `array.mT`."""
    raise NotImplementedError


@dispatched
def expand_dims[ArrayT: AnyFrameLabeledArray](
    array: ArrayT, /, *, axis: int = 0
) -> ArrayT:
    """Add an unlabeled axis of size 1. It is the same as an index with `None`.

    Args:
        array: The array.
        axis: The position of the new axis in the result.
    """
    raise NotImplementedError


@dispatched
def squeeze[ArrayT: AnyFrameLabeledArray](
    array: ArrayT, /, axis: int | tuple[int, ...]
) -> ArrayT:
    """Remove unlabeled axes of size 1.

    A labeled axis cannot be squeezed, also when its size is 1, because its label row would
    be lost. Remove such an axis with an integer index.

    Args:
        array: The array.
        axis: The axis or the axes to remove.

    Raises:
        ValueError: If an axis is labeled or its size is not 1.
    """
    raise NotImplementedError


@dispatched
def flip[ArrayT: AnyFrameLabeledArray](
    array: ArrayT, /, *, axis: AxisArgument = None
) -> ArrayT:
    """Reverse the order of the entries along axes. The labels are reversed with them.

    Args:
        array: The array.
        axis: The axis or the axes to flip. `None` flips all axes.
    """
    raise NotImplementedError


@dispatched
def roll[ArrayT: AnyFrameLabeledArray](
    array: ArrayT,
    /,
    shift: int | tuple[int, ...],
    *,
    axis: int | tuple[int, ...] | None = None,
) -> ArrayT:
    """Shift the entries along axes, with wrap-around. The labels shift with the entries.

    Each label row stays with its entry, so the result only changes the stored order. A
    difference between an entry and its neighbor needs `diff`.

    Args:
        array: The array.
        shift: The number of places to shift, for each axis.
        axis: The axis or the axes to shift. `None` is only allowed for an array with one
            dimension.
    """
    raise NotImplementedError


@dispatched
def take[ArrayT: AnyFrameLabeledArray](
    array: ArrayT, indices: Any, /, *, axis: int | None = None
) -> ArrayT:
    """Select entries along an axis by their positions. The label rows are selected too.

    The indices must be concrete, because the labels of the result depend on them. A NumPy
    array or a JAX array outside of `jax.jit` is concrete.

    Args:
        array: The array.
        indices: The positions, as an array with one dimension of integers.
        axis: The axis to select from. It can be `None` for an array with one dimension.
    """
    raise NotImplementedError


@dispatched
def sort_by_labels[ArrayT: AnyFrameLabeledArray](
    array: ArrayT, axis: int, by: str | Sequence[str], descending: bool = False
) -> ArrayT:
    """Sort the entries along an axis by the values of label columns.

    The positions come from the label frame, so the function works under `jax.jit`. Rows
    with equal values keep their stored order. Sorting by the values of the array is not
    possible, because the order of the labels would depend on the values.

    Args:
        array: The array.
        axis: The axis to sort.
        by: The label column or columns to sort by.
        descending: Whether to sort from large to small.

    Raises:
        UnlabeledAxisError: If the axis has no labels.
        ValueError: If a column is not in the labels of the axis.
    """
    raise NotImplementedError


@dispatched
def broadcast_arrays[ArrayT: AnyFrameLabeledArray](
    *arrays: ArrayT,
) -> tuple[ArrayT, ...]:
    """Align arrays and broadcast their unlabeled axes of size 1 to the labeled size.

    A broadcast axis gets the label frame of the array that has labels on it.

    Args:
        arrays: The arrays, which must have the same number of dimensions.
    """
    raise NotImplementedError
