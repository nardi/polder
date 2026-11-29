"""Alignment of frame-labeled arrays.

The function `align` dispatches on the first array with `functools.singledispatch`. An
implementation registers its own function for its array class, so that this module does
not import the implementations."""

from collections.abc import Callable, Iterable
from functools import singledispatch
from typing import Any

from polder.protocols.array import AnyFrameLabeledArray

type AxisNumbers = tuple[int, ...]
"""A set of axes to align over the provided arrays."""


@singledispatch
def _align(
    *arrays: Any,
    axes: Iterable[AxisNumbers] | None = None,
    check_only: bool = False,
) -> tuple[Any, ...]:
    raise NotImplementedError(
        f"`align` is not implemented for {type(arrays[0]).__name__}."
    )


def register(array_class: type, implementation: Callable[..., Any]) -> None:
    """Register the implementation of `align` for an array class."""
    _align.register(array_class, implementation)


def align[ArrayT: AnyFrameLabeledArray](
    *arrays: ArrayT,
    axes: Iterable[AxisNumbers] | None = None,
    check_only: bool = False,
) -> tuple[ArrayT, ...]:
    """Aligns a number of frame-labeled arrays along all axes. The alignment rules are as follows:

    1. All arrays must have the same number of axes.
    2. Unlabeled (size-1) axes are already aligned, since they will be broadcasted.
    3. Scalars are already aligned, since they will be broadcasted.
    4. All label frames for a single axis will be aligned by reordering, so they must have the same
       length.
    5. All label frames for a single axis must have the same columns.
    6. After alignment, all label frames for each axis will be identical, unless they are `None`.

    Label frames that are the same object or have the same rows are not joined, and the
    values are not copied.

    Args:
        axes: Optional specification of axes to align. If None, aligns all axes.
        check_only: If True, only check whether the arrays are aligned, and if so return
            them unchanged. When True, nothing is reordered.

    Returns:
        The input arrays, reordered so that their labels are aligned along every axis.

    Raises:
        LabelAlignmentError: If the label frames have different columns or rows, or
            `check_only` is True and the labels are not aligned.
        TypeError: If the arrays have different implementations.
    """
    if not arrays:
        return ()
    return _align(*arrays, axes=axes, check_only=check_only)
