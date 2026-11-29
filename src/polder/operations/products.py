"""Products of arrays that contract axes.

A contraction removes the axes that it sums over, and it aligns them first, so the label
rows of a contracted axis must match."""

from __future__ import annotations

from collections.abc import Sequence

from polder.operations.dispatch import dispatched
from polder.protocols.array import AnyFrameLabeledArray

__all__ = ["matmul", "tensordot", "vecdot"]


@dispatched
def matmul[ArrayT: AnyFrameLabeledArray](x1: ArrayT, x2: ArrayT, /) -> ArrayT:
    """Return the matrix product of two arrays. It is the same as `x1 @ x2`.

    The shapes follow the array API. The last axis of `x1` is aligned with the second to
    last axis of `x2`, or with its only axis when `x2` is a vector. The stack axes in front of
    the matrix axes are aligned and broadcast as in a binary operation. The result has the
    stack labels, the labels of the second to last axis of `x1` and the labels of the last axis
    of `x2`. The axis of a vector is removed from the result.

    Args:
        x1: The first array, with at least one dimension.
        x2: The second array, with at least one dimension.

    Raises:
        LabelAlignmentError: If the labels of the contracted axes or the stack axes do not
            align.
    """
    raise NotImplementedError


@dispatched
def tensordot[ArrayT: AnyFrameLabeledArray](
    x1: ArrayT,
    x2: ArrayT,
    /,
    *,
    axes: int | tuple[Sequence[int], Sequence[int]] = 2,
) -> ArrayT:
    """Contract the entries of two arrays along pairs of axes.

    The contracted axes are aligned and removed. The result has the remaining axes of `x1`,
    followed by the remaining axes of `x2`, each with its label frame.

    Args:
        x1: The first array.
        x2: The second array.
        axes: An integer `N` contracts the last `N` axes of `x1` with the first `N` axes of
            `x2`. A tuple of two sequences gives the contracted axes of `x1` and of `x2`, which
            are paired in order.

    Raises:
        LabelAlignmentError: If the labels of a pair of contracted axes do not align.
        ValueError: If the sequences of axes have different lengths.
    """
    raise NotImplementedError


@dispatched
def vecdot[ArrayT: AnyFrameLabeledArray](
    x1: ArrayT, x2: ArrayT, /, *, axis: int = -1
) -> ArrayT:
    """Return the dot product of two arrays along an axis.

    The arrays are aligned along all axes, as in a binary operation. The axis is then
    contracted and removed. For complex values, the entries of `x1` are conjugated.

    Args:
        x1: The first array.
        x2: The second array, with the same number of dimensions.
        axis: The axis to contract.

    Raises:
        LabelAlignmentError: If the labels of the arrays do not align.
    """
    raise NotImplementedError
