"""The difference of neighboring entries along an axis."""

from __future__ import annotations

from polder.operations.dispatch import dispatched
from polder.protocols.array import AnyFrameLabeledArray

__all__ = ["diff"]


@dispatched
def diff[ArrayT: AnyFrameLabeledArray](
    array: ArrayT, /, *, axis: int = -1, n: int = 1
) -> ArrayT:
    """Return the differences of neighboring entries along an axis.

    Each result entry combines two entries, so the labels of the two rows combine in the
    same way. The function applies the difference to every label column of the axis, which
    must have an integer, floating point, date, datetime or duration type. The difference of
    two dates or datetimes is a duration. To difference one column only, use `pivot` to move
    the other label columns to another axis first.

    The function sorts the label rows by all their columns, in the order of the columns, and
    pairs each row with the previous row in this order. The result therefore does not depend
    on the stored order of the label rows. The result has the sorted order.

    The rows of the result labels can repeat, for example when the labels have a regular
    grid. The labels of two results with equal label frames still combine without a join, and
    a join raises `DuplicateLabelError` for a repeated row.

    The arguments `prepend` and `append` of the array API are not supported. Use `concat`
    before the call.

    Args:
        array: The array.
        axis: The axis to difference along. It must have labels.
        n: The number of times to apply the difference. The sort happens one time. The
            result has `n` entries fewer along the axis, or none if the axis has fewer than
            `n` entries.

    Raises:
        UnlabeledAxisError: If the axis has no labels.
        TypeError: If a label column has a type that has no difference, such as a string.
        ValueError: If `n` is negative.
    """
    raise NotImplementedError
