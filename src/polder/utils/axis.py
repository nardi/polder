from collections.abc import Sequence


def normalize_axis(axis: int, ndim: int) -> int:
    """Return the non-negative position of an axis.

    A negative axis counts from the last axis, as in NumPy.

    Raises:
        IndexError: If the axis is outside of the range of an array with `ndim` axes.
    """
    if not -ndim <= axis < ndim:
        raise IndexError(
            f"Axis {axis} is out of range for an array with {ndim} dimensions."
        )
    return axis % ndim if ndim else axis


type AxisArgument = int | tuple[int, ...] | None
"""The `axis` argument of a reduction. `None` selects all axes."""


def normalize_axes(axis: AxisArgument, ndim: int) -> tuple[int, ...]:
    """Return the sorted non-negative positions of the axes that an `axis` argument
    selects.

    Raises:
        IndexError: If an axis is outside of the range of an array with `ndim` axes.
        ValueError: If an axis occurs more than once.
    """
    if axis is None:
        return tuple(range(ndim))
    axes = (axis,) if isinstance(axis, int) else tuple(axis)
    normalized = tuple(sorted(normalize_axis(a, ndim) for a in axes))
    if len(set(normalized)) != len(normalized):
        raise ValueError(f"The axes {axis} contain a repeated axis.")
    return normalized


def moveaxis_permutation(
    source: int | Sequence[int], destination: int | Sequence[int], ndim: int
) -> tuple[int, ...]:
    """Return the permutation of the axes that `moveaxis` applies.

    Entry `i` of the result is the old position of the axis that is at position `i` in the
    new array. The axes that are not moved keep their order.

    Raises:
        IndexError: If an axis is outside of the range of an array with `ndim` axes.
        ValueError: If `source` and `destination` have different lengths or repeat an axis.
    """
    sources = [
        normalize_axis(axis, ndim)
        for axis in ((source,) if isinstance(source, int) else source)
    ]
    destinations = [
        normalize_axis(axis, ndim)
        for axis in ((destination,) if isinstance(destination, int) else destination)
    ]
    if len(sources) != len(destinations):
        raise ValueError(
            "`source` and `destination` must have the same number of axes."
        )
    if len(set(sources)) != len(sources) or len(set(destinations)) != len(destinations):
        raise ValueError("`source` and `destination` must not repeat an axis.")
    # Each moved axis is inserted at its destination, in the order of the destinations.
    permutation = [axis for axis in range(ndim) if axis not in sources]
    for destination_axis, source_axis in sorted(zip(destinations, sources)):
        permutation.insert(destination_axis, source_axis)
    return tuple(permutation)


def contracted_axes(
    axes: int | tuple[Sequence[int], Sequence[int]], ndim1: int, ndim2: int
) -> tuple[list[int], list[int]]:
    """Return the contracted axes of the two arrays of `tensordot`, as non-negative
    positions.

    Raises:
        IndexError: If an axis is outside of the range of its array.
        ValueError: If the numbers of axes do not match or an axis is repeated.
    """
    if isinstance(axes, int):
        if axes < 0 or axes > min(ndim1, ndim2):
            raise ValueError(
                f"Cannot contract {axes} axes of arrays with {ndim1} and {ndim2} dimensions."
            )
        return list(range(ndim1 - axes, ndim1)), list(range(axes))
    axes1, axes2 = axes
    if len(axes1) != len(axes2):
        raise ValueError(
            "The sequences of axes must have the same length, but they have "
            f"{len(axes1)} and {len(axes2)} entries."
        )
    contracted1 = [normalize_axis(axis, ndim1) for axis in axes1]
    contracted2 = [normalize_axis(axis, ndim2) for axis in axes2]
    if len(set(contracted1)) != len(contracted1) or len(set(contracted2)) != len(
        contracted2
    ):
        raise ValueError("The contracted axes must not repeat an axis.")
    return contracted1, contracted2
