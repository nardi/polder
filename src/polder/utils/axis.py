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
