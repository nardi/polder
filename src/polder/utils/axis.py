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
