"""Operations that change the data type or the device of the values."""

from __future__ import annotations

from typing import Any

from polder.operations.dispatch import dispatched
from polder.protocols.array import AnyFrameLabeledArray


@dispatched
def astype[ArrayT: AnyFrameLabeledArray](
    array: ArrayT, dtype: Any, /, *, copy: bool = True
) -> ArrayT:
    """Cast the values of an array to a data type.

    The labels do not change. The data type is a data type of the array library of the
    values, such as `xp.float32` for the namespace `xp` of the values.

    Args:
        array: The array to cast.
        dtype: The data type of the result.
        copy: Whether the result is always a copy. When `False`, the array is returned
            unchanged if it already has the data type.
    """
    raise NotImplementedError


@dispatched
def to_device[ArrayT: AnyFrameLabeledArray](
    array: ArrayT, device: Any, /, *, stream: Any = None
) -> ArrayT:
    """Move the values of an array to a device.

    The labels do not change. Use the `device` property of another array, or a device of
    the array library, as the device.

    Args:
        array: The array to move.
        device: The device of the result.
        stream: A stream for the copy, as in the array API.
    """
    raise NotImplementedError
