"""Operations that create an array with the shape and the labels of another array."""

from __future__ import annotations

from typing import Any

from polder.operations.dispatch import dispatched
from polder.protocols.array import AnyFrameLabeledArray
from polder.protocols.value_array import Scalar


@dispatched
def zeros_like[ArrayT: AnyFrameLabeledArray](
    array: ArrayT, /, *, dtype: Any = None, device: Any = None
) -> ArrayT:
    """Create an array of zeros with the shape and the labels of `array`.

    Args:
        array: The array that gives the shape and the labels.
        dtype: The data type of the result. The default is the data type of `array`.
        device: The device of the result. The default is the device of `array`.
    """
    raise NotImplementedError


@dispatched
def ones_like[ArrayT: AnyFrameLabeledArray](
    array: ArrayT, /, *, dtype: Any = None, device: Any = None
) -> ArrayT:
    """Create an array of ones with the shape and the labels of `array`.

    Args:
        array: The array that gives the shape and the labels.
        dtype: The data type of the result. The default is the data type of `array`.
        device: The device of the result. The default is the device of `array`.
    """
    raise NotImplementedError


@dispatched
def empty_like[ArrayT: AnyFrameLabeledArray](
    array: ArrayT, /, *, dtype: Any = None, device: Any = None
) -> ArrayT:
    """Create an array with the shape and the labels of `array` and with values that
    are not defined.

    Args:
        array: The array that gives the shape and the labels.
        dtype: The data type of the result. The default is the data type of `array`.
        device: The device of the result. The default is the device of `array`.
    """
    raise NotImplementedError


@dispatched
def full_like[ArrayT: AnyFrameLabeledArray](
    array: ArrayT, fill_value: Scalar, /, *, dtype: Any = None, device: Any = None
) -> ArrayT:
    """Create an array of one value with the shape and the labels of `array`.

    Args:
        array: The array that gives the shape and the labels.
        fill_value: The value of each entry.
        dtype: The data type of the result. The default is the data type of `array`.
        device: The device of the result. The default is the device of `array`.
    """
    raise NotImplementedError
