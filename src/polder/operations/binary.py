"""Elementwise functions with two operands.

Each function is dispatched on the class of its first array operand. The operands are
aligned as in a binary operator, and a scalar is passed to the array library as it is."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from polder.operations.dispatch import dispatched
from polder.protocols.array import AnyFrameLabeledArray
from polder.protocols.value_array import Scalar

__all__ = [
    "add",
    "subtract",
    "multiply",
    "divide",
    "floor_divide",
    "remainder",
    "pow_",
    "bitwise_and",
    "bitwise_or",
    "bitwise_xor",
    "bitwise_left_shift",
    "bitwise_right_shift",
    "less",
    "less_equal",
    "greater",
    "greater_equal",
    "equal",
    "not_equal",
    "atan2",
    "hypot",
    "copysign",
    "logaddexp",
    "maximum",
    "minimum",
    "nextafter",
    "logical_and",
    "logical_or",
    "logical_xor",
    "clip",
    "where",
    "map_elementwise",
]


@dispatched
def add[ArrayT: AnyFrameLabeledArray](
    x1: ArrayT | Scalar, x2: ArrayT | Scalar, /
) -> ArrayT:
    """Add the entries of two arrays.

    Args:
        x1: An array or a Python scalar.
        x2: An array or a Python scalar. At least one operand must be an array.

    Returns:
        An array with the labels of the aligned operands.

    Raises:
        LabelAlignmentError: If the labels of the operands do not align.
        NotImplementedError: If the implementation of the array has no function.
    """
    raise NotImplementedError


@dispatched
def subtract[ArrayT: AnyFrameLabeledArray](
    x1: ArrayT | Scalar, x2: ArrayT | Scalar, /
) -> ArrayT:
    """Subtract the entries of `x2` from the entries of `x1`.

    Args:
        x1: An array or a Python scalar.
        x2: An array or a Python scalar. At least one operand must be an array.

    Returns:
        An array with the labels of the aligned operands.

    Raises:
        LabelAlignmentError: If the labels of the operands do not align.
        NotImplementedError: If the implementation of the array has no function.
    """
    raise NotImplementedError


@dispatched
def multiply[ArrayT: AnyFrameLabeledArray](
    x1: ArrayT | Scalar, x2: ArrayT | Scalar, /
) -> ArrayT:
    """Multiply the entries of two arrays.

    Args:
        x1: An array or a Python scalar.
        x2: An array or a Python scalar. At least one operand must be an array.

    Returns:
        An array with the labels of the aligned operands.

    Raises:
        LabelAlignmentError: If the labels of the operands do not align.
        NotImplementedError: If the implementation of the array has no function.
    """
    raise NotImplementedError


@dispatched
def divide[ArrayT: AnyFrameLabeledArray](
    x1: ArrayT | Scalar, x2: ArrayT | Scalar, /
) -> ArrayT:
    """Divide the entries of `x1` by the entries of `x2`. The result is a floating point array.

    Args:
        x1: An array or a Python scalar.
        x2: An array or a Python scalar. At least one operand must be an array.

    Returns:
        An array with the labels of the aligned operands.

    Raises:
        LabelAlignmentError: If the labels of the operands do not align.
        NotImplementedError: If the implementation of the array has no function.
    """
    raise NotImplementedError


@dispatched
def floor_divide[ArrayT: AnyFrameLabeledArray](
    x1: ArrayT | Scalar, x2: ArrayT | Scalar, /
) -> ArrayT:
    """Divide the entries of `x1` by the entries of `x2` and round down to an integer value.

    Args:
        x1: An array or a Python scalar.
        x2: An array or a Python scalar. At least one operand must be an array.

    Returns:
        An array with the labels of the aligned operands.

    Raises:
        LabelAlignmentError: If the labels of the operands do not align.
        NotImplementedError: If the implementation of the array has no function.
    """
    raise NotImplementedError


@dispatched
def remainder[ArrayT: AnyFrameLabeledArray](
    x1: ArrayT | Scalar, x2: ArrayT | Scalar, /
) -> ArrayT:
    """Return the remainder of the floor division of `x1` by `x2`. The sign of a remainder is the sign of `x2`.

    Args:
        x1: An array or a Python scalar.
        x2: An array or a Python scalar. At least one operand must be an array.

    Returns:
        An array with the labels of the aligned operands.

    Raises:
        LabelAlignmentError: If the labels of the operands do not align.
        NotImplementedError: If the implementation of the array has no function.
    """
    raise NotImplementedError


@dispatched
def pow_[ArrayT: AnyFrameLabeledArray](
    x1: ArrayT | Scalar, x2: ArrayT | Scalar, /
) -> ArrayT:
    """Raise the entries of `x1` to the power of the entries of `x2`. The function has the trailing underscore of the name of the builtin `pow`. The package exports it as `pow`.

    Args:
        x1: An array or a Python scalar.
        x2: An array or a Python scalar. At least one operand must be an array.

    Returns:
        An array with the labels of the aligned operands.

    Raises:
        LabelAlignmentError: If the labels of the operands do not align.
        NotImplementedError: If the implementation of the array has no function.
    """
    raise NotImplementedError


@dispatched
def bitwise_and[ArrayT: AnyFrameLabeledArray](
    x1: ArrayT | Scalar, x2: ArrayT | Scalar, /
) -> ArrayT:
    """Return the bitwise AND of the entries of two arrays.

    Args:
        x1: An array or a Python scalar.
        x2: An array or a Python scalar. At least one operand must be an array.

    Returns:
        An array with the labels of the aligned operands.

    Raises:
        LabelAlignmentError: If the labels of the operands do not align.
        NotImplementedError: If the implementation of the array has no function.
    """
    raise NotImplementedError


@dispatched
def bitwise_or[ArrayT: AnyFrameLabeledArray](
    x1: ArrayT | Scalar, x2: ArrayT | Scalar, /
) -> ArrayT:
    """Return the bitwise OR of the entries of two arrays.

    Args:
        x1: An array or a Python scalar.
        x2: An array or a Python scalar. At least one operand must be an array.

    Returns:
        An array with the labels of the aligned operands.

    Raises:
        LabelAlignmentError: If the labels of the operands do not align.
        NotImplementedError: If the implementation of the array has no function.
    """
    raise NotImplementedError


@dispatched
def bitwise_xor[ArrayT: AnyFrameLabeledArray](
    x1: ArrayT | Scalar, x2: ArrayT | Scalar, /
) -> ArrayT:
    """Return the bitwise XOR of the entries of two arrays.

    Args:
        x1: An array or a Python scalar.
        x2: An array or a Python scalar. At least one operand must be an array.

    Returns:
        An array with the labels of the aligned operands.

    Raises:
        LabelAlignmentError: If the labels of the operands do not align.
        NotImplementedError: If the implementation of the array has no function.
    """
    raise NotImplementedError


@dispatched
def bitwise_left_shift[ArrayT: AnyFrameLabeledArray](
    x1: ArrayT | Scalar, x2: ArrayT | Scalar, /
) -> ArrayT:
    """Shift the bits of the entries of `x1` to the left by the entries of `x2`.

    Args:
        x1: An array or a Python scalar.
        x2: An array or a Python scalar. At least one operand must be an array.

    Returns:
        An array with the labels of the aligned operands.

    Raises:
        LabelAlignmentError: If the labels of the operands do not align.
        NotImplementedError: If the implementation of the array has no function.
    """
    raise NotImplementedError


@dispatched
def bitwise_right_shift[ArrayT: AnyFrameLabeledArray](
    x1: ArrayT | Scalar, x2: ArrayT | Scalar, /
) -> ArrayT:
    """Shift the bits of the entries of `x1` to the right by the entries of `x2`.

    Args:
        x1: An array or a Python scalar.
        x2: An array or a Python scalar. At least one operand must be an array.

    Returns:
        An array with the labels of the aligned operands.

    Raises:
        LabelAlignmentError: If the labels of the operands do not align.
        NotImplementedError: If the implementation of the array has no function.
    """
    raise NotImplementedError


@dispatched
def less[ArrayT: AnyFrameLabeledArray](
    x1: ArrayT | Scalar, x2: ArrayT | Scalar, /
) -> ArrayT:
    """Compare `x1 < x2` for each entry.

    Args:
        x1: An array or a Python scalar.
        x2: An array or a Python scalar. At least one operand must be an array.

    Returns:
        An array with the labels of the aligned operands.

    Raises:
        LabelAlignmentError: If the labels of the operands do not align.
        NotImplementedError: If the implementation of the array has no function.
    """
    raise NotImplementedError


@dispatched
def less_equal[ArrayT: AnyFrameLabeledArray](
    x1: ArrayT | Scalar, x2: ArrayT | Scalar, /
) -> ArrayT:
    """Compare `x1 <= x2` for each entry.

    Args:
        x1: An array or a Python scalar.
        x2: An array or a Python scalar. At least one operand must be an array.

    Returns:
        An array with the labels of the aligned operands.

    Raises:
        LabelAlignmentError: If the labels of the operands do not align.
        NotImplementedError: If the implementation of the array has no function.
    """
    raise NotImplementedError


@dispatched
def greater[ArrayT: AnyFrameLabeledArray](
    x1: ArrayT | Scalar, x2: ArrayT | Scalar, /
) -> ArrayT:
    """Compare `x1 > x2` for each entry.

    Args:
        x1: An array or a Python scalar.
        x2: An array or a Python scalar. At least one operand must be an array.

    Returns:
        An array with the labels of the aligned operands.

    Raises:
        LabelAlignmentError: If the labels of the operands do not align.
        NotImplementedError: If the implementation of the array has no function.
    """
    raise NotImplementedError


@dispatched
def greater_equal[ArrayT: AnyFrameLabeledArray](
    x1: ArrayT | Scalar, x2: ArrayT | Scalar, /
) -> ArrayT:
    """Compare `x1 >= x2` for each entry.

    Args:
        x1: An array or a Python scalar.
        x2: An array or a Python scalar. At least one operand must be an array.

    Returns:
        An array with the labels of the aligned operands.

    Raises:
        LabelAlignmentError: If the labels of the operands do not align.
        NotImplementedError: If the implementation of the array has no function.
    """
    raise NotImplementedError


@dispatched
def equal[ArrayT: AnyFrameLabeledArray](
    x1: ArrayT | Scalar, x2: ArrayT | Scalar, /
) -> ArrayT:
    """Compare `x1 == x2` for each entry. The result is an array of booleans.

    Args:
        x1: An array or a Python scalar.
        x2: An array or a Python scalar. At least one operand must be an array.

    Returns:
        An array with the labels of the aligned operands.

    Raises:
        LabelAlignmentError: If the labels of the operands do not align.
        NotImplementedError: If the implementation of the array has no function.
    """
    raise NotImplementedError


@dispatched
def not_equal[ArrayT: AnyFrameLabeledArray](
    x1: ArrayT | Scalar, x2: ArrayT | Scalar, /
) -> ArrayT:
    """Compare `x1 != x2` for each entry. The result is an array of booleans.

    Args:
        x1: An array or a Python scalar.
        x2: An array or a Python scalar. At least one operand must be an array.

    Returns:
        An array with the labels of the aligned operands.

    Raises:
        LabelAlignmentError: If the labels of the operands do not align.
        NotImplementedError: If the implementation of the array has no function.
    """
    raise NotImplementedError


@dispatched
def atan2[ArrayT: AnyFrameLabeledArray](
    x1: ArrayT | Scalar, x2: ArrayT | Scalar, /
) -> ArrayT:
    """Return the inverse tangent of `x1 / x2`. The signs of both operands select the quadrant.

    Args:
        x1: An array or a Python scalar.
        x2: An array or a Python scalar. At least one operand must be an array.

    Returns:
        An array with the labels of the aligned operands.

    Raises:
        LabelAlignmentError: If the labels of the operands do not align.
        NotImplementedError: If the implementation of the array has no function.
    """
    raise NotImplementedError


@dispatched
def hypot[ArrayT: AnyFrameLabeledArray](
    x1: ArrayT | Scalar, x2: ArrayT | Scalar, /
) -> ArrayT:
    """Return the square root of the sum of the squares of the entries of two arrays.

    Args:
        x1: An array or a Python scalar.
        x2: An array or a Python scalar. At least one operand must be an array.

    Returns:
        An array with the labels of the aligned operands.

    Raises:
        LabelAlignmentError: If the labels of the operands do not align.
        NotImplementedError: If the implementation of the array has no function.
    """
    raise NotImplementedError


@dispatched
def copysign[ArrayT: AnyFrameLabeledArray](
    x1: ArrayT | Scalar, x2: ArrayT | Scalar, /
) -> ArrayT:
    """Give the entries of `x1` the signs of the entries of `x2`.

    Args:
        x1: An array or a Python scalar.
        x2: An array or a Python scalar. At least one operand must be an array.

    Returns:
        An array with the labels of the aligned operands.

    Raises:
        LabelAlignmentError: If the labels of the operands do not align.
        NotImplementedError: If the implementation of the array has no function.
    """
    raise NotImplementedError


@dispatched
def logaddexp[ArrayT: AnyFrameLabeledArray](
    x1: ArrayT | Scalar, x2: ArrayT | Scalar, /
) -> ArrayT:
    """Return the logarithm of the sum of the exponentials of the entries of two arrays.

    Args:
        x1: An array or a Python scalar.
        x2: An array or a Python scalar. At least one operand must be an array.

    Returns:
        An array with the labels of the aligned operands.

    Raises:
        LabelAlignmentError: If the labels of the operands do not align.
        NotImplementedError: If the implementation of the array has no function.
    """
    raise NotImplementedError


@dispatched
def maximum[ArrayT: AnyFrameLabeledArray](
    x1: ArrayT | Scalar, x2: ArrayT | Scalar, /
) -> ArrayT:
    """Return the larger of the entries of two arrays.

    Args:
        x1: An array or a Python scalar.
        x2: An array or a Python scalar. At least one operand must be an array.

    Returns:
        An array with the labels of the aligned operands.

    Raises:
        LabelAlignmentError: If the labels of the operands do not align.
        NotImplementedError: If the implementation of the array has no function.
    """
    raise NotImplementedError


@dispatched
def minimum[ArrayT: AnyFrameLabeledArray](
    x1: ArrayT | Scalar, x2: ArrayT | Scalar, /
) -> ArrayT:
    """Return the smaller of the entries of two arrays.

    Args:
        x1: An array or a Python scalar.
        x2: An array or a Python scalar. At least one operand must be an array.

    Returns:
        An array with the labels of the aligned operands.

    Raises:
        LabelAlignmentError: If the labels of the operands do not align.
        NotImplementedError: If the implementation of the array has no function.
    """
    raise NotImplementedError


@dispatched
def nextafter[ArrayT: AnyFrameLabeledArray](
    x1: ArrayT | Scalar, x2: ArrayT | Scalar, /
) -> ArrayT:
    """Return the next floating point value after the entries of `x1` in the direction of `x2`.

    Args:
        x1: An array or a Python scalar.
        x2: An array or a Python scalar. At least one operand must be an array.

    Returns:
        An array with the labels of the aligned operands.

    Raises:
        LabelAlignmentError: If the labels of the operands do not align.
        NotImplementedError: If the implementation of the array has no function.
    """
    raise NotImplementedError


@dispatched
def logical_and[ArrayT: AnyFrameLabeledArray](
    x1: ArrayT | Scalar, x2: ArrayT | Scalar, /
) -> ArrayT:
    """Return the logical AND of the entries of two boolean arrays.

    Args:
        x1: An array or a Python scalar.
        x2: An array or a Python scalar. At least one operand must be an array.

    Returns:
        An array with the labels of the aligned operands.

    Raises:
        LabelAlignmentError: If the labels of the operands do not align.
        NotImplementedError: If the implementation of the array has no function.
    """
    raise NotImplementedError


@dispatched
def logical_or[ArrayT: AnyFrameLabeledArray](
    x1: ArrayT | Scalar, x2: ArrayT | Scalar, /
) -> ArrayT:
    """Return the logical OR of the entries of two boolean arrays.

    Args:
        x1: An array or a Python scalar.
        x2: An array or a Python scalar. At least one operand must be an array.

    Returns:
        An array with the labels of the aligned operands.

    Raises:
        LabelAlignmentError: If the labels of the operands do not align.
        NotImplementedError: If the implementation of the array has no function.
    """
    raise NotImplementedError


@dispatched
def logical_xor[ArrayT: AnyFrameLabeledArray](
    x1: ArrayT | Scalar, x2: ArrayT | Scalar, /
) -> ArrayT:
    """Return the logical XOR of the entries of two boolean arrays.

    Args:
        x1: An array or a Python scalar.
        x2: An array or a Python scalar. At least one operand must be an array.

    Returns:
        An array with the labels of the aligned operands.

    Raises:
        LabelAlignmentError: If the labels of the operands do not align.
        NotImplementedError: If the implementation of the array has no function.
    """
    raise NotImplementedError


@dispatched
def clip[ArrayT: AnyFrameLabeledArray](
    x: ArrayT, /, min: ArrayT | Scalar | None = None, max: ArrayT | Scalar | None = None
) -> ArrayT:
    """Limit the entries of an array to a range.

    Args:
        x: The array to clip.
        min: The lower limit, as an array or a Python scalar. `None` sets no lower limit.
        max: The upper limit, as an array or a Python scalar. `None` sets no upper limit.

    Returns:
        An array with the labels of the aligned operands.
    """
    raise NotImplementedError


@dispatched
def where[ArrayT: AnyFrameLabeledArray](
    condition: ArrayT, x1: ArrayT | Scalar, x2: ArrayT | Scalar, /
) -> ArrayT:
    """Choose the entries of `x1` where the condition is true and the entries of `x2`
    elsewhere.

    The operands are aligned, so the three arrays can have their labels in another order.

    Args:
        condition: An array of booleans.
        x1: An array or a Python scalar.
        x2: An array or a Python scalar.

    Returns:
        An array with the labels of the aligned operands.
    """
    raise NotImplementedError


@dispatched
def map_elementwise[ArrayT: AnyFrameLabeledArray](
    function: Callable[..., Any], /, *arrays: ArrayT, check: bool = False
) -> ArrayT:
    """Apply a function to the values of arrays, and keep the labels.

    The arrays are aligned, and the function is called one time with the value arrays. It
    is not called for each entry. The function must return an array with the same shape,
    and each entry of the result must depend only on the entries of the arguments at the
    same position. A function such as `sin` has this property, and a function such as
    `cumsum` or `sort` does not. polder cannot check this in general, so the labels of the
    result are only correct for a function that acts on each entry alone.

    Use the function for an array function that polder does not wrap, such as a function
    from `jax.scipy.special`. For a function that is not elementwise, call it on
    `array.values()` and create a new array with `from_values_and_labels`, so that the
    code states the labels.

    Args:
        function: A function from value arrays to a value array of the same shape.
        arrays: The arrays that are the arguments of the function.
        check: Whether to test that the function is elementwise. The test calls the
            function a second time, on the values in reverse order along each axis, and
            compares the result with the reversed first result. It does not find a
            function that is symmetric under the reversal. The test needs concrete values,
            so it raises the error of JAX under `jax.jit`.

    Returns:
        An array with the labels of the aligned arrays.

    Raises:
        ValueError: If the shape of the result is not the shape of the arrays, or the test
            of `check` fails.
    """
    raise NotImplementedError
