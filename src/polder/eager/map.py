from __future__ import annotations

from collections.abc import Callable
from typing import TYPE_CHECKING, Any

import polder.operations.binary as operation_module
import polder.operations.dispatch as dispatch
from polder.eager.align import align_operands
from polder.eager.value_array import array_equal

if TYPE_CHECKING:
    from polder.eager.array import AnyEagerFrameLabeledArray


def map_elementwise[ArrayT: AnyEagerFrameLabeledArray](
    function: Callable[..., Any], /, *arrays: ArrayT, check: bool = False
) -> ArrayT:
    # The array module imports this module, so the import cannot be at the top.
    from polder.eager.array import EagerFrameLabeledArray

    if not arrays or not all(
        isinstance(array, EagerFrameLabeledArray) for array in arrays
    ):
        raise TypeError(
            "`map_elementwise` needs at least one array, and all arrays must be eager "
            "arrays."
        )

    operands = align_operands(*arrays)
    values = function(*operands.values)

    expected_shape = tuple(
        len(frame) if frame is not None else 1 for frame in operands.labels
    )
    if tuple(values.shape) != expected_shape:
        raise ValueError(
            f"The function changed the shape from {expected_shape} to "
            f"{tuple(values.shape)}. A function for `map_elementwise` must return an "
            "array with the same shape."
        )

    if check:
        xp = operands.array.array_namespace
        # An elementwise function gives the reversed result for reversed values.
        reversed_values = function(*(xp.flip(value) for value in operands.values))
        if not array_equal(reversed_values, xp.flip(values), equal_nan=True):
            raise ValueError(
                "The function is not elementwise, because its result for reversed values "
                "is not the reversed result."
            )

    return type(operands.array)(operands.labels, values)


def register_operations(array_class: type) -> None:
    """Register the function for the eager array class."""
    dispatch.register(operation_module.map_elementwise, array_class, map_elementwise)
