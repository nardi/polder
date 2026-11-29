from __future__ import annotations

from typing import TYPE_CHECKING, Any

import polder.operations.dispatch as dispatch
import polder.operations.like as operation_module
from polder.protocols.value_array import Scalar

if TYPE_CHECKING:
    from polder.eager.array import AnyEagerFrameLabeledArray


def zeros_like[ArrayT: AnyEagerFrameLabeledArray](
    array: ArrayT, /, *, dtype: Any = None, device: Any = None
) -> ArrayT:
    values = array.array_namespace.zeros_like(array._values, dtype=dtype, device=device)
    return type(array)(array._labels, values)


def ones_like[ArrayT: AnyEagerFrameLabeledArray](
    array: ArrayT, /, *, dtype: Any = None, device: Any = None
) -> ArrayT:
    values = array.array_namespace.ones_like(array._values, dtype=dtype, device=device)
    return type(array)(array._labels, values)


def empty_like[ArrayT: AnyEagerFrameLabeledArray](
    array: ArrayT, /, *, dtype: Any = None, device: Any = None
) -> ArrayT:
    values = array.array_namespace.empty_like(array._values, dtype=dtype, device=device)
    return type(array)(array._labels, values)


def full_like[ArrayT: AnyEagerFrameLabeledArray](
    array: ArrayT, fill_value: Scalar, /, *, dtype: Any = None, device: Any = None
) -> ArrayT:
    values = array.array_namespace.full_like(
        array._values, fill_value, dtype=dtype, device=device
    )
    return type(array)(array._labels, values)


def register_operations(array_class: type) -> None:
    """Register the operations for the eager array class."""
    for function in (zeros_like, ones_like, empty_like, full_like):
        dispatch.register(
            getattr(operation_module, function.__name__), array_class, function
        )
