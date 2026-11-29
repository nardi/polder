from __future__ import annotations

from typing import TYPE_CHECKING, Any

import array_api_compat

import polder.operations.data_types as operation_module
import polder.operations.dispatch as dispatch

if TYPE_CHECKING:
    from polder.eager.array import AnyEagerFrameLabeledArray


def astype[ArrayT: AnyEagerFrameLabeledArray](
    array: ArrayT, dtype: Any, /, *, copy: bool = True
) -> ArrayT:
    values = array.array_namespace.astype(array._values, dtype, copy=copy)
    return type(array)(array._labels, values)


def to_device[ArrayT: AnyEagerFrameLabeledArray](
    array: ArrayT, device: Any, /, *, stream: Any = None
) -> ArrayT:
    values = array_api_compat.to_device(array._values, device, stream=stream)
    return type(array)(array._labels, values)


def register_operations(array_class: type) -> None:
    """Register the operations for the eager array class."""
    dispatch.register(operation_module.astype, array_class, astype)
    dispatch.register(operation_module.to_device, array_class, to_device)
