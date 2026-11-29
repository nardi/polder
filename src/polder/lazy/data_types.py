"""Operations that change the data type, the device or the values of lazy arrays."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import narwhals as nw

import polder.operations.data_types as data_types_module
import polder.operations.dispatch as dispatch
import polder.operations.like as like_module
from polder.lazy.dtypes import narwhals_dtype, numpy_dtype
from polder.protocols.value_array import Scalar

if TYPE_CHECKING:
    from polder.lazy.array import AnyLazyFrameLabeledArray


def _check_device(device: Any) -> None:
    """Lazy arrays have the device `"cpu"`, because `values()` returns a NumPy array."""
    if device is not None and device != "cpu":
        raise ValueError(f"Lazy arrays only have the device 'cpu', not {device!r}.")


def astype[ArrayT: AnyLazyFrameLabeledArray](
    array: ArrayT, dtype: Any, /, *, copy: bool = True
) -> ArrayT:
    """Cast the values to a data type. The data type is anything that NumPy accepts as a
    data type, such as `numpy.float32` or `"float32"`."""
    target = narwhals_dtype(dtype)
    if not copy and array._values.collect_schema()["value"] == target:
        return array
    values = array._values.with_columns(nw.col("value").cast(target))
    return array._replace(_values=values)


def to_device[ArrayT: AnyLazyFrameLabeledArray](
    array: ArrayT, device: Any, /, *, stream: Any = None
) -> ArrayT:
    """Return the array. The only device of a lazy array is `"cpu"`."""
    _check_device(device)
    return array


def _filled[ArrayT: AnyLazyFrameLabeledArray](
    array: ArrayT, fill_value: Scalar, dtype: Any, device: Any
) -> ArrayT:
    """Create an array with the same shape and labels, in which each value is
    `fill_value`."""
    _check_device(device)
    if isinstance(fill_value, complex):
        raise NotImplementedError("Lazy arrays do not support complex-valued scalars.")
    target = (
        narwhals_dtype(dtype)
        if dtype is not None
        else narwhals_dtype(numpy_dtype(array._values.collect_schema()["value"]))
    )
    values = array._values.with_columns(nw.lit(fill_value).cast(target).alias("value"))
    return array._replace(_values=values)


def zeros_like[ArrayT: AnyLazyFrameLabeledArray](
    array: ArrayT, /, *, dtype: Any = None, device: Any = None
) -> ArrayT:
    return _filled(array, 0, dtype, device)


def ones_like[ArrayT: AnyLazyFrameLabeledArray](
    array: ArrayT, /, *, dtype: Any = None, device: Any = None
) -> ArrayT:
    return _filled(array, 1, dtype, device)


def empty_like[ArrayT: AnyLazyFrameLabeledArray](
    array: ArrayT, /, *, dtype: Any = None, device: Any = None
) -> ArrayT:
    """The values are zeros, because a lazy array has no uninitialized values."""
    return _filled(array, 0, dtype, device)


def full_like[ArrayT: AnyLazyFrameLabeledArray](
    array: ArrayT, fill_value: Scalar, /, *, dtype: Any = None, device: Any = None
) -> ArrayT:
    return _filled(array, fill_value, dtype, device)


def register_operations(array_class: type) -> None:
    """Register the operations for the lazy array class."""
    dispatch.register(data_types_module.astype, array_class, astype)
    dispatch.register(data_types_module.to_device, array_class, to_device)
    for function in (zeros_like, ones_like, empty_like, full_like):
        dispatch.register(
            getattr(like_module, function.__name__), array_class, function
        )
