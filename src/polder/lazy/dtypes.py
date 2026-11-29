"""Conversion between the data types of Narwhals and the data types of NumPy."""

from __future__ import annotations

import warnings
from typing import Any

import narwhals as nw
import numpy as np

_PAIRS: tuple[tuple[Any, type[np.generic]], ...] = (
    (nw.Boolean, np.bool_),
    (nw.Int8, np.int8),
    (nw.Int16, np.int16),
    (nw.Int32, np.int32),
    (nw.Int64, np.int64),
    (nw.UInt8, np.uint8),
    (nw.UInt16, np.uint16),
    (nw.UInt32, np.uint32),
    (nw.UInt64, np.uint64),
    (nw.Float32, np.float32),
    (nw.Float64, np.float64),
)


def numpy_dtype(dtype: Any) -> np.dtype[Any]:
    """Return the NumPy data type that corresponds to a Narwhals data type.

    Raises:
        TypeError: If the values of the array have no NumPy data type, such as a string.
    """
    for narwhals_type, numpy_type in _PAIRS:
        if dtype == narwhals_type:
            return np.dtype(numpy_type)
    raise TypeError(f"The data type {dtype} has no NumPy data type.")


def narwhals_dtype(dtype: Any) -> Any:
    """Return the Narwhals data type that corresponds to a NumPy data type, or to
    anything that `numpy.dtype` accepts, such as `"float32"`.

    Raises:
        TypeError: If the data type has no Narwhals data type, such as a complex one.
    """
    numpy_type = np.dtype(dtype)
    for narwhals_type, candidate in _PAIRS:
        if numpy_type == np.dtype(candidate):
            return narwhals_type
    raise TypeError(f"The data type {numpy_type} has no data type in the DataFrame.")


def result_dtype(function: Any, *operands: Any) -> np.dtype[Any]:
    """Return the NumPy data type that a NumPy function gives for operands.

    An operand is a NumPy data type or a Python scalar. The function runs on arrays with
    one entry, because some functions such as `min` need an entry. It only decides the
    data type. The data type follows the promotion rules of NumPy, in which a Python
    scalar takes the data type of the array. The lazy implementation casts its values to
    this type, because the eager implementation returns it."""
    prepared = [
        np.zeros(1, dtype=operand) if isinstance(operand, np.dtype) else operand
        for operand in operands
    ]
    # A function such as `std` with a correction warns for an array with one entry.
    with warnings.catch_warnings(), np.errstate(all="ignore"):
        warnings.simplefilter("ignore")
        return np.asarray(function(*prepared)).dtype


def cast_like_numpy(expression: nw.Expr, function: Any, *operands: Any) -> nw.Expr:
    """Cast an expression to the data type that a NumPy function gives for operands.

    The expression is returned as it is when that data type has no data type in the
    DataFrame, such as `float16`. The backend then uses its own result type."""
    try:
        return expression.cast(narwhals_dtype(result_dtype(function, *operands)))
    except TypeError:
        return expression
