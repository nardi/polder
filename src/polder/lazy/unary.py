from __future__ import annotations

import operator
from collections.abc import Callable
from typing import TYPE_CHECKING, Any

import narwhals as nw
import numpy as np
from narwhals import Expr

import polder.operations.unary as operation_module
from polder.lazy.dtypes import cast_like_numpy, numpy_dtype

if TYPE_CHECKING:
    from polder.lazy.array import AnyLazyFrameLabeledArray

__all__ = [
    "pos",
    "neg",
    "abs_",
    "invert",
    "bitwise_invert",
    "ceil",
    "cos",
    "exp",
    "expm1",
    "floor",
    "isfinite",
    "isnan",
    "log",
    "log2",
    "log10",
    "logical_not",
    "reciprocal",
    "round_",
    "signbit",
    "sin",
    "sqrt",
    "square",
]


def _generate_unop(
    op: Callable[[nw.Expr], nw.Expr],
    numpy_function: Callable[..., Any],
):
    """Generates a unary operation by applying a Narwhals expression
    transformation to the `value` column of the lazy array's `values` frame.

    The NumPy function with the same meaning decides the data type of the result,
    because the eager implementation returns that data type."""

    def _perform_unop[ArrayT: AnyLazyFrameLabeledArray](arr: ArrayT, /) -> ArrayT:
        dtype = numpy_dtype(arr._values.collect_schema()["value"])
        expression = cast_like_numpy(op(nw.col("value")), numpy_function, dtype)
        return arr._replace(_values=arr._values.with_columns(expression.alias("value")))

    return _perform_unop


# Operators
# Narwhals Expr does not support unary + or -, so we use arithmetic for neg and
# the identity for pos.
pos = _generate_unop(lambda e: e, np.positive)
neg = _generate_unop(lambda e: nw.lit(0) - e, np.negative)
abs_ = _generate_unop(Expr.abs, np.abs)
invert = _generate_unop(operator.invert, np.invert)

# Trigonometric functions (only cos and sin are available in Narwhals Expr)
cos = _generate_unop(Expr.cos, np.cos)
sin = _generate_unop(Expr.sin, np.sin)

# Exponential and logarithmic functions
exp = _generate_unop(Expr.exp, np.exp)
expm1 = _generate_unop(lambda e: e.exp() - 1, np.expm1)
log = _generate_unop(Expr.log, np.log)
log2 = _generate_unop(lambda e: e.log(2), np.log2)
log10 = _generate_unop(lambda e: e.log(10), np.log10)

# Rounding functions
ceil = _generate_unop(Expr.ceil, np.ceil)
floor = _generate_unop(Expr.floor, np.floor)
round_ = _generate_unop(Expr.round, np.round)

# Reciprocal and power functions
reciprocal = _generate_unop(lambda e: nw.lit(1) / e, np.reciprocal)
sqrt = _generate_unop(Expr.sqrt, np.sqrt)
square = _generate_unop(lambda e: e**2, np.square)

# Bitwise functions
bitwise_invert = _generate_unop(operator.invert, np.invert)

# Logical and classification functions
isfinite = _generate_unop(Expr.is_finite, np.isfinite)
isnan = _generate_unop(Expr.is_nan, np.isnan)
logical_not = _generate_unop(operator.invert, np.logical_not)
signbit = _generate_unop(lambda e: e < 0, np.signbit)


def register_operations(array_class: type) -> None:
    """Register the unary operations for the lazy array class."""
    for name in __all__:
        getattr(operation_module, name).register(array_class, globals()[name])
