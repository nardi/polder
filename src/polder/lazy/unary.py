from __future__ import annotations

import operator
from collections.abc import Callable
from typing import TYPE_CHECKING, Any

import narwhals as nw
import numpy as np
from narwhals import Expr

import polder.operations.unary as operation_module
from polder.lazy.dtypes import cast_like_numpy, numpy_dtype
from polder.lazy.native import apply_to_value, native_function

if TYPE_CHECKING:
    from polder.lazy.array import AnyLazyFrameLabeledArray

__all__ = [
    "acos",
    "acosh",
    "asin",
    "asinh",
    "atan",
    "atanh",
    "conj",
    "cosh",
    "imag",
    "isinf",
    "log1p",
    "real",
    "sign",
    "sinh",
    "tan",
    "tanh",
    "trunc",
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


def _generate_integer_unop(
    op: Callable[[nw.Expr], nw.Expr], numpy_function: Callable[..., Any], name: str
):
    """Generate a unary operation that uses the native expression `name` for integers, on
    a backend that has the expression. Other cases use the expression `op`. See
    `_generate_integer_binop`."""

    def _perform_unop[ArrayT: AnyLazyFrameLabeledArray](arr: ArrayT, /) -> ArrayT:
        schema = arr._values.collect_schema()
        dtype = numpy_dtype(schema["value"])
        if schema["value"].is_integer() and native_function(arr._values, name):
            values = apply_to_value(arr._values, name)
        else:
            values = arr._values.with_columns(op(nw.col("value")).alias("value"))
        expression = cast_like_numpy(nw.col("value"), numpy_function, dtype)
        return arr._replace(_values=values.with_columns(expression.alias("value")))

    _perform_unop.__name__ = name
    return _perform_unop


def _generate_native_unop(
    name: str,
    numpy_function: Callable[..., Any],
    fallback: Callable[[nw.Expr], nw.Expr] | None = None,
):
    """Generates a unary operation from a native expression of the backend. See
    `polder.lazy.native`.

    A backend without the expression uses `fallback` when it is given, and otherwise the
    operation raises `NotImplementedError`."""

    def _perform_unop[ArrayT: AnyLazyFrameLabeledArray](arr: ArrayT, /) -> ArrayT:
        dtype = numpy_dtype(arr._values.collect_schema()["value"])
        if fallback is not None and native_function(arr._values, name) is None:
            values = arr._values.with_columns(fallback(nw.col("value")).alias("value"))
        else:
            values = apply_to_value(arr._values, name)
        expression = cast_like_numpy(nw.col("value"), numpy_function, dtype)
        return arr._replace(_values=values.with_columns(expression.alias("value")))

    _perform_unop.__name__ = name
    return _perform_unop


# Operators
# Narwhals Expr does not support unary + or -, so we use arithmetic for neg and
# the identity for pos.
pos = _generate_unop(lambda e: e, np.positive)
neg = _generate_unop(lambda e: nw.lit(0) - e, np.negative)
abs_ = _generate_unop(Expr.abs, np.abs)
invert = _generate_integer_unop(operator.invert, np.invert, "bitwise_invert")

# Trigonometric functions (only cos and sin are available in Narwhals Expr)
cos = _generate_unop(Expr.cos, np.cos)
sin = _generate_unop(Expr.sin, np.sin)

# Exponential and logarithmic functions
exp = _generate_unop(Expr.exp, np.exp)
expm1 = _generate_native_unop("expm1", np.expm1, lambda e: e.exp() - 1)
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
bitwise_invert = _generate_integer_unop(operator.invert, np.invert, "bitwise_invert")

# Logical and classification functions
isfinite = _generate_unop(Expr.is_finite, np.isfinite)
isnan = _generate_unop(Expr.is_nan, np.isnan)
logical_not = _generate_unop(operator.invert, np.logical_not)
signbit = _generate_unop(lambda e: e < 0, np.signbit)


# Functions that the backends have as native expressions
tan = _generate_native_unop("tan", np.tan)
asin = _generate_native_unop("asin", np.arcsin)
acos = _generate_native_unop("acos", np.arccos)
atan = _generate_native_unop("atan", np.arctan)
sinh = _generate_native_unop("sinh", np.sinh)
cosh = _generate_native_unop("cosh", np.cosh)
tanh = _generate_native_unop("tanh", np.tanh)
asinh = _generate_native_unop("asinh", np.arcsinh)
acosh = _generate_native_unop("acosh", np.arccosh)
atanh = _generate_native_unop("atanh", np.arctanh)
log1p = _generate_native_unop("log1p", np.log1p, lambda e: (e + 1).log())

# Functions that follow from other expressions. A NaN has no sign and stays a NaN, and
# an infinity is not finite and not a NaN.
sign = _generate_unop(
    # Narwhals has no chained `when`, so each next case is the `otherwise` of the one
    # before. Polars orders a NaN above all numbers, so the NaN case is first.
    lambda e: (
        nw
        .when(e.is_nan())
        .then(e)
        .otherwise(
            nw.when(e > 0).then(1).otherwise(nw.when(e < 0).then(-1).otherwise(e * 0))
        )
    ),
    np.sign,
)
trunc = _generate_unop(
    lambda e: nw.when(e >= 0).then(e.floor()).otherwise(e.ceil()), np.trunc
)
isinf = _generate_unop(lambda e: ~e.is_finite() & ~e.is_nan(), np.isinf)

# Lazy arrays have real values, so the conjugate and the real part are the values, and
# the imaginary part is zero.
conj = _generate_unop(lambda e: e, np.conj)
real = _generate_unop(lambda e: e, np.real)
imag = _generate_unop(lambda e: nw.lit(0), np.imag)


def register_operations(array_class: type) -> None:
    """Register the unary operations for the lazy array class."""
    for name in __all__:
        getattr(operation_module, name).register(array_class, globals()[name])
