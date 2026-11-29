"""The handler for `__array_ufunc__`, which maps NumPy ufuncs to polder functions."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import numpy as np

ELEMENTWISE_FUNCTION_NAMES: Mapping[str, str] = {
    "absolute": "abs",
    "add": "add",
    "arccos": "acos",
    "arccosh": "acosh",
    "arcsin": "asin",
    "arcsinh": "asinh",
    "arctan": "atan",
    "arctan2": "atan2",
    "arctanh": "atanh",
    "bitwise_and": "bitwise_and",
    "bitwise_or": "bitwise_or",
    "bitwise_xor": "bitwise_xor",
    "ceil": "ceil",
    "conjugate": "conj",
    "copysign": "copysign",
    "cos": "cos",
    "cosh": "cosh",
    "divide": "divide",
    "equal": "equal",
    "exp": "exp",
    "expm1": "expm1",
    "floor": "floor",
    "floor_divide": "floor_divide",
    "greater": "greater",
    "greater_equal": "greater_equal",
    "hypot": "hypot",
    "invert": "bitwise_invert",
    "isfinite": "isfinite",
    "isinf": "isinf",
    "isnan": "isnan",
    "left_shift": "bitwise_left_shift",
    "less": "less",
    "less_equal": "less_equal",
    "log": "log",
    "log10": "log10",
    "log1p": "log1p",
    "log2": "log2",
    "logaddexp": "logaddexp",
    "logical_and": "logical_and",
    "logical_not": "logical_not",
    "logical_or": "logical_or",
    "logical_xor": "logical_xor",
    "matmul": "matmul",
    "maximum": "maximum",
    "minimum": "minimum",
    "multiply": "multiply",
    "negative": "neg",
    "nextafter": "nextafter",
    "not_equal": "not_equal",
    "positive": "pos",
    "power": "pow",
    "remainder": "remainder",
    "right_shift": "bitwise_right_shift",
    "rint": "round",
    "sign": "sign",
    "signbit": "signbit",
    "sin": "sin",
    "sinh": "sinh",
    "sqrt": "sqrt",
    "square": "square",
    "subtract": "subtract",
    "tan": "tan",
    "tanh": "tanh",
    "trunc": "trunc",
}
"""The name of the polder function for the name of each supported ufunc."""

REDUCTION_FUNCTION_NAMES: Mapping[str, str] = {
    "add": "sum",
    "multiply": "prod",
    "logical_and": "all",
    "logical_or": "any",
    "minimum": "min",
    "maximum": "max",
}
"""The name of the polder reduction for each ufunc that has a `reduce` method."""


def dispatch_ufunc(
    ufunc: np.ufunc, method: str, inputs: tuple[Any, ...], kwargs: dict[str, Any]
) -> Any:
    """Call the polder function for a NumPy ufunc, or return `NotImplemented`.

    Only the methods `__call__` and `reduce` are supported. The keyword arguments `out`,
    `where`, `dtype` and `casting` are not supported either. A NumPy array operand with
    more than zero dimensions is not supported, because it has no labels."""
    import polder

    if method == "__call__":
        function_name = ELEMENTWISE_FUNCTION_NAMES.get(ufunc.__name__)
        if function_name is None or kwargs:
            return NotImplemented
        operands = []
        for operand in inputs:
            if isinstance(operand, np.ndarray):
                if operand.ndim > 0:
                    return NotImplemented
                operand = operand[()]
            operands.append(operand)
        return getattr(polder, function_name)(*operands)

    if method == "reduce":
        function_name = REDUCTION_FUNCTION_NAMES.get(ufunc.__name__)
        if (
            function_name is None
            or len(inputs) != 1
            or not set(kwargs) <= {"axis", "keepdims"}
        ):
            return NotImplemented
        # The `reduce` method of a ufunc reduces over the first axis by default.
        axis = kwargs.get("axis", 0)
        keepdims = kwargs.get("keepdims", False)
        return getattr(polder, function_name)(inputs[0], axis=axis, keepdims=keepdims)

    return NotImplemented
