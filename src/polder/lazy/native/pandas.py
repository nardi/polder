"""Native expressions for pandas.

An expression is a function of a frame that returns a column. The functions use the NumPy
functions with the same meaning, which accept a pandas column."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import numpy as np

type Expression = Callable[[Any], Any]


def column(name: str) -> Expression:
    return lambda frame: frame[name]


def with_column(frame: Any, name: str, expression: Expression) -> Any:
    """Replace a column of a pandas frame by an expression, or add the column."""
    return frame.assign(**{name: expression(frame)})


def _function(function: Callable[[Any], Any]) -> Callable[[Expression], Expression]:
    def apply(expression: Expression) -> Expression:
        return lambda frame: function(expression(frame))

    return apply


tan = _function(np.tan)
asin = _function(np.arcsin)
acos = _function(np.arccos)
atan = _function(np.arctan)
sinh = _function(np.sinh)
cosh = _function(np.cosh)
tanh = _function(np.tanh)
asinh = _function(np.arcsinh)
acosh = _function(np.arccosh)
atanh = _function(np.arctanh)
log1p = _function(np.log1p)
expm1 = _function(np.expm1)


def atan2(y: Expression, x: Expression) -> Expression:
    return lambda frame: np.arctan2(y(frame), x(frame))


def prod(expression: Expression) -> tuple[str, Expression]:
    """The product of a column, as a pair of the name of the aggregation and the column."""
    return "prod", expression


def aggregate(
    frame: Any, keys: list[str], aggregation: tuple[str, Expression], output: str
) -> Any:
    """Aggregate a pandas frame for each group of `keys`. The result has the key columns
    and the column `output`."""
    name, expression = aggregation
    work = frame[keys].assign(__aggregated=expression(frame))
    if keys:
        grouped = getattr(
            work.groupby(keys, sort=False, dropna=False)["__aggregated"], name
        )()
        return grouped.rename(output).reset_index()
    return work[["__aggregated"]].agg(name).to_frame(output).reset_index(drop=True)
