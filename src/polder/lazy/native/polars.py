"""Native expressions for Polars."""

from __future__ import annotations

from typing import Any

import polars as pl


def column(name: str) -> pl.Expr:
    return pl.col(name)


def with_column(frame: Any, name: str, expression: pl.Expr) -> Any:
    """Replace a column of a Polars frame by an expression, or add the column."""
    return frame.with_columns(expression.alias(name))


def tan(expression: pl.Expr) -> pl.Expr:
    return expression.tan()


def asin(expression: pl.Expr) -> pl.Expr:
    return expression.arcsin()


def acos(expression: pl.Expr) -> pl.Expr:
    return expression.arccos()


def atan(expression: pl.Expr) -> pl.Expr:
    return expression.arctan()


def sinh(expression: pl.Expr) -> pl.Expr:
    return expression.sinh()


def cosh(expression: pl.Expr) -> pl.Expr:
    return expression.cosh()


def tanh(expression: pl.Expr) -> pl.Expr:
    return expression.tanh()


def asinh(expression: pl.Expr) -> pl.Expr:
    return expression.arcsinh()


def acosh(expression: pl.Expr) -> pl.Expr:
    return expression.arccosh()


def atanh(expression: pl.Expr) -> pl.Expr:
    return expression.arctanh()


def log1p(expression: pl.Expr) -> pl.Expr:
    return expression.log1p()


def expm1(expression: pl.Expr) -> pl.Expr:
    """The exponential minus 1, which is accurate for values near 0.

    Polars has no such function. With `u = exp(x)`, the value `(u - 1) * x / ln(u)` has a
    small error where `u - 1` loses digits, and the two special cases avoid a division by
    zero and an infinite result."""
    u = expression.exp()
    return (
        pl
        .when(u == 1.0)
        .then(expression)
        .when(u - 1.0 == -1.0)
        .then(pl.lit(-1.0))
        .when(u.is_infinite())
        .then(u)
        .otherwise((u - 1.0) * expression / u.log())
    )


def atan2(y: pl.Expr, x: pl.Expr) -> pl.Expr:
    return pl.arctan2(y, x)


def aggregate(frame: Any, keys: list[str], expression: pl.Expr, output: str) -> Any:
    """Aggregate a Polars frame for each group of `keys`."""
    if keys:
        return frame.group_by(keys).agg(expression.alias(output))
    return frame.select(expression.alias(output))


def prod(expression: pl.Expr) -> pl.Expr:
    return expression.product()
