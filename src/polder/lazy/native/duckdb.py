"""Native expressions for DuckDB."""

from __future__ import annotations

from typing import Any

import duckdb
from duckdb import ColumnExpression, ConstantExpression, Expression, FunctionExpression


def column(name: str) -> Expression:
    return ColumnExpression(name)


def with_column(relation: Any, name: str, expression: Expression) -> Any:
    """Replace a column of a DuckDB relation by an expression, or add the column."""
    columns = [
        expression.alias(name) if existing == name else ColumnExpression(existing)
        for existing in relation.columns
    ]
    if name not in relation.columns:
        columns.append(expression.alias(name))
    return relation.select(*columns)


def _function(name: str):
    def apply(expression: Expression) -> Expression:
        return FunctionExpression(name, expression)

    apply.__name__ = name
    return apply


tan = _function("tan")
asin = _function("asin")
acos = _function("acos")
atan = _function("atan")
sinh = _function("sinh")
cosh = _function("cosh")
tanh = _function("tanh")
asinh = _function("asinh")
acosh = _function("acosh")
atanh = _function("atanh")


def log1p(expression: Expression) -> Expression:
    """The logarithm of 1 plus the value, which is accurate for values near 0.

    DuckDB has no such function. With `u = 1 + x`, the value `ln(u) * x / (u - 1)` has a
    small error where `1 + x` loses digits. The case `u == 1` avoids a division by zero,
    and the case of an infinite `u` returns it."""
    one = ConstantExpression(1.0)
    u = one + expression
    return (
        duckdb
        .CaseExpression(u == one, expression)
        .when(FunctionExpression("isinf", u), u)
        .otherwise(FunctionExpression("ln", u) * expression / (u - one))
    )


def expm1(expression: Expression) -> Expression:
    """The exponential minus 1, which is accurate for values near 0.

    See `log1p` for the method. The case where `exp(x)` is infinite returns it."""
    u = FunctionExpression("exp", expression)
    one = ConstantExpression(1.0)
    return (
        duckdb
        .CaseExpression(u == one, expression)
        .when(u - one == ConstantExpression(-1.0), ConstantExpression(-1.0))
        .when(FunctionExpression("isinf", u), u)
        .otherwise((u - one) * expression / FunctionExpression("ln", u))
    )


def atan2(y: Expression, x: Expression) -> Expression:
    return FunctionExpression("atan2", y, x)


def aggregate(
    relation: Any, keys: list[str], expression: Expression, output: str
) -> Any:
    """Aggregate a DuckDB relation for each group of `keys`."""
    expressions = [ColumnExpression(key) for key in keys] + [expression.alias(output)]
    return relation.aggregate(expressions, ", ".join(f'"{key}"' for key in keys))


def prod(expression: Expression) -> Expression:
    return FunctionExpression("product", expression)


def bitwise_and(left: Expression, right: Expression) -> Expression:
    return FunctionExpression("&", left, right)


def bitwise_or(left: Expression, right: Expression) -> Expression:
    return FunctionExpression("|", left, right)


def bitwise_xor(left: Expression, right: Expression) -> Expression:
    return FunctionExpression("xor", left, right)


def bitwise_invert(expression: Expression) -> Expression:
    return FunctionExpression("~", expression)


def floor_divide_integers(left: Expression, right: Expression) -> Expression:
    """The division of integers, rounded down.

    The operator `//` of DuckDB rounds toward zero for integers. The quotient is one
    smaller when the division has a remainder and the signs of the operands differ."""
    zero = ConstantExpression(0)
    quotient = left // right
    inexact = (left % right) != zero
    differing_signs = (left < zero) != (right < zero)
    return duckdb.CaseExpression(inexact & differing_signs, quotient - 1).otherwise(
        quotient
    )


def floor_divide_floats(left: Expression, right: Expression) -> Expression:
    """The division of floating point numbers, rounded down. The operator `//` of DuckDB
    does not round a floating point quotient."""
    return FunctionExpression("floor", left / right)
