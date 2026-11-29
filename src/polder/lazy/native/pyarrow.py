"""Native expressions for PyArrow.

An expression is a function of a table that returns a column. The functions are the
compute functions of PyArrow with the same meaning."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import pyarrow as pa
import pyarrow.compute as pc

type Expression = Callable[[pa.Table], Any]


def column(name: str) -> Expression:
    return lambda table: table[name]


def with_column(table: pa.Table, name: str, expression: Expression) -> pa.Table:
    """Replace a column of a table by an expression, or add the column."""
    result = expression(table)
    index = table.schema.get_field_index(name)
    if index >= 0:
        return table.set_column(index, name, result)
    return table.append_column(name, result)


def _function(name: str) -> Callable[..., Expression]:
    """Create the expression for the compute function `name` of PyArrow. The module
    creates the functions when it is imported, so the type checker does not know them."""

    def apply(*expressions: Expression) -> Expression:
        function = getattr(pc, name)
        return lambda table: function(*[
            expression(table) for expression in expressions
        ])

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
log1p = _function("log1p")
atan2 = _function("atan2")
bitwise_and = _function("bit_wise_and")
bitwise_or = _function("bit_wise_or")
bitwise_xor = _function("bit_wise_xor")
bitwise_invert = _function("bit_wise_not")


def prod(expression: Expression) -> tuple[str, Expression]:
    """The product of a column, as a pair of the name of the aggregation and the column."""
    return "product", expression


def aggregate(
    table: pa.Table, keys: list[str], aggregation: tuple[str, Expression], output: str
) -> pa.Table:
    """Aggregate a table for each group of `keys`. The result has the key columns and the
    column `output`."""
    name, expression = aggregation
    work = table.select(keys).append_column("__aggregated", expression(table))
    if keys:
        grouped = work.group_by(keys).aggregate([("__aggregated", name)])
        return grouped.select([*keys, f"__aggregated_{name}"]).rename_columns([
            *keys,
            output,
        ])
    value = getattr(pc, name)(work["__aggregated"])
    return pa.table({output: pa.array([value.as_py()], type=value.type)})
