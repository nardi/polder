"""The difference of neighboring entries of a lazy array."""

from __future__ import annotations

from typing import TYPE_CHECKING

import narwhals as nw
import numpy as np

import polder.operations.difference as operation_module
import polder.operations.dispatch as dispatch
from polder.exceptions import UnlabeledAxisError
from polder.lazy.dtypes import cast_like_numpy, numpy_dtype
from polder.lazy.frames import INDEX_DTYPE, with_index
from polder.utils.axis import normalize_axis

if TYPE_CHECKING:
    from polder.lazy.array import AnyLazyFrameLabeledArray


def diff[ArrayT: AnyLazyFrameLabeledArray](
    array: ArrayT, /, *, axis: int = -1, n: int = 1
) -> ArrayT:
    """Difference neighboring entries along a labeled axis, with the rules of the eager
    `diff`.

    The rank of each label row in the sorted order of all label columns replaces the index
    of the axis. A window function with this order takes the differences of the values
    and of the label columns."""
    axis = normalize_axis(axis, array._n_dims)
    if n < 0:
        raise ValueError(
            f"The number of differences must not be negative, but it is {n}."
        )
    if n == 0:
        return array
    labels = array._indexed_labels[axis]
    if labels is None:
        raise UnlabeledAxisError(
            f"Cannot difference along the unlabeled axis {axis}, because the labels define "
            "the order of the entries."
        )
    schema = labels.collect_schema()
    columns = [name for name in schema.names() if name != "__index"]
    not_numeric = [
        name
        for name in columns
        if not (schema[name].is_numeric() or schema[name].is_temporal())
    ]
    if not_numeric:
        raise TypeError(
            f"Cannot difference the label columns {not_numeric}, because their types "
            f"{[str(schema[name]) for name in not_numeric]} have no difference. All "
            "label columns of the axis are differenced. Move other columns to another axis "
            "with `pivot` first."
        )

    # The stored index is the last sort key, so that equal rows keep their order.
    ranked = with_index(labels, "__rank", order_by=[*columns, "__index"])
    new_labels = ranked
    for _ in range(n):
        new_labels = new_labels.with_columns(*[
            nw.col(name).diff().over(order_by="__rank") for name in columns
        ])
    # The first row of each application is null, and a backend that has no null for
    # integers (pandas) changes the type of the column to floating point. The rows with a
    # null are removed, so the integer type can return.
    restored = [
        nw.col(name).cast(schema[name]) if schema[name].is_integer() else nw.col(name)
        for name in columns
    ]
    new_labels = (
        new_labels
        .filter(nw.col("__rank") >= n)
        .with_columns(*restored)
        .select(*columns, (nw.col("__rank") - n).cast(INDEX_DTYPE).alias("__index"))
    )

    column = f"__index{axis}"
    others = [f"__index{i}" for i in range(array._n_dims) if i != axis]
    values = (
        array._values
        .rename({column: "__index"})
        .join(ranked.select("__index", "__rank"), on="__index", how="inner")
        .drop("__index")
    )
    for _ in range(n):
        values = values.with_columns(
            nw.col("value").diff().over(*others, order_by="__rank")
        )
    dtype = numpy_dtype(array._values.collect_schema()["value"])
    values = (
        values
        .filter(nw.col("__rank") >= n)
        .with_columns(
            cast_like_numpy(nw.col("value"), np.diff, dtype).alias("value"),
            (nw.col("__rank") - n).cast(INDEX_DTYPE).alias(column),
        )
        .select(*[f"__index{i}" for i in range(array._n_dims)], "value")
    )

    shape = array._shape.with_columns(
        nw
        .when(nw.col("axis") == axis)
        .then(nw.max_horizontal(nw.col("size") - n, nw.lit(0)).cast(INDEX_DTYPE))
        .otherwise(nw.col("size"))
        .alias("size")
    )
    result_labels = list(array._indexed_labels)
    result_labels[axis] = new_labels
    return array._replace(
        _indexed_labels=tuple(result_labels), _values=values, _shape=shape
    )


def register_operations(array_class: type) -> None:
    """Register the function for the lazy array class."""
    dispatch.register(operation_module.diff, array_class, diff)
