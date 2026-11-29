"""Reductions and cumulative functions of lazy arrays.

A reduction is a `group_by` on the index columns of the axes that stay, with an
aggregation of the column `value`. The cumulative functions are window expressions that
order by the index column of the axis. The order of a lazy axis is the stored order of
its labels."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import narwhals as nw
import numpy as np

import polder.operations.dispatch as dispatch
import polder.operations.reductions as operation_module
from polder.exceptions import UnlabeledAxisError
from polder.lazy.checks import deferred_check, merge_checks
from polder.lazy.dtypes import cast_like_numpy, narwhals_dtype, numpy_dtype
from polder.lazy.frames import INDEX_DTYPE, with_index
from polder.lazy.native import apply_group_aggregate
from polder.utils.axis import AxisArgument, normalize_axes, normalize_axis

if TYPE_CHECKING:
    from polder.lazy.array import AnyLazyFrameLabeledArray


def _value_dtype(array: AnyLazyFrameLabeledArray) -> np.dtype[Any]:
    return numpy_dtype(array._values.collect_schema()["value"])


def _finish[ArrayT: AnyLazyFrameLabeledArray](
    array: ArrayT, values: Any, axes: tuple[int, ...], keepdims: bool
) -> ArrayT:
    """Create the result of a reduction over `axes` from the aggregated values.

    The aggregated frame has the index columns of the axes that stay and the column
    `value`. A reduced axis is removed. With `keepdims`, it stays as an unlabeled axis of
    size 1."""
    n_dims = array._n_dims
    kept = [axis for axis in range(n_dims) if axis not in axes]
    if keepdims:
        values = values.with_columns(*[
            nw.lit(0, INDEX_DTYPE).alias(f"__index{axis}") for axis in axes
        ])
        labels = tuple(
            None if axis in axes else frame
            for axis, frame in enumerate(array._indexed_labels)
        )
        shape = array._shape.with_columns(
            nw
            .when(nw.col("axis").is_in(list(axes)))
            .then(nw.lit(1, INDEX_DTYPE))
            .otherwise(nw.col("size"))
            .alias("size")
        )
        return array._replace(_indexed_labels=labels, _values=values, _shape=shape)

    renames = {f"__index{old}": f"__index{new}" for new, old in enumerate(kept)}
    renames = {old: new for old, new in renames.items() if old != new}
    if renames:
        values = values.rename(renames)
    if not kept:
        values = values.with_columns(nw.lit(0, INDEX_DTYPE).alias("__placeholder"))
    labels = tuple(array._indexed_labels[axis] for axis in kept)
    new_axis: Any = nw.col("axis")
    for new, old in enumerate(kept):
        if new != old:
            new_axis = (
                nw
                .when(nw.col("axis") == old)
                .then(nw.lit(new, INDEX_DTYPE))
                .otherwise(new_axis)
            )
    shape = array._shape.filter(~nw.col("axis").is_in(list(axes))).with_columns(
        new_axis.alias("axis")
    )
    return array._replace(
        _indexed_labels=labels, _values=values, _shape=shape, _n_dims=len(kept)
    )


@dataclass(frozen=True)
class NanAwareExtremum:
    """The minimum or the maximum, which is `NaN` when a value is `NaN`, as in NumPy.

    The engines do not agree on how the minimum and the maximum treat a `NaN`. The
    aggregation counts the `NaN` values in a second column, so that each aggregation is
    a plain function of one column. The backends of Narwhals that are not engines, such
    as PyArrow, do not support a more complex aggregation."""

    largest: bool

    def apply(self, frame: Any, keys: Sequence[str], output: str) -> Any:
        value = nw.col("value")
        extreme = value.max() if self.largest else value.min()
        if not frame.collect_schema()["value"].is_float():
            expression = extreme.alias(output)
            return (
                frame.group_by(*keys).agg(expression)
                if keys
                else frame.select(expression)
            )
        counted = frame.with_columns(value.is_nan().cast(INDEX_DTYPE).alias("__nan"))
        aggregations = [
            extreme.alias("__extreme"),
            nw.col("__nan").sum().alias("__nan_count"),
        ]
        grouped = (
            counted.group_by(*keys).agg(*aggregations)
            if keys
            else counted.select(*aggregations)
        )
        return grouped.with_columns(
            nw
            .when(nw.col("__nan_count") > 0)
            .then(nw.lit(float("nan")))
            .otherwise(nw.col("__extreme"))
            .alias(output)
        ).drop("__extreme", "__nan_count")


type Aggregation = Callable[[nw.Expr], nw.Expr] | str | NanAwareExtremum
"""A function of the expression of the values, the name of a native aggregation, or a
minimum or maximum."""


def _aggregate_frame(
    frame: Any, keys: Sequence[str], aggregation: Aggregation, output: str = "value"
) -> Any:
    """Aggregate the column `value` for each combination of the columns `keys`. Without
    keys the result has one row. The result has the keys and the column `output`."""
    if isinstance(aggregation, str):
        result = apply_group_aggregate(frame, aggregation, list(keys))
        return result if output == "value" else result.rename({"value": output})
    if isinstance(aggregation, NanAwareExtremum):
        return aggregation.apply(frame, keys, output)
    expression = aggregation(nw.col("value")).alias(output)
    return frame.group_by(*keys).agg(expression) if keys else frame.select(expression)


def _aggregate(
    array: AnyLazyFrameLabeledArray,
    values: Any,
    axes: tuple[int, ...],
    aggregation: Aggregation,
) -> Any:
    """Aggregate the column `value` for each combination of the index columns of the axes
    that stay."""
    keys = [f"__index{axis}" for axis in range(array._n_dims) if axis not in axes]
    return _aggregate_frame(values, keys, aggregation)


def _grouped_axis(
    array: AnyLazyFrameLabeledArray, axis: int, over_columns: Sequence[str]
) -> tuple[Any, Any, Any, Any] | None:
    """Group the rows of the labels of an axis by the columns that are not in
    `over_columns`.

    The result has the label frame of the groups, the value frame with the group number
    in place of the index of the axis, the frame of the groups and the checks. It is
    `None` when no column stays, and the axis is reduced as a whole."""
    labels = array._indexed_labels[axis]
    if labels is None:
        raise UnlabeledAxisError(
            f"Cannot reduce over the labels of the unlabeled axis {axis}."
        )
    columns = [name for name in labels.collect_schema().names() if name != "__index"]
    unknown = [column for column in over_columns if column not in columns]
    if unknown:
        raise ValueError(
            f"The label columns {unknown} are not in the labels of the axis, which has "
            f"the columns {columns}."
        )
    remaining = [column for column in columns if column not in over_columns]
    if not remaining:
        return None

    # The groups are numbered in the order of their first row.
    groups = with_index(
        labels.group_by(*remaining).agg(nw.col("__index").min().alias("__first")),
        "__group",
        order_by="__first",
    )
    mapping = labels.join(groups, on=remaining, how="inner").select(
        "__index", "__group"
    )
    column = f"__index{axis}"
    values = (
        array._values
        .rename({column: "__index"})
        .join(mapping, on="__index", how="inner")
        .drop("__index")
        .rename({"__group": column})
    )
    group_labels = groups.rename({"__group": "__index"}).drop("__first")
    has_null = nw.any_horizontal(
        *[nw.col(name).is_null() for name in remaining], ignore_nulls=True
    )
    check = deferred_check(
        labels.filter(has_null),
        nw.len() == 0,
        "Cannot group on label columns that have null values.",
        kind="value",
    )
    return group_labels, values, groups, check


def _generate_reduction(
    aggregation: Callable[..., Aggregation],
    numpy_function: Callable[..., Any],
    *,
    prepare: Callable[[nw.Expr], nw.Expr] | None = None,
    accepts_dtype: bool = False,
    arguments: Sequence[str] = (),
):
    """Generate a reduction.

    Args:
        aggregation: A function that returns the aggregation, from the extra arguments
            of the reduction. The aggregation is a function of the expression of the
            values, or the name of a native aggregation.
        numpy_function: The NumPy function with the same meaning, which gives the data
            type of the result.
        prepare: A function that converts the values before they are aggregated.
        accepts_dtype: Whether the reduction has the argument `dtype`.
        arguments: The names of the extra arguments, such as `correction`.
    """

    def reduction[ArrayT: AnyLazyFrameLabeledArray](
        array: ArrayT,
        /,
        *,
        axis: AxisArgument = None,
        keepdims: bool = False,
        over: Mapping[int, Sequence[str]] | None = None,
        dtype: Any = None,
        **extra: Any,
    ) -> ArrayT:
        unknown = set(extra) - set(arguments)
        if unknown:
            raise TypeError(f"Unexpected arguments {sorted(unknown)}.")
        if dtype is not None and not accepts_dtype:
            raise TypeError("This reduction has no argument `dtype`.")
        aggregate = aggregation(**extra)
        input_dtype = _value_dtype(array)
        values = array._values
        if dtype is not None:
            target = narwhals_dtype(dtype)
            values = values.with_columns(nw.col("value").cast(target))
            input_dtype = numpy_dtype(target)
        if prepare is not None:
            values = values.with_columns(prepare(nw.col("value")).alias("value"))

        def finish_dtype(frame: Any) -> Any:
            """Cast the aggregated values to the data type of the eager implementation.
            The argument `dtype` is the data type of the result."""
            if dtype is not None:
                expression = nw.col("value").cast(narwhals_dtype(dtype))
            else:
                expression = cast_like_numpy(
                    nw.col("value"),
                    lambda x: numpy_function(x, **_numpy_arguments(extra)),
                    input_dtype,
                )
            return frame.with_columns(expression.alias("value"))

        if over is not None:
            if axis is not None:
                raise ValueError("The arguments `axis` and `over` exclude each other.")
            if keepdims:
                raise ValueError("The argument `keepdims` cannot be used with `over`.")
            if len(over) != 1:
                raise ValueError(
                    f"The argument `over` accepts one axis, but it has {len(over)}."
                )
            ((over_axis, columns),) = over.items()
            over_axis = normalize_axis(over_axis, array._n_dims)
            grouped = _grouped_axis(array, over_axis, list(columns))
            if grouped is None:
                return reduction(array, axis=over_axis, dtype=dtype, **extra)
            group_labels, grouped_values, groups, check = grouped
            if dtype is not None:
                grouped_values = grouped_values.with_columns(
                    nw.col("value").cast(narwhals_dtype(dtype))
                )
            if prepare is not None:
                grouped_values = grouped_values.with_columns(
                    prepare(nw.col("value")).alias("value")
                )
            keys = [f"__index{i}" for i in range(array._n_dims)]
            aggregated = _aggregate_frame(grouped_values, keys, aggregate)
            labels = list(array._indexed_labels)
            labels[over_axis] = group_labels
            size = groups.select(
                nw.lit(over_axis, INDEX_DTYPE).alias("axis"),
                nw.len().cast(INDEX_DTYPE).alias("size"),
            )
            shape = nw.concat([array._shape.filter(nw.col("axis") != over_axis), size])
            return array._replace(
                _indexed_labels=tuple(labels),
                _values=finish_dtype(aggregated),
                _shape=shape,
                _checks=merge_checks(array._checks, [check]),
            )

        axes = normalize_axes(axis, array._n_dims)
        aggregated = _aggregate(array, values, axes, aggregate)
        return _finish(array, finish_dtype(aggregated), axes, keepdims)

    return reduction


def _numpy_arguments(extra: Mapping[str, Any]) -> dict[str, Any]:
    """The arguments of the NumPy function from the extra arguments of the reduction."""
    return {"ddof": extra["correction"]} if "correction" in extra else {}


sum_ = _generate_reduction(lambda: lambda e: e.sum(), np.sum, accepts_dtype=True)
prod = _generate_reduction(lambda: "prod", np.prod, accepts_dtype=True)
mean = _generate_reduction(lambda: lambda e: e.mean(), np.mean)
min_ = _generate_reduction(lambda: NanAwareExtremum(largest=False), np.min)
max_ = _generate_reduction(lambda: NanAwareExtremum(largest=True), np.max)
std = _generate_reduction(
    lambda correction=0.0: lambda e: e.std(ddof=int(correction)),
    np.std,
    arguments=("correction",),
)
var = _generate_reduction(
    lambda correction=0.0: lambda e: e.var(ddof=int(correction)),
    np.var,
    arguments=("correction",),
)
all_ = _generate_reduction(
    lambda: lambda e: e.all(), np.all, prepare=lambda e: e.cast(nw.Boolean)
)
any_ = _generate_reduction(
    lambda: lambda e: e.any(), np.any, prepare=lambda e: e.cast(nw.Boolean)
)
count_nonzero = _generate_reduction(
    lambda: lambda e: e.sum(),
    lambda x: np.count_nonzero(x, axis=None),
    prepare=lambda e: e.cast(nw.Boolean).cast(INDEX_DTYPE),
)


def _single_axis(array: AnyLazyFrameLabeledArray, axis: int | None) -> int:
    """Return the axis for a function that takes one axis. `None` selects the only axis of
    an array with one dimension."""
    if axis is None:
        if array._n_dims != 1:
            raise ValueError(
                "The argument `axis` is required for an array that does not have 1 "
                f"dimension, but this array has {array._n_dims}."
            )
        return 0
    return normalize_axis(axis, array._n_dims)


def _generate_position_reduction(*, largest: bool):
    """Generate `argmin` or `argmax`. The result is the position of the first entry
    with the smallest or the largest value along the axis."""

    def reduction[ArrayT: AnyLazyFrameLabeledArray](
        array: ArrayT, /, *, axis: int | None = None, keepdims: bool = False
    ) -> ArrayT:
        axis = _single_axis(array, axis)
        column = f"__index{axis}"
        keys = [f"__index{i}" for i in range(array._n_dims) if i != axis]
        value = nw.col("value")
        # The target is the value at the position. A `NaN` is the target when there is
        # one, because NumPy returns the position of the first `NaN`.
        targets = _aggregate_frame(
            array._values, keys, NanAwareExtremum(largest=largest), "__target"
        )
        joined = (
            array._values.join(targets, on=keys, how="inner")
            if keys
            else array._values.join(targets, how="cross")
        )
        target_column = nw.col("__target")
        chosen = joined.filter(
            (value == target_column) | (value.is_nan() & target_column.is_nan())
        )
        position = nw.col(column).min().alias("value")
        positions = (
            chosen.group_by(*keys).agg(position) if keys else chosen.select(position)
        ).with_columns(nw.col("value").cast(INDEX_DTYPE))
        return _finish(array, positions, (axis,), keepdims)

    return reduction


argmin = _generate_position_reduction(largest=False)
argmax = _generate_position_reduction(largest=True)


def _generate_cumulative(
    accumulate: Callable[[nw.Expr], nw.Expr], numpy_function: Callable[..., Any]
):
    def cumulative[ArrayT: AnyLazyFrameLabeledArray](
        array: ArrayT, /, *, axis: int | None = None, dtype: Any = None
    ) -> ArrayT:
        axis = _single_axis(array, axis)
        keys = [f"__index{i}" for i in range(array._n_dims) if i != axis]
        input_dtype = _value_dtype(array)
        values = array._values
        if dtype is not None:
            target = narwhals_dtype(dtype)
            values = values.with_columns(nw.col("value").cast(target))
            input_dtype = numpy_dtype(target)
        expression = accumulate(nw.col("value")).over(*keys, order_by=f"__index{axis}")
        expression = cast_like_numpy(expression, numpy_function, input_dtype)
        return array._replace(_values=values.with_columns(expression.alias("value")))

    return cumulative


cumulative_sum = _generate_cumulative(lambda e: e.cum_sum(), np.cumsum)
cumulative_prod = _generate_cumulative(lambda e: e.cum_prod(), np.cumprod)


def register_operations(array_class: type) -> None:
    """Register the reductions for the lazy array class."""
    for name in operation_module.__all__:
        dispatch.register(getattr(operation_module, name), array_class, globals()[name])
