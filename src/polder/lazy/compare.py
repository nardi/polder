"""Comparison of two lazy arrays."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import narwhals as nw

from polder.lazy.checks import _ERRORS, deferred_check, failed_checks, merge_checks
from polder.lazy.frames import as_lazy

if TYPE_CHECKING:
    from polder.lazy.array import AnyLazyFrameLabeledArray


def _label_columns(frame: Any) -> list[str]:
    return [name for name in frame.collect_schema().names() if name != "__index"]


def _label_checks(
    left: Any, right: Any, axis: int, columns: list[str]
) -> list[nw.LazyFrame[Any]]:
    """The checks that two label frames have the same rows in the same order."""
    message = f"The labels of axis {axis} are not equal."
    # The rows are matched by their position. A null label is equal to a null label, as
    # in the eager comparison.
    present = as_lazy(right).with_columns(nw.lit(True).alias("__present"))
    joined = as_lazy(left).join(present, on="__index", how="left")
    different = nw.col("__present").is_null()
    for column in columns:
        first, second = nw.col(column), nw.col(f"{column}_right")
        equal = (first == second) | (first.is_null() & second.is_null())
        different = different | ~equal.fill_null(value=False)
    unmatched = joined.filter(different)
    counts = (
        as_lazy(left)
        .select(nw.len().alias("left"))
        .join(as_lazy(right).select(nw.len().alias("right")), how="cross")
    )
    return [
        deferred_check(unmatched, nw.len() == 0, message, kind="equality"),
        deferred_check(
            counts, (nw.col("left") == nw.col("right")).all(), message, kind="equality"
        ),
    ]


def equals(left: AnyLazyFrameLabeledArray, right: AnyLazyFrameLabeledArray) -> bool:
    """Whether two lazy arrays have equal labels and equal values.

    Without a collect, the result is `False` when the arrays have another type, another
    number of dimensions, or other label columns. Otherwise one plan counts the rows that
    differ, and one collect evaluates it together with the checks of both arrays. A NaN
    is equal to a NaN, as in the eager comparison.

    Raises:
        LabelAlignmentError: If a check of an array fails, as for the other methods.
    """
    if type(left) is not type(right) or left._n_dims != right._n_dims:
        return False

    checks: list[nw.LazyFrame[Any]] = []
    for axis, (left_labels, right_labels) in enumerate(
        zip(left._indexed_labels, right._indexed_labels, strict=True)
    ):
        if (left_labels is None) != (right_labels is None):
            return False
        if left_labels is None or right_labels is None:
            continue
        columns = _label_columns(left_labels)
        if columns != _label_columns(right_labels):
            return False
        if left_labels is not right_labels:
            checks += _label_checks(left_labels, right_labels, axis, columns)

    # The shapes are equal when each row of one shape frame is in the other one.
    shape_message = "The shapes are not equal."
    for first, second in ((left._shape, right._shape), (right._shape, left._shape)):
        missing = as_lazy(first).join(as_lazy(second), on=["axis", "size"], how="anti")
        checks.append(deferred_check(missing, nw.len() == 0, shape_message, "equality"))

    index_columns = [f"__index{i}" for i in range(left._n_dims)] or ["__placeholder"]
    present = as_lazy(right._values).with_columns(nw.lit(True).alias("__present"))
    joined = as_lazy(left._values).join(present, on=index_columns, how="left")
    left_value, right_value = nw.col("value"), nw.col("value_right")
    equal = (left_value == right_value) | (
        left_value.cast(nw.Float64).is_nan() & right_value.cast(nw.Float64).is_nan()
    )
    different = joined.filter(
        nw.col("__present").is_null() | ~equal.fill_null(value=False)
    )
    checks.append(
        deferred_check(
            different, nw.len() == 0, "The values are not equal.", "equality"
        )
    )
    counts = (
        as_lazy(left._values)
        .select(nw.len().alias("left"))
        .join(as_lazy(right._values).select(nw.len().alias("right")), how="cross")
    )
    checks.append(
        deferred_check(
            counts,
            (nw.col("left") == nw.col("right")).all(),
            "The numbers of values are not equal.",
            "equality",
        )
    )

    failed = failed_checks(merge_checks(left._checks, right._checks, checks))
    for kind, message in failed:
        if kind in _ERRORS:
            raise _ERRORS[kind](message)
    return not failed
