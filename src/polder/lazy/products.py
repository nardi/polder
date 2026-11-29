"""Matrix products of lazy arrays."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, cast

import narwhals as nw
import numpy as np

import polder.operations.dispatch as dispatch
import polder.operations.products as operation_module
from polder.config import auto_align
from polder.lazy.align import align
from polder.lazy.checks import merge_checks
from polder.lazy.dtypes import cast_like_numpy, numpy_dtype
from polder.lazy.frames import INDEX_DTYPE
from polder.lazy.indexing import getitem

if TYPE_CHECKING:
    from polder.lazy.array import AnyLazyFrameLabeledArray


def _renamed(frame: Any, names: dict[int, str], n_dims: int) -> Any:
    """Rename the index columns of a value frame, and drop the axes without a name."""
    keep = {f"__index{axis}": name for axis, name in names.items()}
    drop = [f"__index{axis}" for axis in range(n_dims) if axis not in names]
    return frame.drop(*drop).rename(keep) if drop else frame.rename(keep)


def matmul[ArrayT: AnyLazyFrameLabeledArray](left: ArrayT, right: ArrayT) -> ArrayT:
    """Matrix multiplication of two lazy arrays, with the rules of the eager `matmul`.

    The values of both arrays are joined on the contracted axis and on the stack axes
    that both arrays label. The product of each pair of values is summed in a `group_by`
    on the axes that stay."""
    from polder.lazy.array import LazyFrameLabeledArray

    if not (
        isinstance(left, LazyFrameLabeledArray)
        and isinstance(right, LazyFrameLabeledArray)
    ):
        return NotImplemented
    left_ndim, right_ndim = left._n_dims, right._n_dims
    if left_ndim == 0 or right_ndim == 0:
        raise ValueError(
            "Matrix multiplication needs arrays with at least 1 dimension."
        )

    # A vector is a matrix with an extra axis of size 1, which is removed afterwards.
    left_matrix = getitem(left, (None, slice(None))) if left_ndim == 1 else left
    right_matrix = getitem(right, (slice(None), None)) if right_ndim == 1 else right
    n_left, n_right = left_matrix._n_dims, right_matrix._n_dims

    # Align the contracted axes and the stack axes, which are matched from the last one
    # backwards.
    contracted_axes = (n_left - 1, n_right - 2)
    stack_axes = tuple(
        (n_left - 2 - i, n_right - 2 - i) for i in range(1, min(n_left, n_right) - 1)
    )
    aligned_left, aligned_right = align(
        left_matrix,
        right_matrix,
        axes=(contracted_axes, *stack_axes),
        check_only=not auto_align(),
    )

    # The stack axes of the shorter array are missing in front, and each stack position is
    # an axis of the result.
    n_stack = max(n_left, n_right) - 2
    left_offset, right_offset = n_stack - (n_left - 2), n_stack - (n_right - 2)
    left_names: dict[int, str] = {n_left - 2: "__row", n_left - 1: "__k"}
    right_names: dict[int, str] = {n_right - 2: "__k", n_right - 1: "__col"}
    join_on = ["__k"]
    labels: list[Any] = [None] * n_stack
    shape_sources: list[list[tuple[Any, int]]] = [[] for _ in range(n_stack)]
    for position in range(n_stack):
        left_axis, right_axis = position - left_offset, position - right_offset
        left_has, right_has = left_axis >= 0, right_axis >= 0
        left_labels = aligned_left._indexed_labels[left_axis] if left_has else None
        right_labels = aligned_right._indexed_labels[right_axis] if right_has else None
        name = f"__stack{position}"
        if left_labels is not None and right_labels is not None:
            # Both arrays label the axis, so the values are joined on it.
            left_names[left_axis] = right_names[right_axis] = name
            join_on.append(name)
            labels[position] = left_labels
            shape_sources[position] = [(aligned_left._shape, left_axis)]
        elif right_labels is None and left_has:
            # The axis of the right array is missing or is a unlabeled axis that
            # broadcasts.
            left_names[left_axis] = name
            labels[position] = left_labels
            shape_sources[position] = [(aligned_left._shape, left_axis)]
            if right_has and right_labels is None and left_labels is None:
                shape_sources[position].append((aligned_right._shape, right_axis))
        else:
            right_names[right_axis] = name
            labels[position] = right_labels
            shape_sources[position] = [(aligned_right._shape, right_axis)]
            if left_has and left_labels is None:
                shape_sources[position].append((aligned_left._shape, left_axis))

    left_values = _renamed(aligned_left._values, left_names, n_left)
    right_values = _renamed(aligned_right._values, right_names, n_right)
    joined = left_values.join(right_values, on=join_on, how="inner")
    stack_columns = [f"__stack{position}" for position in range(n_stack)]
    dtype_left = numpy_dtype(aligned_left._values.collect_schema()["value"])
    dtype_right = numpy_dtype(aligned_right._values.collect_schema()["value"])
    product = nw.col("value") * nw.col("value_right")
    values = joined.group_by(*stack_columns, "__row", "__col").agg(
        cast_like_numpy(product.sum(), np.matmul, dtype_left, dtype_right).alias(
            "value"
        )
    )
    result_names = [f"__index{axis}" for axis in range(n_stack + 2)]
    values = values.select(
        *[
            nw.col(c).cast(INDEX_DTYPE).alias(n)
            for c, n in zip(
                [*stack_columns, "__row", "__col"], result_names, strict=True
            )
        ],
        "value",
    )

    # The sizes of the result are the sizes of the axes of its sources. Stack axes that
    # both arrays have, but only one labels, keep the larger size.
    size_rows = []
    for position in range(n_stack):
        rows = [
            frame.filter(nw.col("axis") == axis).select("size")
            for frame, axis in shape_sources[position]
        ]
        size = rows[0]
        if len(rows) == 2:
            size = (
                rows[0]
                .join(rows[1], how="cross")
                .select(nw.max_horizontal("size", "size_right").alias("size"))
            )
        size_rows.append(
            size.select(nw.lit(position, INDEX_DTYPE).alias("axis"), "size")
        )
    size_rows.append(
        aligned_left._shape.filter(nw.col("axis") == n_left - 2).select(
            nw.lit(n_stack, INDEX_DTYPE).alias("axis"), "size"
        )
    )
    size_rows.append(
        aligned_right._shape.filter(nw.col("axis") == n_right - 1).select(
            nw.lit(n_stack + 1, INDEX_DTYPE).alias("axis"), "size"
        )
    )
    shape = nw.concat(size_rows)

    result_labels = (
        *labels,
        aligned_left._indexed_labels[n_left - 2],
        aligned_right._indexed_labels[n_right - 1],
    )
    result = aligned_left._replace(
        _indexed_labels=result_labels,
        _values=values,
        _shape=shape,
        _n_dims=n_stack + 2,
        _checks=merge_checks(aligned_left._checks, aligned_right._checks),
    )

    # Remove the axes that were added to the vectors.
    removal: list[Any] = [slice(None)] * (n_stack + 2)
    if right_ndim == 1:
        removal[n_stack + 1] = 0
    if left_ndim == 1:
        removal[n_stack] = 0
    if right_ndim == 1 or left_ndim == 1:
        result = getitem(result, tuple(removal))
    return cast(ArrayT, result)


def register_operations(array_class: type) -> None:
    """Register the functions for the lazy array class."""
    dispatch.register(
        operation_module.matmul, array_class, dispatch.function_form("matmul", matmul)
    )
