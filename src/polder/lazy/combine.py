"""Joining lazy arrays along an axis and splitting a lazy array along an axis."""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING, Any, cast

import narwhals as nw
import numpy as np

import polder.operations.combine as operation_module
import polder.operations.dispatch as dispatch
from polder.config import auto_align
from polder.exceptions import LabelAlignmentError, UnlabeledAxisError
from polder.lazy.align import align
from polder.lazy.axes import expand_dims
from polder.lazy.checks import deferred_check, merge_checks
from polder.lazy.dtypes import narwhals_dtype, numpy_dtype
from polder.lazy.frames import INDEX_DTYPE, with_index
from polder.lazy.indexing import getitem
from polder.utils.axis import normalize_axis

if TYPE_CHECKING:
    from polder.lazy.array import AnyLazyFrameLabeledArray


def _check_arrays(arrays: Sequence[Any], name: str) -> list[Any]:
    """Return the arrays as a list, after a check that they are lazy arrays with the same
    number of dimensions."""
    from polder.lazy.array import LazyFrameLabeledArray

    arrays = list(arrays)
    if not arrays:
        raise ValueError(f"`{name}` needs at least one array.")
    if not all(isinstance(array, LazyFrameLabeledArray) for array in arrays):
        raise TypeError(f"`{name}` needs lazy arrays only.")
    n_dims = {array._n_dims for array in arrays}
    if len(n_dims) != 1:
        raise LabelAlignmentError(
            f"Cannot combine arrays with different numbers of dimensions: {sorted(n_dims)}."
        )
    return arrays


def _common_dtype(arrays: Sequence[AnyLazyFrameLabeledArray]) -> Any:
    """The Narwhals data type of the values after the promotion rules of NumPy."""
    dtypes = [numpy_dtype(array._values.collect_schema()["value"]) for array in arrays]
    return narwhals_dtype(np.result_type(*dtypes))


def _equal_unlabeled_sizes(
    arrays: Sequence[AnyLazyFrameLabeledArray], axes: Sequence[int]
) -> list[Any]:
    """The checks that an unlabeled axis has the same size in all arrays. Unlabeled axes
    do not broadcast when arrays are joined."""
    checks = []
    for axis in axes:
        if arrays[0]._indexed_labels[axis] is not None:
            continue
        sizes = nw.concat([
            array._shape.filter(nw.col("axis") == axis).select("size")
            for array in arrays
        ])
        checks.append(
            deferred_check(
                sizes,
                nw.col("size").n_unique() == 1,
                f"The unlabeled axis {axis} has different sizes in the arrays.",
                kind="value",
            )
        )
    return checks


def concat[ArrayT: AnyLazyFrameLabeledArray](
    arrays: Sequence[ArrayT], /, *, axis: int = 0
) -> ArrayT:
    """Join lazy arrays along a labeled axis.

    The rows of the label frames are joined in the order of the arrays. The new position
    of each entry is the row number of its old label row in the joined frame. The other
    axes are aligned."""
    arrays = _check_arrays(arrays, "concat")
    n_dims = arrays[0]._n_dims
    axis = normalize_axis(axis, n_dims)

    other_axes = tuple((i,) * len(arrays) for i in range(n_dims) if i != axis)
    aligned = (
        align(*arrays, axes=other_axes, check_only=not auto_align())
        if other_axes and len(arrays) > 1
        else arrays
    )

    optional_frames = [array._indexed_labels[axis] for array in aligned]
    frames = [frame for frame in optional_frames if frame is not None]
    if len(frames) != len(optional_frames):
        raise UnlabeledAxisError(
            f"Cannot join arrays along the axis {axis}, because it has no labels."
        )
    schemas = [frame.collect_schema() for frame in frames]
    columns = [name for name in schemas[0].names() if name != "__index"]
    if any(
        {name for name in schema.names() if name != "__index"} != set(columns)
        for schema in schemas
    ):
        raise LabelAlignmentError(
            "Cannot join arrays whose labels on the axis have different columns: "
            f"{[[n for n in s.names() if n != '__index'] for s in schemas]}."
        )
    if any(schema[name] != schemas[0][name] for schema in schemas for name in columns):
        raise LabelAlignmentError(
            "Cannot join arrays whose labels on the axis have different data types."
        )

    # The source number and the old index give the order of the rows of the joined labels.
    joined = nw.concat([
        frame.select(
            nw.lit(source, INDEX_DTYPE).alias("__source"),
            nw.col("__index").alias("__old"),
            *columns,
        )
        for source, frame in enumerate(frames)
    ])
    numbered = with_index(joined, "__index", order_by=["__source", "__old"])
    mapping = numbered.select("__source", "__old", "__index")
    new_labels = numbered.select(*columns, "__index")

    dtype = _common_dtype(aligned)
    column = f"__index{axis}"
    index_columns = [f"__index{i}" for i in range(n_dims)]
    parts = []
    for source, array in enumerate(aligned):
        part = (
            array._values
            .rename({column: "__old"})
            .join(
                mapping.filter(nw.col("__source") == source).select(
                    "__old", nw.col("__index").alias(column)
                ),
                on="__old",
                how="inner",
            )
            .select(*index_columns, nw.col("value").cast(dtype))
        )
        parts.append(part)
    values = nw.concat(parts)

    # The size of the joined axis is the sum of the sizes. The other axes have the sizes
    # of the first array after the alignment.
    total = nw.concat([
        array._shape.filter(nw.col("axis") == axis).select("size") for array in aligned
    ]).select(nw.col("size").sum().cast(INDEX_DTYPE).alias("size"))
    shape = nw.concat([
        aligned[0]._shape.filter(nw.col("axis") != axis),
        total.select(nw.lit(axis, INDEX_DTYPE).alias("axis"), "size"),
    ])
    labels = list(aligned[0]._indexed_labels)
    labels[axis] = new_labels
    checks = merge_checks(
        *(array._checks for array in aligned),
        _equal_unlabeled_sizes(aligned, [i for i in range(n_dims) if i != axis]),
    )
    return cast(
        ArrayT,
        aligned[0]._replace(
            _indexed_labels=tuple(labels), _values=values, _shape=shape, _checks=checks
        ),
    )


def stack[ArrayT: AnyLazyFrameLabeledArray](
    arrays: Sequence[ArrayT], /, *, labels: Any, axis: int = 0
) -> ArrayT:
    """Join lazy arrays along a new axis, which has the rows of `labels`."""
    arrays = _check_arrays(arrays, "stack")
    frame = nw.from_native(labels, eager_only=True)
    if len(frame) != len(arrays):
        raise ValueError(
            f"The labels have {len(frame)} rows, but there are {len(arrays)} arrays. The "
            "labels need one row for each array."
        )
    n_dims = arrays[0]._n_dims
    if not -n_dims - 1 <= axis <= n_dims:
        raise IndexError(
            f"Axis {axis} is out of range for an array with {n_dims} dimensions."
        )
    position = axis % (n_dims + 1)

    aligned = align(*arrays, check_only=not auto_align()) if len(arrays) > 1 else arrays
    # Each array gets the new axis with one entry, and the stack sets the entry number.
    expanded = [expand_dims(array, axis=position) for array in aligned]
    dtype = _common_dtype(aligned)
    column = f"__index{position}"
    index_columns = [f"__index{i}" for i in range(n_dims + 1)]
    values = nw.concat([
        array._values.with_columns(nw.lit(source, INDEX_DTYPE).alias(column)).select(
            *index_columns, nw.col("value").cast(dtype)
        )
        for source, array in enumerate(expanded)
    ])
    first = expanded[0]
    shape = first._shape.with_columns(
        nw
        .when(nw.col("axis") == position)
        .then(nw.lit(len(arrays), INDEX_DTYPE))
        .otherwise(nw.col("size"))
        .alias("size")
    )
    result_labels = list(first._indexed_labels)
    result_labels[position] = first._lazy(with_index(frame, "__index"))
    checks = merge_checks(
        *(array._checks for array in expanded),
        _equal_unlabeled_sizes(
            expanded, [i for i in range(n_dims + 1) if i != position]
        ),
    )
    return cast(
        ArrayT,
        first._replace(
            _indexed_labels=tuple(result_labels),
            _values=values,
            _shape=shape,
            _checks=checks,
        ),
    )


def unstack[ArrayT: AnyLazyFrameLabeledArray](
    array: ArrayT, /, *, axis: int = 0
) -> tuple[ArrayT, ...]:
    """Split a lazy array along an axis.

    The number of arrays is the size of the axis, so the function computes the shape."""
    axis = normalize_axis(axis, array._n_dims)
    prefix = (slice(None),) * axis
    return tuple(getitem(array, prefix + (i,)) for i in range(array.shape()[axis]))


def register_operations(array_class: type) -> None:
    """Register the functions for the lazy array class."""
    for name in operation_module.__all__:
        dispatch.register(getattr(operation_module, name), array_class, globals()[name])
