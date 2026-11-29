from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING, Any

import narwhals as nw

import polder.operations.axes as operation_module
import polder.operations.dispatch as dispatch
from polder.eager.indexing import concrete_positions
from polder.exceptions import UnlabeledAxisError
from polder.lazy.checks import deferred_check, merge_checks
from polder.lazy.elementwise import elementwise
from polder.lazy.frames import INDEX_DTYPE, with_index
from polder.lazy.indexing import getitem, select_positions
from polder.utils.axis import (
    AxisArgument,
    moveaxis_permutation,
    normalize_axes,
    normalize_axis,
)

if TYPE_CHECKING:
    from polder.lazy.array import AnyLazyFrameLabeledArray


def swap_axes[ArrayT: AnyLazyFrameLabeledArray](
    array: ArrayT, first: int, second: int
) -> ArrayT:
    """Swap two axes of a lazy array.

    The swap renames the index columns of the value frame, exchanges the label frames and
    changes the axis numbers in the shape frame. No cost depends on the number of
    entries."""
    labels = list(array._indexed_labels)
    labels[first], labels[second] = labels[second], labels[first]

    # The names are exchanged in three steps, because a backend can reject a rename in
    # which the new name of one column is the old name of another.
    first_column, second_column = f"__index{first}", f"__index{second}"
    values = (
        array._values
        .rename({first_column: "__index_swap"})
        .rename({second_column: first_column})
        .rename({"__index_swap": second_column})
    )

    axis_dtype = array._shape.collect_schema()["axis"]
    axis = nw.col("axis")
    # Narwhals has no chained `when`, so the second case is the `otherwise` of the first.
    shape = array._shape.with_columns(
        nw
        .when(axis == first)
        .then(nw.lit(second, axis_dtype))
        .otherwise(
            nw.when(axis == second).then(nw.lit(first, axis_dtype)).otherwise(axis)
        )
        .alias("axis")
    )
    return array._replace(_indexed_labels=tuple(labels), _values=values, _shape=shape)


def permute_dims[ArrayT: AnyLazyFrameLabeledArray](
    array: ArrayT, /, axes: tuple[int, ...]
) -> ArrayT:
    """Reorder the axes of a lazy array. Entry `i` of `axes` is the old position of the new
    axis `i`. The function renames the index columns, so it does not depend on the number
    of entries."""
    n_dims = array._n_dims
    permutation = tuple(normalize_axis(axis, n_dims) for axis in axes)
    if sorted(permutation) != list(range(n_dims)):
        raise ValueError(
            f"The axes {axes} are not a permutation of the {n_dims} axes of the array."
        )
    if permutation == tuple(range(n_dims)):
        return array

    # The columns get temporary names first, because a backend can reject a rename in
    # which a new name is the old name of another column.
    values = array._values.rename({
        f"__index{old}": f"__permuted{new}" for new, old in enumerate(permutation)
    })
    values = values.rename({
        f"__permuted{new}": f"__index{new}" for new in range(n_dims)
    })

    # The shape frame names each axis with its old number, and a chain of conditions on
    # the old number gives the new number.
    old_axis = nw.col("axis")
    new_axis: Any = old_axis
    for new, old in enumerate(permutation):
        if new != old:
            new_axis = (
                nw
                .when(old_axis == old)
                .then(nw.lit(new, INDEX_DTYPE))
                .otherwise(new_axis)
            )
    shape = array._shape.with_columns(new_axis.alias("axis"))
    labels = tuple(array._indexed_labels[old] for old in permutation)
    return array._replace(_indexed_labels=labels, _values=values, _shape=shape)


def moveaxis[ArrayT: AnyLazyFrameLabeledArray](
    array: ArrayT,
    source: int | tuple[int, ...],
    destination: int | tuple[int, ...],
    /,
) -> ArrayT:
    """Move axes of a lazy array to new positions."""
    return permute_dims(array, moveaxis_permutation(source, destination, array._n_dims))


def matrix_transpose[ArrayT: AnyLazyFrameLabeledArray](array: ArrayT, /) -> ArrayT:
    """Swap the last two axes of a lazy array."""
    return array.mT


def expand_dims[ArrayT: AnyLazyFrameLabeledArray](
    array: ArrayT, /, *, axis: int = 0
) -> ArrayT:
    """Insert an unlabeled axis of size 1."""
    n_dims = array._n_dims
    if not -n_dims - 1 <= axis <= n_dims:
        raise IndexError(
            f"Axis {axis} is out of range for an array with {n_dims} dimensions."
        )
    position = axis % (n_dims + 1)
    return getitem(array, (slice(None),) * position + (None,))


def squeeze[ArrayT: AnyLazyFrameLabeledArray](
    array: ArrayT, /, axis: int | tuple[int, ...]
) -> ArrayT:
    """Remove unlabeled axes of size 1.

    An axis with another size raises a `ValueError` when the array is computed."""
    n_dims = array._n_dims
    axes = normalize_axes(axis, n_dims)
    checks = []
    for position in axes:
        if array._indexed_labels[position] is not None:
            raise ValueError(
                f"Cannot squeeze the labeled axis {position}, because its label row "
                "would be lost. Remove the axis with an integer index."
            )
        checks.append(
            deferred_check(
                array._shape.filter(nw.col("axis") == position),
                (nw.col("size") == 1).all(),
                f"Cannot squeeze the axis {position}, because its size is not 1.",
                kind="value",
            )
        )
    result = getitem(
        array, tuple(0 if i in axes else slice(None) for i in range(n_dims))
    )
    return result._replace(_checks=merge_checks(result._checks, checks))


def _single_entry_check[ArrayT: AnyLazyFrameLabeledArray](
    array: ArrayT, axis: int, name: str
) -> ArrayT:
    """Add the check that an unlabeled axis has one entry, which is the only case where a
    reordering of the axis has an effect that is defined."""
    check = deferred_check(
        array._shape.filter(nw.col("axis") == axis),
        (nw.col("size") == 1).all(),
        f"Cannot apply `{name}` to the unlabeled axis {axis}, because it has more than "
        "one entry.",
        kind="value",
    )
    return array._replace(_checks=merge_checks(array._checks, [check]))


def _stored_positions(labels: Any) -> Any:
    """A frame with the old position `__old` of each label row and the number of rows
    `__n`."""
    old = nw.col("__index").alias("__old")
    return labels.select(old).with_columns(nw.col("__old").count().alias("__n"))


def flip[ArrayT: AnyLazyFrameLabeledArray](
    array: ArrayT, /, *, axis: AxisArgument = None
) -> ArrayT:
    """Reverse the entries along axes."""
    result = array
    for position in normalize_axes(axis, array._n_dims):
        labels = result._indexed_labels[position]
        if labels is None:
            result = _single_entry_check(result, position, "flip")
            continue
        frame = _stored_positions(labels)
        chosen = frame.select(
            "__old", (nw.col("__n") - 1 - nw.col("__old")).alias("__new")
        )
        result = select_positions(result, position, chosen)
    return result


def roll[ArrayT: AnyLazyFrameLabeledArray](
    array: ArrayT,
    /,
    shift: int | tuple[int, ...],
    *,
    axis: int | tuple[int, ...] | None = None,
) -> ArrayT:
    """Shift the entries along axes. The entries that leave the end of an axis enter at its
    start."""
    n_dims = array._n_dims
    if axis is None:
        if n_dims != 1:
            raise ValueError(
                "The argument `axis` is required for an array that does not have 1 "
                f"dimension, but this array has {n_dims}."
            )
        axis = 0
    shifts = (shift,) if isinstance(shift, int) else tuple(shift)
    axes = (axis,) if isinstance(axis, int) else tuple(axis)
    if len(shifts) != len(axes):
        raise ValueError("`shift` and `axis` must have the same number of entries.")
    result = array
    for position, amount in zip(axes, shifts, strict=True):
        position = normalize_axis(position, n_dims)
        labels = result._indexed_labels[position]
        if labels is None:
            result = _single_entry_check(result, position, "roll")
            continue
        frame = _stored_positions(labels)
        # The remainder of a negative number differs between backends, so the second
        # remainder makes the new position non-negative.
        size = nw.col("__n")
        new = ((nw.col("__old") + amount) % size + size) % size
        result = select_positions(
            result, position, frame.select("__old", new.alias("__new"))
        )
    return result


def take[ArrayT: AnyLazyFrameLabeledArray](
    array: ArrayT, indices: Any, /, *, axis: int | None = None
) -> ArrayT:
    """Select entries along an axis by their positions."""
    n_dims = array._n_dims
    if axis is None:
        if n_dims != 1:
            raise ValueError(
                "The argument `axis` is required for an array that does not have 1 "
                f"dimension, but this array has {n_dims}."
            )
        axis = 0
    axis = normalize_axis(axis, n_dims)
    positions = concrete_positions(indices, allow_boolean=False)
    return getitem(array, (slice(None),) * axis + (positions,))


def sort_by_labels[ArrayT: AnyLazyFrameLabeledArray](
    array: ArrayT, axis: int, by: str | Sequence[str], descending: bool = False
) -> ArrayT:
    """Sort the entries of an axis by label columns. Entries with equal labels keep their
    order."""
    axis = normalize_axis(axis, array._n_dims)
    labels = array._indexed_labels[axis]
    if labels is None:
        raise UnlabeledAxisError(f"Cannot sort the unlabeled axis {axis} by labels.")
    columns = [by] if isinstance(by, str) else list(by)
    available = [name for name in labels.collect_schema().names() if name != "__index"]
    unknown = [column for column in columns if column not in available]
    if unknown:
        raise ValueError(
            f"The label columns {unknown} are not in the labels of axis {axis}, which "
            f"has the columns {available}."
        )
    keys = labels
    sort_columns = columns
    if descending:
        # The frame sorts in one direction only, so a descending sort orders by the rank
        # of each value in descending order.
        sort_columns = [f"__rank{i}" for i in range(len(columns))]
        keys = labels.with_columns(*[
            nw.col(column).rank(method="dense", descending=True).alias(name)
            for column, name in zip(columns, sort_columns, strict=True)
        ])
    ordered = keys.select(nw.col("__index").alias("__old"), *sort_columns)
    # The stored position is the last sort key, so that equal rows keep their order.
    chosen = with_index(ordered, "__new", order_by=[*sort_columns, "__old"]).select(
        "__old", "__new"
    )
    return select_positions(array, axis, chosen)


def broadcast_arrays[ArrayT: AnyLazyFrameLabeledArray](
    *arrays: ArrayT,
) -> tuple[ArrayT, ...]:
    """Align the arrays and broadcast their unlabeled axes against each other.

    Each result is an elementwise function of all arrays that returns the values of one
    array, so the arrays are joined in the same way as in a binary operation."""
    if not arrays:
        return ()

    def selector(position: int):
        def select(*values: Any) -> Any:
            return values[position]

        return select

    return tuple(
        elementwise(
            list(arrays),
            lambda expressions, position=position: expressions[position],
            selector(position),
        )
        for position in range(len(arrays))
    )


def register_operations(array_class: type) -> None:
    """Register the axis functions for the lazy array class."""
    for name in operation_module.__all__:
        dispatch.register(getattr(operation_module, name), array_class, globals()[name])
